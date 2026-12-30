"""Capacity Scaling & Realistic Continuous Stream Benchmark (Zero Kernel Changes).

Validates the unchanged unified Living Attractor kernel (mode="tag_capture" + hill_release) on:
1. Larger capacity & sparse graph scaling (N=32/64/128, K=6..32, density=1.0/0.5/0.25).
2. Realistic non-ideal continuous input streams (N=128, K=12, fresh noisy instances,
   uneven durations, 50% zero-gap transitions, interleaved off-topic flashes).
3. Real zero-backprop Chinese concept streams from CONCEPT_PATH using pure Chinese even
   topics {0, 2, 4, 6, 8, 10, 12, 14} and a strictly causal online sensory frontend
   (CausalDentateSensor: Welford online channel homeostasis + fixed DG 64->128 expansion).

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.scale_stream_bench
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from fieldmind.data import CONCEPT_PATH
from fieldmind.ep_chinese import ZeroBackpropChineseRuntime, load_ep_chinese_ebm
from fieldmind.live_switch_bench import SWITCH_ARMS, _live_switch_step
from fieldmind.living_attractor import (
    LivingField,
    LivingParams,
    LivingState,
    cosine,
    sample_patterns,
)
from fieldmind.living_behaviors import build_interleaved_stream

SCALE_SEEDS = [1001, 1002, 1003, 1004, 1005, 1006]
STREAM_SEEDS = list(range(1001, 1009))
ZH_SEEDS = list(range(1001, 1009))
OUTPUT = Path(__file__).with_name("scale_stream_results.json")

DENSE_CONFIGS = [
    (32, 6, 1.0),
    (64, 8, 1.0),
    (64, 12, 1.0),
    (64, 16, 1.0),
    (128, 16, 1.0),
    (128, 24, 1.0),
    (128, 32, 1.0),
]
SPARSE_CONFIGS = [
    (128, 16, 1.0),
    (128, 16, 0.5),
    (128, 16, 0.25),
]
CONTROL_CHECKPOINTS = {(64, 12, 1.0), (128, 16, 1.0)}

PURE_ZH_LEARNED_TOPICS = (0, 2, 4, 6, 8, 10)
PURE_ZH_DISTRACTOR_TOPIC = 12
PURE_ZH_NOVEL_TOPIC = 14
UNEVEN_DURS = (0.9, 1.2, 1.5, 1.8)
UNEVEN_GAPS = (0.0, 0.0, 0.6, 1.2)


class CausalDentateSensor:
    """Strictly causal online sensory homeostasis + fixed random Dentate Gyrus expansion.

    Updates Welford running mean/variance ONLY when encode(..., update=True) is called
    on past sensory inputs. Zero backpropagation and zero future/held-out leakage.
    """

    def __init__(self, in_dim: int, out_dim: int, seed: int = 42, gain: float = 2.2) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.gain = gain
        rng = np.random.default_rng(seed)
        self.w_dg = rng.normal(0.0, 1.0 / np.sqrt(float(in_dim)), size=(out_dim, in_dim))
        self.seen_n = 0
        self.mu = np.zeros(in_dim, dtype=np.float64)
        self.m2 = np.full(in_dim, 1e-2, dtype=np.float64)

    def encode(self, vec: NDArray[np.float64], *, update: bool = True) -> NDArray[np.float64]:
        v = np.asarray(vec, dtype=np.float64).reshape(self.in_dim)
        if update:
            self.seen_n += 1
            delta = v - self.mu
            self.mu = self.mu + delta / self.seen_n
            self.m2 = self.m2 + delta * (v - self.mu)
        if self.seen_n >= 2:
            std = np.sqrt(np.maximum(self.m2 / self.seen_n, 1e-3))
            vn = (v - self.mu) / std
        else:
            vn = v - v.mean()
        vn = vn * (np.sqrt(float(self.in_dim)) / max(float(np.linalg.norm(vn)), 1e-12))
        z = np.tanh(self.gain * (self.w_dg @ vn))
        z = z - z.mean()
        return z * (np.sqrt(float(self.out_dim)) / max(float(np.linalg.norm(z)), 1e-12))


class RawSensor:
    """Stateless centering + RMS normalization ablation (no channel homeostasis, no DG expansion)."""

    def __init__(self, in_dim: int) -> None:
        self.in_dim = in_dim
        self.out_dim = in_dim

    def encode(self, vec: NDArray[np.float64], *, update: bool = True) -> NDArray[np.float64]:
        del update
        v = np.asarray(vec, dtype=np.float64).reshape(self.in_dim)
        vc = v - v.mean()
        return vc * (np.sqrt(float(self.in_dim)) / max(float(np.linalg.norm(vc)), 1e-12))


def _probe_vector(
    field: LivingField,
    base_st: LivingState,
    vec: NDArray[np.float64],
    *,
    dt: float,
    live: bool,
    cue_frac: float = 1.0,
    cue_amp: float = 1.3,
    cue_dur: float = 1.0,
    free_dur: float = 8.0,
    seed: int = 0,
) -> LivingState:
    n = vec.shape[0]
    u = vec.copy()
    if cue_frac < 1.0:
        perm = np.random.default_rng(seed).permutation(n)
        k = max(1, min(n - 1, int(round(n * cue_frac))))
        mask_u = np.zeros(n, dtype=np.float64)
        mask_u[perm[:k]] = 1.0
        u = u * mask_u
    if live:
        ix = base_st.x.copy()
        ia = base_st.a.copy()
        iq = (
            base_st.q.copy()
            if base_st.q is not None
            else (np.zeros(n, dtype=np.float64) if field.params.k_adapt_rel > 0.0 else None)
        )
    else:
        ix = np.zeros(n, dtype=np.float64)
        ia = np.zeros(n, dtype=np.float64)
        iq = np.zeros(n, dtype=np.float64) if (base_st.q is not None or field.params.k_adapt_rel > 0.0) else None
    ic = base_st.c.copy() if base_st.c is not None else None
    s0 = LivingState(ix, ia, base_st.f, base_st.s, ic, iq)
    s1, _, _ = field.advance(s0, cue_dur, dt=dt, drive=cue_amp * u, learn=False)
    s2, _, _ = field.advance(s1, free_dur, dt=dt, drive=None, learn=False)
    return s2


def run_capacity_one(
    n_units: int,
    k_total: int,
    density: float,
    seed: int,
    mode: str,
    params: LivingParams,
    *,
    dt: float = 0.1,
) -> dict[str, float]:
    t0 = time.perf_counter()
    pats = sample_patterns(n_units, k_total, seed=seed + 10000, max_abs_cos=0.35)
    field, blank = LivingField.random(seed, size=n_units, mode=mode, density=density, params=params)
    st = blank
    rng = np.random.default_rng(seed + 30001)
    for start in range(0, k_total, 4):
        batch = pats[start : start + 4]
        ds, ts = build_interleaved_stream(batch, 6, rng, noise_std=0.15)
        st = field.run_episode(st, ds, ts, dt=dt, learn=True)
    st, _, _ = field.advance(st, 6.0, dt=dt, drive=None, learn=True)

    def avg_rest(sub: NDArray[np.float64], offset: int) -> float:
        vals = []
        for i, p in enumerate(sub):
            res = field.recall_probe(
                st,
                p,
                cue_frac=0.35,
                cue_amp=1.2,
                cue_dur=1.0,
                free_dur=8.0,
                dt=dt,
                rng=np.random.default_rng(seed + 60000 + offset + i),
            )
            vals.append(float(res["uncued_cos"]))
        return float(np.mean(vals))

    early_cos = avg_rest(pats[:4], 0)
    late_cos = avg_rest(pats[-4:], 1000)
    all_cos = avg_rest(pats, 2000)

    st_c, _, _ = field.advance(st, 1.0, dt=dt, drive=1.2 * pats[-1], learn=False)
    st_hold, _, _ = field.advance(st_c, 15.0, dt=dt, drive=None, learn=False)
    hold_cos = cosine(st_hold.x, pats[-1])

    _, live55_early, _ = _live_switch_step(field, st_hold, pats[0], 0.55, seed + 70001, dt, live=True)
    st_h1, h1, _ = _live_switch_step(field, st_hold, pats[0], 0.50, seed + 80001, dt, live=True)
    st_h2, h2, _ = _live_switch_step(field, st_h1, pats[k_total // 2], 0.50, seed + 80002, dt, live=True)
    st_h3, h3, _ = _live_switch_step(field, st_h2, pats[1], 0.50, seed + 80003, dt, live=True)
    _, h4, _ = _live_switch_step(field, st_h3, pats[-1], 0.50, seed + 80004, dt, live=True)
    hop4_50 = float(np.mean([h1, h2, h3, h4]))

    max_sv = float(np.max(np.linalg.svd(field.effective_weights(st), compute_uv=False)))
    return {
        "k_over_d": float(k_total / (density * (n_units - 1))),
        "early_cos": early_cos,
        "late_cos": late_cos,
        "all_cos": all_cos,
        "hold_cos": hold_cos,
        "live55_early": float(live55_early),
        "hop4_50": hop4_50,
        "max_sv": max_sv,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def run_capacity_suite(seeds: Sequence[int] = SCALE_SEEDS, *, dt: float = 0.1) -> dict[str, object]:
    dense_summary = []
    sparse_summary = []
    controls_summary = []

    for cfg in DENSE_CONFIGS:
        n, k, d = cfg
        rows = [run_capacity_one(n, k, d, s, "tag_capture", SWITCH_ARMS["hill_release"], dt=dt) for s in seeds]
        agg = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        dense_summary.append({"n": n, "k": k, "density": d, "arm": "tag_capture+hill", **agg})

        if cfg in CONTROL_CHECKPOINTS:
            for label, mode, params in (
                ("tag_capture+locked", "tag_capture", SWITCH_ARMS["locked"]),
                ("plain_hebb_attractor", "plain_hebb_attractor", LivingParams()),
            ):
                c_rows = [run_capacity_one(n, k, d, s, mode, params, dt=dt) for s in seeds]
                c_agg = {key: float(np.mean([r[key] for r in c_rows])) for key in c_rows[0]}
                controls_summary.append({"n": n, "k": k, "density": d, "arm": label, **c_agg})

    for n, k, d in SPARSE_CONFIGS:
        if d == 1.0:
            match = [x for x in dense_summary if x["n"] == n and x["k"] == k and x["density"] == 1.0][0]
            sparse_summary.append(match)
            continue
        rows = [run_capacity_one(n, k, d, s, "tag_capture", SWITCH_ARMS["hill_release"], dt=dt) for s in seeds]
        agg = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        sparse_summary.append({"n": n, "k": k, "density": d, "arm": "tag_capture+hill", **agg})

    return {
        "dense": dense_summary,
        "sparse": sparse_summary,
        "controls": controls_summary,
    }


def run_realistic_stream_one(
    seed: int,
    mode: str,
    params: LivingParams,
    *,
    n_units: int = 128,
    k_topics: int = 12,
    dt: float = 0.1,
) -> dict[str, float]:
    all_protos = sample_patterns(n_units, k_topics + 5, seed=seed + 11000, max_abs_cos=0.35)
    protos = all_protos[:k_topics]
    distractors = all_protos[k_topics : k_topics + 4]
    novel_proto = all_protos[k_topics + 4]

    field, blank = LivingField.random(seed, size=n_units, mode=mode, params=params)
    rng = np.random.default_rng(seed + 777)
    st = blank

    # 6 sequential 2-topic worlds, fresh noisy instances, uneven durations, 50% zero-gap jumps, ~36 flashes
    for p_idx in range(0, k_topics, 2):
        for _ in range(6):
            for tid in (p_idx, p_idx + 1):
                inst = protos[tid] + rng.normal(0.0, 0.35, size=n_units)
                dur = float(rng.choice(UNEVEN_DURS))
                gap = float(rng.choice(UNEVEN_GAPS))
                drive = 1.4 * inst + rng.normal(0.0, 0.25, size=n_units)
                st, _, _ = field.advance(st, dur, dt=dt, drive=drive, learn=True)
                if gap > 0.0:
                    st, _, _ = field.advance(st, gap, dt=dt, drive=None, learn=True)
            fv = distractors[int(rng.integers(0, len(distractors)))] + rng.normal(0.0, 0.35, size=n_units)
            st, _, _ = field.advance(st, 0.4, dt=dt, drive=1.5 * fv, learn=True)
            st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
    st, _, _ = field.advance(st, 8.0, dt=dt, drive=None, learn=True)

    # Probes on UNSEEN noisy instances (2 per topic)
    prng = np.random.default_rng(seed + 99000)
    early_hits, all_hits = [], []
    for tid in range(k_topics):
        for tr in range(2):
            q_vec = protos[tid] + prng.normal(0.0, 0.35, size=n_units)
            q_vec = q_vec * (np.sqrt(float(n_units)) / max(float(np.linalg.norm(q_vec)), 1e-12))
            s_out = _probe_vector(
                field, st, q_vec, dt=dt, live=False, cue_frac=0.50, seed=seed + 200 * tid + tr
            )
            hit = int(np.argmax([cosine(s_out.x, p) for p in protos]) == tid)
            all_hits.append(hit)
            if tid < 2:
                early_hits.append(hit)

    # Live hold on latest topic (k_topics - 1) for 12.0s
    st_hold = _probe_vector(field, st, protos[-1], dt=dt, live=False, cue_frac=1.0, free_dur=12.0)
    hold_ok = float(np.argmax([cosine(st_hold.x, p) for p in protos]) == k_topics - 1)

    # Live switch latest -> earliest topic 0 via unseen noisy 55% partial cues
    sw_hits = []
    for tr in range(2):
        qv = protos[0] + prng.normal(0.0, 0.35, size=n_units)
        qv = qv * (np.sqrt(float(n_units)) / max(float(np.linalg.norm(qv)), 1e-12))
        s_sw = _probe_vector(
            field, st_hold, qv, dt=dt, live=True, cue_frac=0.55, seed=seed + 71000 + tr
        )
        sw_hits.append(int(np.argmax([cosine(s_sw.x, p) for p in protos]) == 0))

    # 4-hop roaming: last -> 0 -> mid -> 1 -> last using 55% unseen noisy cues
    targets = [0, k_topics // 2, 1, k_topics - 1]
    cur = st_hold
    hop_hits = []
    for hi, tgt in enumerate(targets):
        qv = protos[tgt] + prng.normal(0.0, 0.35, size=n_units)
        qv = qv * (np.sqrt(float(n_units)) / max(float(np.linalg.norm(qv)), 1e-12))
        cur = _probe_vector(field, cur, qv, dt=dt, live=True, cue_frac=0.55, seed=seed + 81000 + hi)
        hop_hits.append(int(np.argmax([cosine(cur.x, p) for p in protos]) == tgt))

    # Unlabelled familiarity vs novelty surprise ratio
    n_vec = prng.normal(0.0, 0.35, size=n_units)
    fam_v = protos[0] + n_vec
    nov_v = novel_proto + n_vec
    _, _, fe = field.advance(st, 1.5, dt=dt, drive=1.4 * fam_v, learn=True, record_trace=True)
    _, _, ne = field.advance(st, 1.5, dt=dt, drive=1.4 * nov_v, learn=True, record_trace=True)
    e_rat = float(np.mean(ne) / max(float(np.mean(fe)), 1e-12))
    max_sv = float(np.max(np.linalg.svd(field.effective_weights(st), compute_uv=False)))

    return {
        "early_acc": float(np.mean(early_hits)),
        "all_acc": float(np.mean(all_hits)),
        "hold_ok": hold_ok,
        "live_sw55": float(np.mean(sw_hits)),
        "hop4_55": float(np.mean(hop_hits)),
        "e_rat": e_rat,
        "max_sv": max_sv,
    }


def run_realistic_stream_suite(seeds: Sequence[int] = STREAM_SEEDS, *, dt: float = 0.1) -> dict[str, object]:
    arms = (
        ("tag_capture+hill", "tag_capture", SWITCH_ARMS["hill_release"]),
        ("tag_capture+locked", "tag_capture", SWITCH_ARMS["locked"]),
        ("single_ee+hill", "single_layer_ee", SWITCH_ARMS["hill_release"]),
        ("plain_hebb_attractor", "plain_hebb_attractor", LivingParams()),
    )
    summary = {}
    for label, mode, params in arms:
        rows = [run_realistic_stream_one(s, mode, params, dt=dt) for s in seeds]
        summary[label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return summary


def load_pure_chinese_embeddings() -> dict[int, NDArray[np.float64]]:
    """Encode real pure-Chinese even topics {0,2,4,6,8,10,12,14} via frozen 0-BP encoder."""
    model, _ = load_ep_chinese_ebm()
    rt = ZeroBackpropChineseRuntime(model)
    rows = [json.loads(line) for line in CONCEPT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_topic: dict[int, list[str]] = defaultdict(list)
    for r in rows:
        t = r.get("topic")
        ans = r.get("answer")
        if isinstance(t, int) and t in (*PURE_ZH_LEARNED_TOPICS, PURE_ZH_DISTRACTOR_TOPIC, PURE_ZH_NOVEL_TOPIC) and ans:
            by_topic[t].append(str(ans))
    return {t: np.asarray(rt.encode_numpy(by_topic[t]), dtype=np.float64) for t in sorted(by_topic)}


def run_real_chinese_one(
    embs: dict[int, NDArray[np.float64]],
    seed: int,
    mode: str,
    params: LivingParams,
    *,
    use_dg: bool = True,
    dt: float = 0.1,
) -> dict[str, float]:
    n_units = 128 if use_dg else 64
    sensor = CausalDentateSensor(64, 128, seed=42, gain=2.2) if use_dg else RawSensor(64)
    field, blank = LivingField.random(seed, size=n_units, mode=mode, params=params)
    rng = np.random.default_rng(seed + 777)
    st = blank
    learned = PURE_ZH_LEARNED_TOPICS

    # Stream 6 pure Chinese topics in 3 sequential 2-topic worlds, uneven durations, 50% zero-gap jumps
    for p_idx in range(0, len(learned), 2):
        pair = learned[p_idx : p_idx + 2]
        for rep in range(6):
            for tid in pair:
                sv = sensor.encode(embs[tid][(rep * 2) % 12], update=True)
                dur = float(rng.choice(UNEVEN_DURS))
                gap = float(rng.choice(UNEVEN_GAPS))
                drive = 1.4 * sv + rng.normal(0.0, 0.20, size=n_units)
                st, _, _ = field.advance(st, dur, dt=dt, drive=drive, learn=True)
                if gap > 0.0:
                    st, _, _ = field.advance(st, gap, dt=dt, drive=None, learn=True)
            fv = sensor.encode(embs[PURE_ZH_DISTRACTOR_TOPIC][int(rng.integers(0, 12))], update=False)
            st, _, _ = field.advance(st, 0.4, dt=dt, drive=1.5 * fv, learn=True)
            st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
    st, _, _ = field.advance(st, 8.0, dt=dt, drive=None, learn=True)

    # Freeze sensor stats at readout (strictly causal: zero peeking at held-out sentences [12:16])
    tcents = [sensor.encode(embs[t][:12].mean(axis=0), update=False) for t in learned]

    early_hits, all_hits = [], []
    for i, tid in enumerate(learned):
        for k_i in range(4):
            vec = sensor.encode(embs[tid][12 + k_i], update=False)
            s_out = _probe_vector(
                field, st, vec, dt=dt, live=False, cue_frac=0.50, seed=seed + 100 * i + k_i
            )
            hit = int(np.argmax([cosine(s_out.x, c) for c in tcents]) == i)
            all_hits.append(hit)
            if i < 2:
                early_hits.append(hit)

    st_hold = _probe_vector(field, st, tcents[-1], dt=dt, live=False, cue_frac=1.0, free_dur=12.0)
    hold_ok = float(np.argmax([cosine(st_hold.x, c) for c in tcents]) == len(learned) - 1)

    # Live switch latest topic (10) -> earliest topic (0) using UNSEEN Chinese paraphrases [12:16]
    sw_hits = []
    for k_i in range(4):
        vec = sensor.encode(embs[learned[0]][12 + k_i], update=False)
        s_sw = _probe_vector(
            field, st_hold, vec, dt=dt, live=True, cue_frac=0.55, seed=seed + 71000 + k_i
        )
        sw_hits.append(int(np.argmax([cosine(s_sw.x, c) for c in tcents]) == 0))

    # 4-hop live roaming across UNSEEN Chinese paraphrases: 10 -> 0 -> 6 -> 2 -> 10
    target_indices = [0, 3, 1, len(learned) - 1]
    cur = st_hold
    hop_hits = []
    for hi, ti in enumerate(target_indices):
        vec = sensor.encode(embs[learned[ti]][12 + hi], update=False)
        cur = _probe_vector(
            field, cur, vec, dt=dt, live=True, cue_frac=0.55, seed=seed + 81000 + hi
        )
        hop_hits.append(int(np.argmax([cosine(cur.x, c) for c in tcents]) == ti))

    # Unlabelled familiarity vs novelty on UNSEEN Chinese sentences (Topic 0 vs never-seen Topic 14)
    fam_v = sensor.encode(embs[learned[0]][15], update=False)
    nov_v = sensor.encode(embs[PURE_ZH_NOVEL_TOPIC][15], update=False)
    _, _, fe = field.advance(st, 1.5, dt=dt, drive=1.4 * fam_v, learn=True, record_trace=True)
    _, _, ne = field.advance(st, 1.5, dt=dt, drive=1.4 * nov_v, learn=True, record_trace=True)
    e_rat = float(np.mean(ne) / max(float(np.mean(fe)), 1e-12))
    max_sv = float(np.max(np.linalg.svd(field.effective_weights(st), compute_uv=False)))

    return {
        "early_acc": float(np.mean(early_hits)),
        "all_acc": float(np.mean(all_hits)),
        "hold_ok": hold_ok,
        "live_sw55": float(np.mean(sw_hits)),
        "hop4_55": float(np.mean(hop_hits)),
        "e_rat": e_rat,
        "max_sv": max_sv,
    }


def run_real_chinese_stream_suite(
    embs: dict[int, NDArray[np.float64]],
    seeds: Sequence[int] = ZH_SEEDS,
    *,
    dt: float = 0.1,
) -> dict[str, object]:
    arms = (
        ("tag_capture+hill (causal_dg128)", "tag_capture", SWITCH_ARMS["hill_release"], True),
        ("tag_capture(c0=0.18)+hill (causal_dg128)", "tag_capture", replace(SWITCH_ARMS["hill_release"], c0_tag=0.18), True),
        ("tag_capture+locked (causal_dg128)", "tag_capture", SWITCH_ARMS["locked"], True),
        ("single_ee+hill (causal_dg128)", "single_layer_ee", SWITCH_ARMS["hill_release"], True),
        ("plain_hebb (causal_dg128)", "plain_hebb_attractor", LivingParams(), True),
        ("tag_capture+hill (raw_64)", "tag_capture", SWITCH_ARMS["hill_release"], False),
    )
    summary = {}
    for label, mode, params, use_dg in arms:
        rows = [run_real_chinese_one(embs, s, mode, params, use_dg=use_dg, dt=dt) for s in seeds]
        summary[label] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return summary


def print_results(cap: dict[str, object], stream: dict[str, object], zh: dict[str, object], zh_dt005: dict[str, object]) -> None:
    print("\n=== Suite 1: Capacity & Sparse Graph Scaling (6 seeds, dt=0.1) ===")
    print(f"{'N':>3s} {'K':>3s} {'dens':>4s} {'K/d':>5s} {'arm':20s} | {'early':>5s} {'late':>5s} {'all':>5s} | {'hold':>5s} {'l55':>5s} {'hop4':>5s} | {'sv':>5s} {'sec':>4s}")
    for row in cap["dense"]:
        print(
            f"{row['n']:3d} {row['k']:3d} {row['density']:4.2f} {row['k_over_d']:5.3f} {row['arm']:20s} | "
            f"{row['early_cos']:5.3f} {row['late_cos']:5.3f} {row['all_cos']:5.3f} | "
            f"{row['hold_cos']:5.3f} {row['live55_early']:5.3f} {row['hop4_50']:5.3f} | "
            f"{row['max_sv']:5.3f} {row['elapsed_sec']:4.2f}"
        )
    print("-- Sparse Graph Scaling (N=128, K=16) --")
    for row in cap["sparse"]:
        print(
            f"{row['n']:3d} {row['k']:3d} {row['density']:4.2f} {row['k_over_d']:5.3f} {row['arm']:20s} | "
            f"{row['early_cos']:5.3f} {row['late_cos']:5.3f} {row['all_cos']:5.3f} | "
            f"{row['hold_cos']:5.3f} {row['live55_early']:5.3f} {row['hop4_50']:5.3f} | "
            f"{row['max_sv']:5.3f} {row['elapsed_sec']:4.2f}"
        )
    print("-- Checkpoint Controls --")
    for row in cap["controls"]:
        print(
            f"{row['n']:3d} {row['k']:3d} {row['density']:4.2f} {row['k_over_d']:5.3f} {row['arm']:20s} | "
            f"{row['early_cos']:5.3f} {row['late_cos']:5.3f} {row['all_cos']:5.3f} | "
            f"{row['hold_cos']:5.3f} {row['live55_early']:5.3f} {row['hop4_50']:5.3f} | "
            f"{row['max_sv']:5.3f} {row['elapsed_sec']:4.2f}"
        )

    print("\n=== Suite 2: Realistic Non-Ideal Continuous Stream (N=128, K=12, 8 seeds, dt=0.1) ===")
    print(f"{'arm':22s} | {'early':>5s} {'all':>5s} | {'hold':>5s} {'sw55':>5s} {'hop4':>5s} | {'e_rat':>5s} {'sv':>5s}")
    for arm, r in stream.items():
        print(
            f"{arm:22s} | {r['early_acc']:5.3f} {r['all_acc']:5.3f} | "
            f"{r['hold_ok']:5.3f} {r['live_sw55']:5.3f} {r['hop4_55']:5.3f} | "
            f"{r['e_rat']:5.2f} {r['max_sv']:5.3f}"
        )

    print("\n=== Suite 3: Real 0-BP Chinese Concept Stream (6 pure Chinese topics, 8 seeds, dt=0.1) ===")
    print(f"{'arm':40s} | {'early':>5s} {'all':>5s} | {'hold':>5s} {'sw55':>5s} {'hop4':>5s} | {'e_rat':>5s} {'sv':>5s}")
    for arm, r in zh.items():
        print(
            f"{arm:40s} | {r['early_acc']:5.3f} {r['all_acc']:5.3f} | "
            f"{r['hold_ok']:5.3f} {r['live_sw55']:5.3f} {r['hop4_55']:5.3f} | "
            f"{r['e_rat']:5.2f} {r['max_sv']:5.3f}"
        )

    print("\n=== Suite 3 dt-Check (2 seeds, dt=0.05) ===")
    for arm, r in zh_dt005.items():
        print(
            f"{arm:40s} | {r['early_acc']:5.3f} {r['all_acc']:5.3f} | "
            f"{r['hold_ok']:5.3f} {r['live_sw55']:5.3f} {r['hop4_55']:5.3f} | "
            f"{r['e_rat']:5.2f} {r['max_sv']:5.3f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    cap = run_capacity_suite(SCALE_SEEDS, dt=0.1)
    stream = run_realistic_stream_suite(STREAM_SEEDS, dt=0.1)
    embs = load_pure_chinese_embeddings()
    zh = run_real_chinese_stream_suite(embs, ZH_SEEDS, dt=0.1)
    zh_dt005 = run_real_chinese_stream_suite(embs, ZH_SEEDS[:2], dt=0.05)
    print_results(cap, stream, zh, zh_dt005)
    elapsed = time.perf_counter() - t0

    payload = {
        "protocol": {
            "scale_seeds": SCALE_SEEDS,
            "stream_seeds": STREAM_SEEDS,
            "zh_seeds": ZH_SEEDS,
            "pure_zh_learned_topics": list(PURE_ZH_LEARNED_TOPICS),
            "pure_zh_distractor_topic": PURE_ZH_DISTRACTOR_TOPIC,
            "pure_zh_novel_topic": PURE_ZH_NOVEL_TOPIC,
            "uneven_durs": list(UNEVEN_DURS),
            "uneven_gaps": list(UNEVEN_GAPS),
            "elapsed_sec": round(elapsed, 3),
        },
        "capacity_scaling": cap,
        "realistic_stream": stream,
        "real_chinese_stream_dt01": zh,
        "real_chinese_stream_dt005": zh_dt005,
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
