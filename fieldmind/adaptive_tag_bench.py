"""Cross-World Single-Parameter Benchmark for Adaptive Local Capture Threshold (adaptive_tag).

Proves that ONE single parameter set (mode="adaptive_tag" + hill_release) conquers BOTH:
- World A: N=32 48-fake-shock storm, high sensory noise (std=1.0), and 75% cluttered world.
- World B: N=128 real zero-backprop pure-Chinese concept stream (6 math-fraction topics).

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.adaptive_tag_bench
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from fieldmind.live_switch_bench import SWITCH_ARMS
from fieldmind.living_attractor import LivingField, LivingParams, sample_patterns
from fieldmind.living_behaviors import (
    NOISE_STD,
    PULSE_AMP,
    PULSE_DUR,
    REST_DUR,
    build_interleaved_stream,
)
from fieldmind.noise_filter_bench import (
    CLUTTER_FLASHES_PER_REAL,
    CLUTTER_REST,
    FAKE_AMP,
    FAKE_DUR,
    FAKE_REST,
    HIGH_NOISE_STD,
    N_FAKES,
    SETTLE_DUR,
    _probe_group_cos,
    _settle,
)
from fieldmind.scale_stream_bench import load_pure_chinese_embeddings, run_real_chinese_one

SEEDS = list(range(1001, 1009))
OUTPUT = Path(__file__).with_name("adaptive_tag_results.json")

ADAPTIVE_PARAMS = LivingParams(
    g_adapt=0.25,
    k_adapt_rel=5.0,
    tau_q=1.0,
    q0_rel=0.40,
    rel_hill=True,
    gamma_c=0.95,
    c_floor=0.04,
    tau_theta=14.0,
)

BENCH_ARMS: tuple[tuple[str, str, LivingParams], ...] = (
    ("adaptive_tag+hill", "adaptive_tag", ADAPTIVE_PARAMS),
    ("fixed_c030+hill", "tag_capture", SWITCH_ARMS["hill_release"]),
    ("fixed_c018+hill", "tag_capture", replace(SWITCH_ARMS["hill_release"], c0_tag=0.18)),
    ("single_ee+hill", "single_layer_ee", SWITCH_ARMS["hill_release"]),
)


def run_world_a_one(seed: int, mode: str, params: LivingParams, *, dt: float = 0.1) -> dict[str, float]:
    n_units = 32
    pats = sample_patterns(n_units, 4, seed=seed + 10000, max_abs_cos=0.35)
    A, B, C, D = pats
    fakes = sample_patterns(n_units, N_FAKES, seed=seed + 88000, max_abs_cos=0.65)
    zero = np.zeros(n_units, dtype=np.float64)

    field, blank = LivingField.random(seed, size=n_units, mode=mode, params=params)

    # Stress 1: 48 brief fake shocks between AB and CD
    d1, t1 = build_interleaved_stream([A, B], 6, np.random.default_rng(seed + 101), noise_std=NOISE_STD)
    fk_d, fk_t = [], []
    for fk in fakes:
        fk_d.extend([FAKE_AMP * fk, zero])
        fk_t.extend([FAKE_DUR, FAKE_REST])
    d2, t2 = build_interleaved_stream([C, D], 6, np.random.default_rng(seed + 102), noise_std=NOISE_STD)

    st_ab = _settle(field, field.run_episode(blank, d1, t1, dt=dt, learn=True), dt)
    s_before = st_ab.s.copy()
    st_fk = _settle(field, field.run_episode(st_ab, fk_d, fk_t, dt=dt, learn=True), dt)
    fk_ds = float(np.linalg.norm(st_fk.s - s_before))
    ab_after_fakes = _probe_group_cos(field, st_fk, [A, B], seed + 61000, dt)
    st_post = _settle(field, field.run_episode(st_fk, d2, t2, dt=dt, learn=True), dt)
    post_ab = _probe_group_cos(field, st_post, [A, B], seed + 62000, dt)
    post_cd = _probe_group_cos(field, st_post, [C, D], seed + 62500, dt)

    # Stress 2: High sensory noise (std=1.0, amp=1.4)
    h1_d, h1_t = build_interleaved_stream([A, B], 10, np.random.default_rng(seed + 201), noise_std=HIGH_NOISE_STD)
    h2_d, h2_t = build_interleaved_stream([C, D], 10, np.random.default_rng(seed + 202), noise_std=HIGH_NOISE_STD)
    st_hn = _settle(
        field,
        field.run_episode(field.run_episode(blank, h1_d, h1_t, dt=dt, learn=True), h2_d, h2_t, dt=dt, learn=True),
        dt,
    )
    hn_ab = _probe_group_cos(field, st_hn, [A, B], seed + 63000, dt)
    hn_cd = _probe_group_cos(field, st_hn, [C, D], seed + 63500, dt)

    # Stress 3: 75% cluttered world
    cl_d, cl_t = [], []
    rng_cl = np.random.default_rng(seed + 301)
    idx = 0
    for phase_pats in ([A, B], [C, D]):
        for _ in range(6):
            for pat in phase_pats:
                cl_d.append(PULSE_AMP * pat + rng_cl.normal(0.0, NOISE_STD, size=n_units))
                cl_t.append(PULSE_DUR)
                cl_d.append(zero)
                cl_t.append(REST_DUR)
                for _ in range(CLUTTER_FLASHES_PER_REAL):
                    cl_d.extend([FAKE_AMP * fakes[idx % N_FAKES], zero])
                    cl_t.extend([FAKE_DUR, CLUTTER_REST])
                    idx += 1
    st_cl = _settle(field, field.run_episode(blank, cl_d, cl_t, dt=dt, learn=True), dt)
    clutter_ab = _probe_group_cos(field, st_cl, [A, B], seed + 64000, dt)
    clutter_cd = _probe_group_cos(field, st_cl, [C, D], seed + 64500, dt)

    return {
        "fk_ds": fk_ds,
        "ab_after_fakes": ab_after_fakes,
        "post_ab": post_ab,
        "post_cd": post_cd,
        "hn_ab": hn_ab,
        "hn_cd": hn_cd,
        "clutter_ab": clutter_ab,
        "clutter_cd": clutter_cd,
    }


def _avg(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main() -> None:
    t0 = time.perf_counter()
    embs = load_pure_chinese_embeddings()
    world_a: dict[str, dict[str, float]] = {}
    world_b: dict[str, dict[str, float]] = {}

    for label, mode, params in BENCH_ARMS:
        ra = [run_world_a_one(s, mode, params, dt=0.1) for s in SEEDS]
        rb = [run_real_chinese_one(embs, s, mode, params, use_dg=True, dt=0.1) for s in SEEDS]
        world_a[label] = _avg(ra)
        world_b[label] = _avg(rb)

    dt005_a = _avg([run_world_a_one(s, "adaptive_tag", ADAPTIVE_PARAMS, dt=0.05) for s in SEEDS[:2]])
    dt005_b = _avg([run_real_chinese_one(embs, s, "adaptive_tag", ADAPTIVE_PARAMS, use_dg=True, dt=0.05) for s in SEEDS[:2]])

    print("\n=== Cross-World Single-Parameter Benchmark (8 seeds, dt=0.1) ===")
    print(
        f"{'arm':20s} | {'fk_ds':>5s} {'AB@fk':>5s} {'pstAB':>5s} {'hnAB':>5s} {'clAB':>5s} || "
        f"{'zhEar':>5s} {'zhAll':>5s} {'hold':>5s} {'sw55':>5s} {'hop4':>5s} {'sv':>5s}"
    )
    for label, _, _ in BENCH_ARMS:
        a = world_a[label]
        b = world_b[label]
        print(
            f"{label:20s} | {a['fk_ds']:5.3f} {a['ab_after_fakes']:5.3f} {a['post_ab']:5.3f} "
            f"{a['hn_ab']:5.3f} {a['clutter_ab']:5.3f} || "
            f"{b['early_acc']:5.3f} {b['all_acc']:5.3f} {b['hold_ok']:5.3f} "
            f"{b['live_sw55']:5.3f} {b['hop4_55']:5.3f} {b['max_sv']:5.3f}"
        )

    print("\n=== dt-Check (2 seeds, dt=0.05, adaptive_tag+hill) ===")
    print(
        f"World A: fk_ds={dt005_a['fk_ds']:.3f} postAB={dt005_a['post_ab']:.3f} hnAB={dt005_a['hn_ab']:.3f} clAB={dt005_a['clutter_ab']:.3f}"
    )
    print(
        f"World B: early={dt005_b['early_acc']:.3f} all={dt005_b['all_acc']:.3f} hold={dt005_b['hold_ok']:.3f} sw55={dt005_b['live_sw55']:.3f} hop4={dt005_b['hop4_55']:.3f}"
    )

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": {
            "seeds": SEEDS,
            "adaptive_params": vars(ADAPTIVE_PARAMS),
            "elapsed_sec": round(elapsed, 3),
        },
        "world_a_noise_filter": world_a,
        "world_b_real_chinese": world_b,
        "dt005_check_adaptive": {"world_a": dt005_a, "world_b": dt005_b},
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
