"""Live Attractor Switching Benchmark — Breaking Mood Inertia via Local Contradiction Release.

Compares 4 unified (learning + inference) ODE configurations on top of mode="tag_capture":
- locked:         g_adapt=0.25, k_adapt_rel=0.0  (original strong inertia)
- static_adapt:   g_adapt=1.20, k_adapt_rel=0.0  (naive stronger fatigue)
- linear_release: g_adapt=0.25, k_adapt_rel=3.0, tau_q=0.8, rel_hill=False
- hill_release:   g_adapt=0.25, k_adapt_rel=5.0, tau_q=1.0, q0_rel=0.40, rel_hill=True

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.live_switch_bench
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from fieldmind.living_attractor import LivingField, LivingParams, LivingState, cosine, sample_patterns
from fieldmind.living_behaviors import (
    CUE_AMP,
    CUE_DUR,
    FREE_DUR,
    NOISE_STD,
    N_UNITS,
    build_interleaved_stream,
)
from fieldmind.noise_filter_bench import FAKE_AMP, FAKE_DUR, FAKE_REST, N_FAKES, SETTLE_DUR

SEEDS = list(range(1001, 1025))
DT_CHECK_SEEDS = SEEDS[:8]
OUTPUT = Path(__file__).with_name("live_switch_results.json")

SWITCH_ARMS: dict[str, LivingParams] = {
    "locked": LivingParams(g_adapt=0.25, k_adapt_rel=0.0),
    "static_adapt": LivingParams(g_adapt=1.20, k_adapt_rel=0.0),
    "linear_release": LivingParams(g_adapt=0.25, k_adapt_rel=3.0, tau_q=0.8, rel_hill=False),
    "hill_release": LivingParams(g_adapt=0.25, k_adapt_rel=5.0, tau_q=1.0, q0_rel=0.40, rel_hill=True),
}


def _live_switch_step(
    field: LivingField,
    state: LivingState,
    target: NDArray[np.float64],
    cue_frac: float,
    seed: int,
    dt: float,
    *,
    live: bool = True,
    record_trace: bool = False,
) -> tuple[LivingState, float, dict[str, list[float]] | None]:
    n = target.shape[0]
    rng = np.random.default_rng(seed)
    n_cue = max(1, min(n - 1, int(round(n * cue_frac))))
    perm = rng.permutation(n)
    cue_idx, unc_idx = perm[:n_cue], perm[n_cue:]
    cue_drive = np.zeros(n, dtype=np.float64)
    cue_drive[cue_idx] = CUE_AMP * target[cue_idx]

    if live:
        q0 = (
            state.q.copy()
            if state.q is not None
            else (np.zeros(n, dtype=np.float64) if field.params.k_adapt_rel > 0.0 else None)
        )
        start = LivingState(state.x.copy(), state.a.copy(), state.f.copy(), state.s.copy(), state.c.copy() if state.c is not None else None, q0)
    else:
        q0 = np.zeros(n, dtype=np.float64) if (state.q is not None or field.params.k_adapt_rel > 0.0) else None
        start = LivingState(np.zeros(n), np.zeros(n), state.f.copy(), state.s.copy(), state.c.copy() if state.c is not None else None, q0)

    if not record_trace:
        mid, _, _ = field.advance(start, CUE_DUR, dt=dt, drive=cue_drive, learn=False, record_trace=False)
        end, _, _ = field.advance(mid, FREE_DUR, dt=dt, drive=None, learn=False, record_trace=False)
        return end, cosine(end.x[unc_idx], target[unc_idx]), None

    # Step-by-step trace for plotting/inspection of q(t), cos_D(t), cos_A(t)
    steps_cue = round(CUE_DUR / dt)
    steps_free = round(FREE_DUR / dt)
    cur = start
    x_list = [cur.x.copy()]
    q_list = [float(np.mean(cur.q)) if cur.q is not None else 0.0]
    for k in range(steps_cue + steps_free):
        u = cue_drive if k < steps_cue else None
        cur, _, _ = field.advance(cur, dt, dt=dt, drive=u, learn=False, record_trace=False)
        x_list.append(cur.x.copy())
        q_list.append(float(np.mean(cur.q)) if cur.q is not None else 0.0)
    trace = {
        "t": [round(i * dt, 4) for i in range(len(x_list))],
        "cos_target": [round(cosine(xv, target), 4) for xv in x_list],
        "mean_q": [round(qv, 4) for qv in q_list],
    }
    return cur, cosine(cur.x[unc_idx], target[unc_idx]), trace


def _probe_pair(
    field: LivingField,
    state: LivingState,
    patterns: Sequence[NDArray[np.float64]],
    cue_frac: float,
    seed: int,
    dt: float,
    *,
    live: bool,
) -> float:
    vals = []
    for i, pat in enumerate(patterns):
        _, c, _ = _live_switch_step(field, state, pat, cue_frac, seed + 100 * i, dt, live=live)
        vals.append(c)
    return float(np.mean(vals))


def run_seed(seed: int, dt: float, *, capture_trace: bool = False) -> dict[str, object]:
    pats = sample_patterns(N_UNITS, 4, seed=seed + 10000, max_abs_cos=0.35)
    A, B, C, D = pats
    fakes = sample_patterns(N_UNITS, N_FAKES, seed=seed + 88000, max_abs_cos=0.65)
    zero = np.zeros(N_UNITS, dtype=np.float64)

    s1_d, s1_t = build_interleaved_stream([A, B], 6, np.random.default_rng(seed + 30001), noise_std=NOISE_STD)
    s2_d, s2_t = build_interleaved_stream([C, D], 8, np.random.default_rng(seed + 30002), noise_std=NOISE_STD)

    fk_d: list[NDArray[np.float64]] = []
    fk_t: list[float] = []
    for fk in fakes:
        fk_d.extend([FAKE_AMP * fk, zero])
        fk_t.extend([FAKE_DUR, FAKE_REST])
    cd_fk_d, cd_fk_t = build_interleaved_stream([C, D], 6, np.random.default_rng(seed + 102), noise_std=NOISE_STD)

    jit_vec = np.random.default_rng(seed + 901).choice((-1.0, 1.0), size=N_UNITS)

    arm_results: dict[str, object] = {}
    traces: dict[str, object] = {}

    for arm, params in SWITCH_ARMS.items():
        field, blank = LivingField.random(seed, size=N_UNITS, mode="tag_capture", params=params)

        # 1. Blank decay check
        b1, _, _ = field.advance(blank, 1.0, dt=dt, drive=1.2 * A, learn=False)
        b2, _, _ = field.advance(b1, 15.0, dt=dt, drive=None, learn=False)
        blank_rms = float(np.sqrt(np.mean(b2.x * b2.x)))

        # 2. Unified continual learning A,B -> C,D
        st_ab = field.run_episode(blank, s1_d, s1_t, dt=dt, learn=True)
        st_cd = field.run_episode(st_ab, s2_d, s2_t, dt=dt, learn=True)
        st_cd, _, _ = field.advance(st_cd, 6.0, dt=dt, drive=None, learn=True)

        rest_ab = _probe_pair(field, st_cd, [A, B], 0.35, seed + 61000, dt, live=False)
        rest_cd = _probe_pair(field, st_cd, [C, D], 0.35, seed + 62000, dt, live=False)
        live55_after_cd = _probe_pair(field, st_cd, [A, B], 0.55, seed + 63000, dt, live=True)

        # 3. 20s live hold stability on D
        st_cueD, _, _ = field.advance(st_cd, 1.0, dt=dt, drive=1.2 * D, learn=False)
        st_holdD, _, _ = field.advance(st_cueD, 20.0, dt=dt, drive=None, learn=False)
        hold_D_cos = cosine(st_holdD.x, D)
        hold_alive = float(np.sqrt(np.mean(st_holdD.x * st_holdD.x)))

        # 4. Random jitter resistance (amp=0.50 and amp=0.65)
        j05_p, _, _ = field.advance(st_holdD, 1.0, dt=dt, drive=0.50 * jit_vec, learn=False)
        j05_e, _, _ = field.advance(j05_p, 8.0, dt=dt, drive=None, learn=False)
        jit05_stay_D = cosine(j05_e.x, D)

        j65_p, _, _ = field.advance(st_holdD, 1.0, dt=dt, drive=0.65 * jit_vec, learn=False)
        j65_e, _, _ = field.advance(j65_p, 8.0, dt=dt, drive=None, learn=False)
        jit065_stay_D = cosine(j65_e.x, D)

        # 5. Live switching D -> A/B across cue fractions
        live35 = _probe_pair(field, st_holdD, [A, B], 0.35, seed + 71000, dt, live=True)
        live45 = _probe_pair(field, st_holdD, [A, B], 0.45, seed + 72000, dt, live=True)
        live55 = _probe_pair(field, st_holdD, [A, B], 0.55, seed + 73000, dt, live=True)

        if capture_trace and arm in ("locked", "hill_release"):
            _, _, tr = _live_switch_step(
                field, st_holdD, A, 0.55, seed + 73000, dt, live=True, record_trace=True
            )
            assert tr is not None
            # Also track cos_D along the same trajectory
            cur = LivingState(
                st_holdD.x.copy(), st_holdD.a.copy(), st_holdD.f.copy(), st_holdD.s.copy(),
                st_holdD.c.copy() if st_holdD.c is not None else None,
                st_holdD.q.copy() if st_holdD.q is not None else None,
            )
            rng_tr = np.random.default_rng(seed + 73000)
            perm_tr = rng_tr.permutation(N_UNITS)
            cue_idx_tr = perm_tr[: int(round(N_UNITS * 0.55))]
            u_tr = np.zeros(N_UNITS)
            u_tr[cue_idx_tr] = CUE_AMP * A[cue_idx_tr]
            cos_d_list = [round(cosine(cur.x, D), 4)]
            for k in range(round((CUE_DUR + FREE_DUR) / dt)):
                u = u_tr if k < round(CUE_DUR / dt) else None
                cur, _, _ = field.advance(cur, dt, dt=dt, drive=u, learn=False, record_trace=False)
                cos_d_list.append(round(cosine(cur.x, D), 4))
            tr["cos_D"] = cos_d_list
            traces[arm] = tr

        # 6. Continuous 4-hop roaming D -> A -> C -> B -> D (50% cue, NO reset)
        st_h1, hop1_A, _ = _live_switch_step(field, st_holdD, A, 0.50, seed + 81000, dt, live=True)
        st_h2, hop2_C, _ = _live_switch_step(field, st_h1, C, 0.50, seed + 82000, dt, live=True)
        st_h3, hop3_B, _ = _live_switch_step(field, st_h2, B, 0.50, seed + 83000, dt, live=True)
        _, hop4_D, _ = _live_switch_step(field, st_h3, D, 0.50, seed + 84000, dt, live=True)
        hop4_mean = float(np.mean([hop1_A, hop2_C, hop3_B, hop4_D]))

        # 7. Unified 48-fake-shock storm non-regression
        sf_ab, _, _ = field.advance(field.run_episode(blank, s1_d, s1_t, dt=dt, learn=True), SETTLE_DUR, dt=dt, learn=True)
        s_before = sf_ab.s.copy()
        sf_fk, _, _ = field.advance(field.run_episode(sf_ab, fk_d, fk_t, dt=dt, learn=True), SETTLE_DUR, dt=dt, learn=True)
        fk_ds = float(np.linalg.norm(sf_fk.s - s_before))
        sf_post, _, _ = field.advance(field.run_episode(sf_fk, cd_fk_d, cd_fk_t, dt=dt, learn=True), SETTLE_DUR, dt=dt, learn=True)
        post_ab = _probe_pair(field, sf_post, [A, B], 0.35, seed + 91000, dt, live=False)
        post_cd = _probe_pair(field, sf_post, [C, D], 0.35, seed + 92000, dt, live=False)

        arm_results[arm] = {
            "blank_rms": blank_rms,
            "rest_ab": rest_ab,
            "rest_cd": rest_cd,
            "live55_after_cd": live55_after_cd,
            "hold_D_cos": hold_D_cos,
            "hold_alive": hold_alive,
            "jit05_stay_D": jit05_stay_D,
            "jit065_stay_D": jit065_stay_D,
            "live35": live35,
            "live45": live45,
            "live55": live55,
            "hop1_A": hop1_A,
            "hop2_C": hop2_C,
            "hop3_B": hop3_B,
            "hop4_D": hop4_D,
            "hop4_mean": hop4_mean,
            "fk_ds": fk_ds,
            "post_ab": post_ab,
            "post_cd": post_cd,
        }

    out: dict[str, object] = {"seed": seed, "arms": arm_results}
    if traces:
        out["traces"] = traces
    return out


def summarize(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for arm in SWITCH_ARMS:
        keys = rows[0]["arms"][arm].keys()
        summary[arm] = {k: float(np.mean([r["arms"][arm][k] for r in rows])) for k in keys}
    return summary


def print_summary(label: str, summary: dict[str, object]) -> None:
    print(f"\n=== {label} ===")
    print(
        f"{'arm':16s} | {'blank':>5s} | {'holdD':>5s} | {'alive':>5s} | {'jit05':>5s} | {'jit65':>5s} | "
        f"{'l35':>5s} | {'l45':>5s} | {'l55':>5s} | {'l55cd':>5s} | {'hop4':>5s} | {'restAB':>6s} | {'fk_ds':>5s} | {'pstAB':>5s}"
    )
    for arm in SWITCH_ARMS:
        s = summary[arm]
        print(
            f"{arm:16s} | {s['blank_rms']:5.3f} | {s['hold_D_cos']:5.3f} | {s['hold_alive']:5.3f} | "
            f"{s['jit05_stay_D']:5.3f} | {s['jit065_stay_D']:5.3f} | {s['live35']:5.3f} | "
            f"{s['live45']:5.3f} | {s['live55']:5.3f} | {s['live55_after_cd']:5.3f} | "
            f"{s['hop4_mean']:5.3f} | {s['rest_ab']:6.3f} | {s['fk_ds']:5.3f} | {s['post_ab']:5.3f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    rows_dt01 = []
    traces = None
    for i, seed in enumerate(SEEDS):
        r = run_seed(seed, dt=0.1, capture_trace=(i == 0))
        if "traces" in r:
            traces = r.pop("traces")
        rows_dt01.append(r)
    summary_dt01 = summarize(rows_dt01)
    print_summary("24 Networks, dt=0.1 (unified tag_capture)", summary_dt01)

    rows_dt005 = [run_seed(seed, dt=0.05) for seed in DT_CHECK_SEEDS]
    summary_dt005 = summarize(rows_dt005)
    print_summary("8 Networks dt-Check, dt=0.05", summary_dt005)

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": {
            "n_units": N_UNITS,
            "seeds": SEEDS,
            "dt_check_seeds": DT_CHECK_SEEDS,
            "arms": {k: vars(v) for k, v in SWITCH_ARMS.items()},
            "elapsed_sec": round(elapsed, 3),
        },
        "summary_dt01": summary_dt01,
        "summary_dt005": summary_dt005,
        "sample_traces": traces,
        "runs_dt01": rows_dt01,
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
