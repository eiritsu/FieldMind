"""High-Noise & Transient Fake-Shock Filtering Benchmark.

Compares:
- single_layer_ee: direct single-layer e_i*e_j into s (no cascade)
- living:          v1 linear f->s cascade + surprise-gated idle leak
- gated_cascade:   2-var nonlinear f-gated cascade
- tag_capture:     3-var Synaptic Tagging & Capture (slow local tag c + quartic gate)

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.noise_filter_bench
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from fieldmind.living_attractor import LivingField, LivingState, sample_patterns
from fieldmind.living_behaviors import (
    CUE_AMP,
    CUE_DUR,
    CUE_FRAC,
    FREE_DUR,
    NOISE_STD,
    N_UNITS,
    PULSE_AMP,
    PULSE_DUR,
    REST_DUR,
    build_interleaved_stream,
)

SEEDS = list(range(1001, 1025))
DT_CHECK_SEEDS = SEEDS[:8]
FILTER_ARMS = ("single_layer_ee", "living", "gated_cascade", "tag_capture")
OUTPUT = Path(__file__).with_name("noise_filter_results.json")

N_FAKES = 48
FAKE_DUR = 0.4
FAKE_AMP = 1.6
FAKE_REST = 1.6
SETTLE_DUR = 10.0
HIGH_NOISE_STD = 1.0
CLUTTER_FLASHES_PER_REAL = 3
CLUTTER_REST = 1.2
SV_THRESH = 0.45


def _probe_group_cos(
    field: LivingField,
    state: LivingState,
    patterns: Sequence[NDArray[np.float64]],
    seed: int,
    dt: float,
    *,
    n_trials: int = 2,
) -> float:
    vals = []
    for pi, pat in enumerate(patterns):
        for tr in range(n_trials):
            rng = np.random.default_rng(seed + 5000 * pi + 100 * tr)
            res = field.recall_probe(
                state,
                pat,
                cue_frac=CUE_FRAC,
                cue_amp=CUE_AMP,
                cue_dur=CUE_DUR,
                free_dur=FREE_DUR,
                dt=dt,
                rng=rng,
            )
            vals.append(float(res["uncued_cos"]))
    return float(np.mean(vals))


def _spectral_stats(field: LivingField, state: LivingState, n_signal: int) -> tuple[float, float]:
    w_eff = field.effective_weights(state)
    sv = np.linalg.svd(w_eff, compute_uv=False)
    eff_rank = float(np.sum(sv > SV_THRESH))
    tail = sv[n_signal:]
    noise_sv = float(np.sqrt(np.mean(tail * tail))) if tail.size else 0.0
    return eff_rank, noise_sv


def _settle(field: LivingField, state: LivingState, dt: float) -> LivingState:
    out, _, _ = field.advance(state, SETTLE_DUR, dt=dt, drive=None, learn=True, record_trace=False)
    return out


def _blank_for(field: LivingField, base_blank: LivingState, arm: str) -> LivingState:
    return LivingState(
        x=base_blank.x.copy(),
        a=base_blank.a.copy(),
        f=base_blank.f.copy(),
        s=base_blank.s.copy(),
        c=np.zeros_like(base_blank.f) if arm == "tag_capture" else None,
    )


def run_seed(seed: int, dt: float) -> dict[str, object]:
    pats = sample_patterns(N_UNITS, 6, seed=seed + 10000, max_abs_cos=0.35)
    A, B, C, D, E, F = pats
    fakes = sample_patterns(N_UNITS, N_FAKES, seed=seed + 88000, max_abs_cos=0.65)
    zero = np.zeros(N_UNITS, dtype=np.float64)

    # Stress 1 streams: clean AB -> 48 brief fake shocks -> clean CD
    s1_ab_d, s1_ab_t = build_interleaved_stream([A, B], 6, np.random.default_rng(seed + 101), noise_std=NOISE_STD)
    s1_fk_d: list[NDArray[np.float64]] = []
    s1_fk_t: list[float] = []
    for fk in fakes:
        s1_fk_d.extend([FAKE_AMP * fk, zero])
        s1_fk_t.extend([FAKE_DUR, FAKE_REST])
    s1_cd_d, s1_cd_t = build_interleaved_stream([C, D], 6, np.random.default_rng(seed + 102), noise_std=NOISE_STD)

    # Stress 2 streams: extreme high sensory noise (std=1.0, amp=1.4)
    s2_ab_d, s2_ab_t = build_interleaved_stream([A, B], 10, np.random.default_rng(seed + 201), noise_std=HIGH_NOISE_STD)
    s2_cd_d, s2_cd_t = build_interleaved_stream([C, D], 10, np.random.default_rng(seed + 202), noise_std=HIGH_NOISE_STD)

    # Stress 3 streams: cluttered world (3 brief fake flashes between every real pulse)
    cl_d: list[NDArray[np.float64]] = []
    cl_t: list[float] = []
    rng_cl = np.random.default_rng(seed + 301)
    cl_fake_idx = 0
    for phase_pats in ([A, B], [C, D]):
        for _ in range(6):
            for pat in phase_pats:
                cl_d.append(PULSE_AMP * pat + rng_cl.normal(0.0, NOISE_STD, size=N_UNITS))
                cl_t.append(PULSE_DUR)
                cl_d.append(zero)
                cl_t.append(REST_DUR)
                for _ in range(CLUTTER_FLASHES_PER_REAL):
                    fk = fakes[cl_fake_idx % N_FAKES]
                    cl_fake_idx += 1
                    cl_d.extend([FAKE_AMP * fk, zero])
                    cl_t.extend([FAKE_DUR, CLUTTER_REST])

    # Stress 4 streams: clean-world non-regression (A, B -> C, D -> E, F + Exp 2 ratio)
    c4_ab_d, c4_ab_t = build_interleaved_stream([A, B], 6, np.random.default_rng(seed + 30001), noise_std=NOISE_STD)
    c4_cd_d, c4_cd_t = build_interleaved_stream([C, D], 8, np.random.default_rng(seed + 30002), noise_std=NOISE_STD)
    c4_ef_d, c4_ef_t = build_interleaved_stream([E, F], 6, np.random.default_rng(seed + 30003), noise_std=NOISE_STD)
    noise_base = np.random.default_rng(seed + 40001).normal(0.0, NOISE_STD, size=N_UNITS)
    fam_drive = PULSE_AMP * A + noise_base
    nov_drive = PULSE_AMP * C + noise_base

    base_field, base_blank = LivingField.random(seed, size=N_UNITS, mode="living")
    arm_out: dict[str, object] = {}

    for arm in FILTER_ARMS:
        field = base_field.with_mode(arm)
        blank = _blank_for(field, base_blank, arm)

        # --- Stress 1: Brief Fake-Shock Storm ---
        st_ab = _settle(field, field.run_episode(blank, s1_ab_d, s1_ab_t, dt=dt, learn=True), dt)
        s_before = st_ab.s.copy()
        st_fk = _settle(field, field.run_episode(st_ab, s1_fk_d, s1_fk_t, dt=dt, learn=True), dt)
        fake_s_pollution = float(np.linalg.norm(st_fk.s - s_before))
        ab_after_fakes = _probe_group_cos(field, st_fk, [A, B], seed + 61000, dt)
        fake_imprint = _probe_group_cos(field, st_fk, fakes[:4], seed + 61500, dt, n_trials=1)
        eff_rank_fk, noise_sv_fk = _spectral_stats(field, st_fk, n_signal=2)

        st_post = _settle(field, field.run_episode(st_fk, s1_cd_d, s1_cd_t, dt=dt, learn=True), dt)
        post_ab = _probe_group_cos(field, st_post, [A, B], seed + 62000, dt)
        post_cd = _probe_group_cos(field, st_post, [C, D], seed + 62500, dt)

        # --- Stress 2: Extreme High Sensory Noise ---
        st_hn = field.run_episode(blank, s2_ab_d, s2_ab_t, dt=dt, learn=True)
        st_hn = _settle(field, field.run_episode(st_hn, s2_cd_d, s2_cd_t, dt=dt, learn=True), dt)
        hn_ab = _probe_group_cos(field, st_hn, [A, B], seed + 63000, dt)
        hn_cd = _probe_group_cos(field, st_hn, [C, D], seed + 63500, dt)
        hn_eff_rank, hn_noise_sv = _spectral_stats(field, st_hn, n_signal=4)

        # --- Stress 3: Cluttered World ---
        st_cl = _settle(field, field.run_episode(blank, cl_d, cl_t, dt=dt, learn=True), dt)
        clutter_ab = _probe_group_cos(field, st_cl, [A, B], seed + 64000, dt)
        clutter_cd = _probe_group_cos(field, st_cl, [C, D], seed + 64500, dt)
        clutter_fake_imprint = _probe_group_cos(field, st_cl, fakes[:4], seed + 64800, dt, n_trials=1)
        cl_eff_rank, cl_noise_sv = _spectral_stats(field, st_cl, n_signal=4)

        # --- Stress 4: Clean-World Non-Regression ---
        c_mid = field.run_episode(blank, c4_ab_d, c4_ab_t, dt=dt, learn=True)
        c_cd = field.run_episode(c_mid, c4_cd_d, c4_cd_t, dt=dt, learn=True)
        c_ef = field.run_episode(c_cd, c4_ef_d, c4_ef_t, dt=dt, learn=True)
        clean_ab_cd = _probe_group_cos(field, c_cd, [A, B], seed + 65000, dt)
        clean_cd_cd = _probe_group_cos(field, c_cd, [C, D], seed + 65500, dt)
        clean_ab_ef = _probe_group_cos(field, c_ef, [A, B], seed + 66000, dt)

        fam_p, _, fam_err = field.advance(c_mid, PULSE_DUR, dt=dt, drive=fam_drive, learn=True, record_trace=True)
        fam_end, _, _ = field.advance(fam_p, REST_DUR, dt=dt, drive=None, learn=True, record_trace=False)
        nov_p, _, nov_err = field.advance(c_mid, PULSE_DUR, dt=dt, drive=nov_drive, learn=True, record_trace=True)
        nov_end, _, _ = field.advance(nov_p, REST_DUR, dt=dt, drive=None, learn=True, record_trace=False)
        fam_ds = float(np.linalg.norm(fam_end.s - c_mid.s))
        nov_ds = float(np.linalg.norm(nov_end.s - c_mid.s))
        surprise_ratio = float(np.mean(nov_err) / max(float(np.mean(fam_err)), 1e-12))
        s_shift_ratio = float(nov_ds / max(fam_ds, 1e-12)) if fam_ds > 1e-12 else 0.0

        arm_out[arm] = {
            "stress1": {
                "fake_s_pollution": fake_s_pollution,
                "ab_after_fakes": ab_after_fakes,
                "fake_imprint": fake_imprint,
                "eff_rank_after_fakes": eff_rank_fk,
                "noise_sv_after_fakes": noise_sv_fk,
                "post_ab": post_ab,
                "post_cd": post_cd,
            },
            "stress2": {
                "hn_ab": hn_ab,
                "hn_cd": hn_cd,
                "hn_eff_rank": hn_eff_rank,
                "hn_noise_sv": hn_noise_sv,
            },
            "stress3": {
                "clutter_ab": clutter_ab,
                "clutter_cd": clutter_cd,
                "clutter_fake_imprint": clutter_fake_imprint,
                "clutter_eff_rank": cl_eff_rank,
                "clutter_noise_sv": cl_noise_sv,
            },
            "stress4": {
                "clean_ab_cd": clean_ab_cd,
                "clean_cd_cd": clean_cd_cd,
                "clean_ab_ef": clean_ab_ef,
                "surprise_ratio": surprise_ratio,
                "s_shift_ratio": s_shift_ratio,
                "fam_ds": fam_ds,
                "nov_ds": nov_ds,
            },
        }

    return {"seed": seed, "arms": arm_out}


def summarize(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for arm in FILTER_ARMS:
        arm_sum: dict[str, object] = {}
        for sec in ("stress1", "stress2", "stress3", "stress4"):
            keys = rows[0]["arms"][arm][sec].keys()
            arm_sum[sec] = {k: float(np.mean([r["arms"][arm][sec][k] for r in rows])) for k in keys}
        out[arm] = arm_sum
    return out


def print_summary(label: str, summary: dict[str, object]) -> None:
    print(f"\n=== {label} ===")
    print("Stress 1 — Brief Fake-Shock Storm (48 shocks of 0.4s between AB and CD):")
    print(
        f"{'arm':18s} | {'fk_ds':>6s} | {'AB@fk':>6s} | {'fk_imp':>6s} | {'rank':>5s} | {'ns_sv':>6s} | {'postAB':>6s} | {'postCD':>6s}"
    )
    for arm in FILTER_ARMS:
        s1 = summary[arm]["stress1"]
        print(
            f"{arm:18s} | {s1['fake_s_pollution']:6.3f} | {s1['ab_after_fakes']:6.3f} | "
            f"{s1['fake_imprint']:6.3f} | {s1['eff_rank_after_fakes']:5.2f} | "
            f"{s1['noise_sv_after_fakes']:6.4f} | {s1['post_ab']:6.3f} | {s1['post_cd']:6.3f}"
        )

    print("\nStress 2 — Extreme High Sensory Noise (std=1.0, amp=1.4):")
    print(f"{'arm':18s} | {'hn_AB':>6s} | {'hn_CD':>6s} | {'rank':>5s} | {'ns_sv':>6s}")
    for arm in FILTER_ARMS:
        s2 = summary[arm]["stress2"]
        print(
            f"{arm:18s} | {s2['hn_ab']:6.3f} | {s2['hn_cd']:6.3f} | "
            f"{s2['hn_eff_rank']:5.2f} | {s2['hn_noise_sv']:6.4f}"
        )

    print("\nStress 3 — Cluttered World (3 brief fake flashes between every real pulse):")
    print(f"{'arm':18s} | {'cl_AB':>6s} | {'cl_CD':>6s} | {'fk_imp':>6s} | {'rank':>5s} | {'ns_sv':>6s}")
    for arm in FILTER_ARMS:
        s3 = summary[arm]["stress3"]
        print(
            f"{arm:18s} | {s3['clutter_ab']:6.3f} | {s3['clutter_cd']:6.3f} | "
            f"{s3['clutter_fake_imprint']:6.3f} | {s3['clutter_eff_rank']:5.2f} | {s3['clutter_noise_sv']:6.4f}"
        )

    print("\nStress 4 — Clean-World Non-Regression:")
    print(f"{'arm':18s} | {'AB@CD':>6s} | {'CD@CD':>6s} | {'AB@EF':>6s} | {'e_rat':>6s} | {'ds_rat':>6s}")
    for arm in FILTER_ARMS:
        s4 = summary[arm]["stress4"]
        print(
            f"{arm:18s} | {s4['clean_ab_cd']:6.3f} | {s4['clean_cd_cd']:6.3f} | "
            f"{s4['clean_ab_ef']:6.3f} | {s4['surprise_ratio']:6.2f} | {s4['s_shift_ratio']:6.2f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    rows_dt01 = [run_seed(seed, dt=0.1) for seed in SEEDS]
    summary_dt01 = summarize(rows_dt01)
    print_summary("24 Networks, dt=0.1", summary_dt01)

    rows_dt005 = [run_seed(seed, dt=0.05) for seed in DT_CHECK_SEEDS]
    summary_dt005 = summarize(rows_dt005)
    print_summary("8 Networks dt-Check, dt=0.05", summary_dt005)

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": {
            "n_units": N_UNITS,
            "seeds": SEEDS,
            "dt_check_seeds": DT_CHECK_SEEDS,
            "arms": list(FILTER_ARMS),
            "n_fakes": N_FAKES,
            "fake_dur": FAKE_DUR,
            "fake_amp": FAKE_AMP,
            "fake_rest": FAKE_REST,
            "settle_dur": SETTLE_DUR,
            "high_noise_std": HIGH_NOISE_STD,
            "clutter_flashes_per_real": CLUTTER_FLASHES_PER_REAL,
            "clutter_rest": CLUTTER_REST,
            "sv_thresh": SV_THRESH,
            "elapsed_sec": round(elapsed, 3),
        },
        "summary_dt01": summary_dt01,
        "summary_dt005": summary_dt005,
        "runs_dt01": rows_dt01,
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
