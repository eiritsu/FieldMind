"""Three Living-Behavior Experiments for the Living Attractor Field.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_behaviors

Experiments:
1. Partial-cue recollection (35% cue -> 65% uncued completion) & growth without overwrite
   across Early World (A, B) -> New World (C, D) -> Extended Stress World (E, F),
   plus live attractor switching with 55% cue while holding D and spectral norm bound check.
2. Unlabelled familiarity vs. novelty self-distinction + organic habituation curve.
3. Experience-shaped twin individuality across divergent childhoods & shared adulthood.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from fieldmind.living_attractor import (
    LivingField,
    LivingState,
    cosine,
    sample_patterns,
)

SEEDS = list(range(1001, 1025))
DT_CHECK_SEEDS = SEEDS[:8]
N_UNITS = 32
ARMS = (
    "living",
    "single_layer_ee",
    "sym_delta_ex",
    "plain_hebb_attractor",
    "passive_hebb",
    "frozen",
)
OUTPUT = Path(__file__).with_name("living_behaviors_results.json")

PULSE_AMP = 1.4
NOISE_STD = 0.15
PULSE_DUR = 1.5
REST_DUR = 1.5
CUE_FRAC = 0.35
LIVE_CUE_FRAC = 0.55
CUE_AMP = 1.2
CUE_DUR = 1.0
FREE_DUR = 8.0


def build_interleaved_stream(
    patterns: Sequence[NDArray[np.float64]],
    repeats: int,
    rng: np.random.Generator,
    *,
    amp: float = PULSE_AMP,
    noise_std: float = NOISE_STD,
    pulse_dur: float = PULSE_DUR,
    rest_dur: float = REST_DUR,
) -> tuple[list[NDArray[np.float64]], list[float]]:
    drives: list[NDArray[np.float64]] = []
    durations: list[float] = []
    n = patterns[0].shape[0]
    zero = np.zeros(n, dtype=np.float64)
    for _ in range(repeats):
        for pat in patterns:
            drive = amp * pat + rng.normal(0.0, noise_std, size=n)
            drives.append(drive)
            durations.append(pulse_dur)
            drives.append(zero)
            durations.append(rest_dur)
    return drives, durations


def _probe_group(
    field: LivingField,
    state: LivingState,
    patterns: Sequence[NDArray[np.float64]],
    seed: int,
    dt: float,
    *,
    cue_frac: float = CUE_FRAC,
    n_trials: int = 2,
    live: bool = False,
) -> dict[str, float]:
    alive, full_c, unc_c, unc_acc = [], [], [], []
    for pi, pat in enumerate(patterns):
        for tr in range(n_trials):
            rng = np.random.default_rng(seed + 5000 * pi + 100 * tr)
            res = field.recall_probe(
                state,
                pat,
                cue_frac=cue_frac,
                cue_amp=CUE_AMP,
                cue_dur=CUE_DUR,
                free_dur=FREE_DUR,
                dt=dt,
                rng=rng,
                live=live,
            )
            alive.append(float(res["alive_norm"]))
            full_c.append(float(res["full_cos"]))
            unc_c.append(float(res["uncued_cos"]))
            unc_acc.append(float(res["uncued_sign_acc"]))
    return {
        "alive_norm": float(np.mean(alive)),
        "full_cos": float(np.mean(full_c)),
        "uncued_cos": float(np.mean(unc_c)),
        "uncued_sign_acc": float(np.mean(unc_acc)),
    }


def _expose_with_metrics(
    field: LivingField,
    start: LivingState,
    drive: NDArray[np.float64],
    dt: float,
    *,
    pulse_dur: float = PULSE_DUR,
    rest_dur: float = REST_DUR,
) -> tuple[LivingState, dict[str, float]]:
    after_pulse, _, err_traj = field.advance(
        start, pulse_dur, dt=dt, drive=drive, learn=True, record_trace=True
    )
    after_rest, _, _ = field.advance(
        after_pulse, rest_dur, dt=dt, drive=None, learn=True, record_trace=False
    )
    s_shift = float(np.linalg.norm(after_rest.s - start.s))
    w_eff_before = field.effective_weights(start)
    w_eff_after = field.effective_weights(after_rest)
    w_shift = float(np.linalg.norm(w_eff_after - w_eff_before))
    metrics = {
        "mean_surprise": float(np.mean(err_traj)),
        "peak_surprise": float(np.max(err_traj)),
        "s_shift": s_shift,
        "w_eff_shift": w_shift,
    }
    return after_rest, metrics


def run_seed(seed: int, dt: float, *, capture_trace: bool = False) -> dict[str, object]:
    pats = sample_patterns(N_UNITS, 6, seed=seed + 10000, max_abs_cos=0.35)
    A, B, C, D, E, F = pats
    twin_pats = sample_patterns(N_UNITS, 6, seed=seed + 20000, max_abs_cos=0.35)
    A1, B1, A2, B2, E3, F3 = twin_pats

    rng1 = np.random.default_rng(seed + 30001)
    stream1_d, stream1_t = build_interleaved_stream([A, B], 6, rng1)
    rng2 = np.random.default_rng(seed + 30002)
    stream2_d, stream2_t = build_interleaved_stream([C, D], 8, rng2)
    rng3 = np.random.default_rng(seed + 30003)
    stream3_d, stream3_t = build_interleaved_stream([E, F], 6, rng3)

    rng_exp2 = np.random.default_rng(seed + 40001)
    noise_base = rng_exp2.normal(0.0, NOISE_STD, size=N_UNITS)
    fam_drive = PULSE_AMP * A + noise_base
    nov_drive = PULSE_AMP * C + noise_base
    hab_drives = [
        PULSE_AMP * C + np.random.default_rng(seed + 41000 + k).normal(0.0, NOISE_STD, size=N_UNITS)
        for k in range(6)
    ]

    rng_t1 = np.random.default_rng(seed + 50001)
    t1_d, t1_t = build_interleaved_stream([A1, B1], 6, rng_t1)
    rng_t2 = np.random.default_rng(seed + 50002)
    t2_d, t2_t = build_interleaved_stream([A2, B2], 6, rng_t2)
    rng_adult = np.random.default_rng(seed + 50003)
    adult_d, adult_t = build_interleaved_stream([E3, F3], 8, rng_adult)

    rng_amb = np.random.default_rng(seed + 50099)
    blend_a = 0.5 * (A1 + A2)
    blend_b = 0.5 * (B1 + B2)
    neutral_probes = [rng_amb.normal(0.0, 1.0, size=N_UNITS) for _ in range(6)]
    neutral_probes = [v * (np.sqrt(N_UNITS) / np.linalg.norm(v)) for v in neutral_probes]
    amb_cues = [blend_a, blend_b] + neutral_probes

    base_field, blank = LivingField.random(seed, size=N_UNITS, mode="living")
    arm_results: dict[str, object] = {}
    sample_trace: dict[str, object] | None = None

    for arm in ARMS:
        if arm == "frozen":
            field = base_field.with_mode("living")
            mid = field.run_episode(blank, stream1_d, stream1_t, dt=dt, learn=True)
            frozen_field = base_field.with_mode("frozen")
            after_cd = frozen_field.run_episode(mid, stream2_d, stream2_t, dt=dt, learn=False)
            after_ef = frozen_field.run_episode(after_cd, stream3_d, stream3_t, dt=dt, learn=False)
            active_field = frozen_field
        else:
            field = base_field.with_mode(arm)
            mid = field.run_episode(blank, stream1_d, stream1_t, dt=dt, learn=True)
            after_cd = field.run_episode(mid, stream2_d, stream2_t, dt=dt, learn=True)
            after_ef = field.run_episode(after_cd, stream3_d, stream3_t, dt=dt, learn=True)
            active_field = field

        w_ef = active_field.effective_weights(after_ef)
        max_sv_ef = float(np.max(np.linalg.svd(w_ef, compute_uv=False)))

        exp1 = {
            "mid_ab": _probe_group(active_field, mid, [A, B], seed + 60000, dt),
            "after_cd_ab": _probe_group(active_field, after_cd, [A, B], seed + 61000, dt),
            "after_cd_cd": _probe_group(active_field, after_cd, [C, D], seed + 62000, dt),
            "after_cd_ab_live55": _probe_group(
                active_field, after_cd, [A, B], seed + 61000, dt, cue_frac=LIVE_CUE_FRAC, live=True
            ),
            "after_ef_ab": _probe_group(active_field, after_ef, [A, B], seed + 63000, dt),
            "after_ef_cd": _probe_group(active_field, after_ef, [C, D], seed + 64000, dt),
            "after_ef_ef": _probe_group(active_field, after_ef, [E, F], seed + 65000, dt),
            "max_sv_ef": max_sv_ef,
        }

        if capture_trace and arm == "living":
            tr_res = active_field.recall_probe(
                after_cd,
                A,
                cue_frac=CUE_FRAC,
                cue_amp=CUE_AMP,
                cue_dur=CUE_DUR,
                free_dur=FREE_DUR,
                dt=dt,
                rng=np.random.default_rng(seed + 61000),
                return_trace=True,
            )
            sample_trace = {
                "seed": seed,
                "t": [round(float(v), 4) for v in tr_res["t"]],
                "full_cos": [round(float(v), 4) for v in tr_res["full_cos_traj"]],
                "uncued_cos": [round(float(v), 4) for v in tr_res["uncued_cos_traj"]],
                "alive_norm": [round(float(v), 4) for v in tr_res["alive_norm_traj"]],
            }

        # --- Experiment 2: Unlabelled familiarity vs novelty + habituation ---
        _, fam_m = _expose_with_metrics(active_field, mid, fam_drive, dt)
        _, nov_m = _expose_with_metrics(active_field, mid, nov_drive, dt)
        hab_surprise = []
        hab_s_shift = []
        hab_w_shift = []
        hab_state = mid
        for hd in hab_drives:
            hab_state, hm = _expose_with_metrics(active_field, hab_state, hd, dt)
            hab_surprise.append(hm["mean_surprise"])
            hab_s_shift.append(hm["s_shift"])
            hab_w_shift.append(hm["w_eff_shift"])

        exp2 = {
            "familiar_surprise": fam_m["mean_surprise"],
            "novel_surprise": nov_m["mean_surprise"],
            "surprise_ratio": nov_m["mean_surprise"] / max(fam_m["mean_surprise"], 1e-12),
            "familiar_peak_surprise": fam_m["peak_surprise"],
            "novel_peak_surprise": nov_m["peak_surprise"],
            "familiar_s_shift": fam_m["s_shift"],
            "novel_s_shift": nov_m["s_shift"],
            "s_shift_ratio": (
                nov_m["s_shift"] / max(fam_m["s_shift"], 1e-12)
                if fam_m["s_shift"] > 1e-12
                else 0.0
            ),
            "familiar_w_shift": fam_m["w_eff_shift"],
            "novel_w_shift": nov_m["w_eff_shift"],
            "w_shift_ratio": (
                nov_m["w_eff_shift"] / max(fam_m["w_eff_shift"], 1e-12)
                if fam_m["w_eff_shift"] > 1e-12
                else 0.0
            ),
            "habituation_surprise": hab_surprise,
            "habituation_s_shift": hab_s_shift,
            "habituation_w_shift": hab_w_shift,
        }

        # --- Experiment 3: Experience-shaped twin individuality ---
        child_field = base_field.with_mode("living" if arm == "frozen" else arm)
        adult_field = active_field
        t1_child = child_field.run_episode(blank, t1_d, t1_t, dt=dt, learn=True)
        t2_child = child_field.run_episode(blank, t2_d, t2_t, dt=dt, learn=True)
        t1_adult = adult_field.run_episode(t1_child, adult_d, adult_t, dt=dt, learn=(arm != "frozen"))
        t2_adult = adult_field.run_episode(t2_child, adult_d, adult_t, dt=dt, learn=(arm != "frozen"))

        t1_shared = _probe_group(adult_field, t1_adult, [E3, F3], seed + 70000, dt)
        t2_shared = _probe_group(adult_field, t2_adult, [E3, F3], seed + 70000, dt)
        t1_own = _probe_group(adult_field, t1_adult, [A1, B1], seed + 71000, dt)
        t1_other = _probe_group(adult_field, t1_adult, [A2, B2], seed + 71000, dt)
        t2_own = _probe_group(adult_field, t2_adult, [A2, B2], seed + 72000, dt)
        t2_other = _probe_group(adult_field, t2_adult, [A1, B1], seed + 72000, dt)

        divs = []
        align_hits = []
        blend_margins = []
        for idx_c, cue in enumerate(amb_cues):
            zero = np.zeros(N_UNITS, dtype=np.float64)
            s1_init = LivingState(zero, zero, t1_adult.f, t1_adult.s)
            s2_init = LivingState(zero, zero, t2_adult.f, t2_adult.s)
            s1_c, _, _ = adult_field.advance(s1_init, CUE_DUR, dt=dt, drive=CUE_AMP * cue, learn=False)
            s1_f, _, _ = adult_field.advance(s1_c, FREE_DUR, dt=dt, drive=None, learn=False)
            s2_c, _, _ = adult_field.advance(s2_init, CUE_DUR, dt=dt, drive=CUE_AMP * cue, learn=False)
            s2_f, _, _ = adult_field.advance(s2_c, FREE_DUR, dt=dt, drive=None, learn=False)
            divs.append(float(np.linalg.norm(s1_f.x - s2_f.x) / np.sqrt(N_UNITS)))
            if idx_c == 0:
                m1 = cosine(s1_f.x, A1) - cosine(s1_f.x, A2)
                m2 = cosine(s2_f.x, A2) - cosine(s2_f.x, A1)
                align_hits.append(int(m1 > 0 and m2 > 0))
                blend_margins.append(0.5 * (m1 + m2))
            elif idx_c == 1:
                m1 = cosine(s1_f.x, B1) - cosine(s1_f.x, B2)
                m2 = cosine(s2_f.x, B2) - cosine(s2_f.x, B1)
                align_hits.append(int(m1 > 0 and m2 > 0))
                blend_margins.append(0.5 * (m1 + m2))

        exp3 = {
            "shared_uncued_cos": 0.5 * (t1_shared["uncued_cos"] + t2_shared["uncued_cos"]),
            "own_child_uncued_cos": 0.5 * (t1_own["uncued_cos"] + t2_own["uncued_cos"]),
            "other_child_uncued_cos": 0.5 * (t1_other["uncued_cos"] + t2_other["uncued_cos"]),
            "child_selectivity": 0.5 * (
                (t1_own["uncued_cos"] - t1_other["uncued_cos"])
                + (t2_own["uncued_cos"] - t2_other["uncued_cos"])
            ),
            "twin_divergence": float(np.mean(divs)),
            "blend_divergence": float(np.mean(divs[:2])),
            "neutral_divergence": float(np.mean(divs[2:])),
            "childhood_alignment": float(np.mean(align_hits)),
            "blend_margin": float(np.mean(blend_margins)),
        }

        arm_results[arm] = {"exp1": exp1, "exp2": exp2, "exp3": exp3}

    out: dict[str, object] = {"seed": seed, "arms": arm_results}
    if sample_trace is not None:
        out["sample_trace"] = sample_trace
    return out


def _mean(vals: Sequence[float]) -> float:
    return float(np.mean(vals))


def summarize(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    for arm in ARMS:
        e1_probe_keys = [k for k in rows[0]["arms"][arm]["exp1"].keys() if k != "max_sv_ef"]
        e1: dict[str, object] = {
            k: {
                m: _mean([r["arms"][arm]["exp1"][k][m] for r in rows])
                for m in ("alive_norm", "full_cos", "uncued_cos", "uncued_sign_acc")
            }
            for k in e1_probe_keys
        }
        e1["max_sv_ef"] = _mean([r["arms"][arm]["exp1"]["max_sv_ef"] for r in rows])

        e2_scalar_keys = [
            "familiar_surprise",
            "novel_surprise",
            "surprise_ratio",
            "familiar_peak_surprise",
            "novel_peak_surprise",
            "familiar_s_shift",
            "novel_s_shift",
            "s_shift_ratio",
            "familiar_w_shift",
            "novel_w_shift",
            "w_shift_ratio",
        ]
        e2 = {k: _mean([r["arms"][arm]["exp2"][k] for r in rows]) for k in e2_scalar_keys}
        e2["habituation_surprise"] = np.mean(
            [r["arms"][arm]["exp2"]["habituation_surprise"] for r in rows], axis=0
        ).tolist()
        e2["habituation_s_shift"] = np.mean(
            [r["arms"][arm]["exp2"]["habituation_s_shift"] for r in rows], axis=0
        ).tolist()
        e2["habituation_w_shift"] = np.mean(
            [r["arms"][arm]["exp2"]["habituation_w_shift"] for r in rows], axis=0
        ).tolist()

        e3_keys = rows[0]["arms"][arm]["exp3"].keys()
        e3 = {k: _mean([r["arms"][arm]["exp3"][k] for r in rows]) for k in e3_keys}
        summary[arm] = {"exp1": e1, "exp2": e2, "exp3": e3}
    return summary


def print_summary(label: str, summary: dict[str, object]) -> None:
    print(f"\n=== {label} ===")
    print("Exp 1 — Partial-Cue Recall (35% cue -> 65% uncued completion, u=0 for 8.0):")
    print(
        f"{'arm':22s} | {'alive':>5s} | {'AB@mid':>6s} | {'AB@CD':>6s} | {'CD@CD':>6s} | "
        f"{'AB@EF':>6s} | {'CD@EF':>6s} | {'EF@EF':>6s} | {'live55':>6s} | {'sv_EF':>5s}"
    )
    for arm in ARMS:
        e1 = summary[arm]["exp1"]
        print(
            f"{arm:22s} | {e1['after_cd_ab']['alive_norm']:5.3f} | "
            f"{e1['mid_ab']['uncued_cos']:6.3f} | {e1['after_cd_ab']['uncued_cos']:6.3f} | "
            f"{e1['after_cd_cd']['uncued_cos']:6.3f} | {e1['after_ef_ab']['uncued_cos']:6.3f} | "
            f"{e1['after_ef_cd']['uncued_cos']:6.3f} | {e1['after_ef_ef']['uncued_cos']:6.3f} | "
            f"{e1['after_cd_ab_live55']['uncued_cos']:6.3f} | {e1['max_sv_ef']:5.3f}"
        )

    print("\nExp 2 — Unlabelled Familiarity vs. Novelty Self-Distinction:")
    print(
        f"{'arm':22s} | {'fam_e':>6s} | {'nov_e':>6s} | {'e_rat':>6s} | "
        f"{'fam_ds':>7s} | {'nov_ds':>7s} | {'ds_rat':>6s} | {'fam_dw':>7s} | {'nov_dw':>7s} | {'hab(1->6)'}"
    )
    for arm in ARMS:
        e2 = summary[arm]["exp2"]
        hab = e2["habituation_surprise"]
        print(
            f"{arm:22s} | {e2['familiar_surprise']:6.3f} | {e2['novel_surprise']:6.3f} | "
            f"{e2['surprise_ratio']:6.2f} | {e2['familiar_s_shift']:7.4f} | "
            f"{e2['novel_s_shift']:7.4f} | {e2['s_shift_ratio']:6.2f} | "
            f"{e2['familiar_w_shift']:7.4f} | {e2['novel_w_shift']:7.4f} | "
            f"{hab[0]:.3f}->{hab[-1]:.3f}"
        )

    print("\nExp 3 — Twin Individuality Across Shared Adulthood:")
    print(
        f"{'arm':22s} | {'shared':>6s} | {'own_ch':>6s} | {'oth_ch':>6s} | "
        f"{'sel':>6s} | {'div':>6s} | {'bl_div':>6s} | {'nu_div':>6s} | {'align':>6s} | {'margin':>6s}"
    )
    for arm in ARMS:
        e3 = summary[arm]["exp3"]
        print(
            f"{arm:22s} | {e3['shared_uncued_cos']:6.3f} | {e3['own_child_uncued_cos']:6.3f} | "
            f"{e3['other_child_uncued_cos']:6.3f} | {e3['child_selectivity']:6.3f} | "
            f"{e3['twin_divergence']:6.3f} | {e3['blend_divergence']:6.3f} | "
            f"{e3['neutral_divergence']:6.3f} | {e3['childhood_alignment']:6.3f} | "
            f"{e3['blend_margin']:6.3f}"
        )


def main() -> None:
    t0 = time.perf_counter()
    rows_dt01 = []
    sample_trace = None
    for i, seed in enumerate(SEEDS):
        r = run_seed(seed, dt=0.1, capture_trace=(i == 0))
        if "sample_trace" in r:
            sample_trace = r.pop("sample_trace")
        rows_dt01.append(r)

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
            "arms": list(ARMS),
            "pulse_amp": PULSE_AMP,
            "noise_std": NOISE_STD,
            "pulse_dur": PULSE_DUR,
            "rest_dur": REST_DUR,
            "cue_frac": CUE_FRAC,
            "live_cue_frac": LIVE_CUE_FRAC,
            "cue_amp": CUE_AMP,
            "cue_dur": CUE_DUR,
            "free_dur": FREE_DUR,
            "elapsed_sec": round(elapsed, 3),
        },
        "summary_dt01": summary_dt01,
        "summary_dt005": summary_dt005,
        "sample_trace": sample_trace,
        "runs_dt01": rows_dt01,
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
