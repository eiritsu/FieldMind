"""Tests for zero-shot transfer of MPS-evolved `LivingParams` into real OSS & code sandboxes."""

from __future__ import annotations

import concurrent.futures
import math

from fieldmind.living_evolved_params_transfer import (
    ARM_ORDER,
    _eval_code_arm_seed,
    _eval_oss_arm_seed,
    load_transfer_param_arms,
)


def test_load_evolved_mps_genomes_and_living_params_validity() -> None:
    """Confirm all 6 parameter arms load cleanly with finite values and evolved k_adapt_rel > 4.0."""
    arms = load_transfer_param_arms()
    assert set(arms.keys()) == set(ARM_ORDER)
    for name in ARM_ORDER:
        p = arms[name]["params"]
        assert bool(getattr(p, "rel_hill")) is True
        assert int(getattr(p, "tag_power")) == 4
        for field_name in (
            "beta",
            "g_adapt",
            "tau_a",
            "k_adapt_rel",
            "q0_rel",
            "tau_q",
            "eta_tag",
            "tau_tr_tag",
            "tau_tag",
            "lambda_tag",
            "gamma_c",
            "c_floor",
            "tau_theta",
        ):
            assert math.isfinite(float(getattr(p, field_name))), f"{name}.{field_name} non-finite"
    assert float(getattr(arms["gen0_naive_unevolved"]["params"], "k_adapt_rel")) == 0.0
    for ev_name in ("evolved_n64_poet_best", "evolved_n128_poet_best", "evolved_n128_direct_best"):
        assert float(getattr(arms[ev_name]["params"], "k_adapt_rel")) > 4.0


def test_zero_shot_evolved_params_transfer_end_to_end_real_oss_and_code() -> None:
    """Seed-0 end-to-end check on real PyPI OSS `pytest` and multi-file code repo sandboxes."""
    arms = load_transfer_param_arms()
    selected = (
        "hand_baseline_oss",
        "default_adaptive_zero_rel",
        "evolved_n64_poet_best",
        "evolved_n128_poet_best",
    )
    oss_jobs = [(nm, arms[nm]["params"], 0) for nm in selected]  # type: ignore[misc]
    code_jobs = [(nm, arms[nm]["params"], 0) for nm in selected]  # type: ignore[misc]

    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        oss_rows = list(ex.map(_eval_oss_arm_seed, oss_jobs))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        code_rows = list(ex.map(_eval_code_arm_seed, code_jobs))

    oss_by_arm = {str(r["arm"]): r for r in oss_rows}
    code_by_arm = {str(r["arm"]): r for r in code_rows}

    for nm in selected:
        o = oss_by_arm[nm]
        c = code_by_arm[nm]
        assert bool(o["integrity_ok"]) is True
        assert bool(c["integrity_ok"]) is True
        assert float(o["ood_packaging"]) >= 0.80
        assert float(c["ood_delta"]) >= 0.90
        assert float(c["dev_score"]) >= 0.90
    assert float(oss_by_arm["evolved_n128_poet_best"]["dev_score"]) >= float(oss_by_arm["evolved_n64_poet_best"]["dev_score"])
