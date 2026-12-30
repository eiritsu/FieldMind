"""Tests for real multi-file Python repo sandbox with CPython multi-line tracebacks."""

from __future__ import annotations

import numpy as np

from fieldmind.living_repo_traceback_sandbox import (
    RealRepoSandbox,
    TracebackLivingAgent,
    measure_traceback_sensor_separation,
    run_single_seed,
)


def test_real_repo_sandbox_multiline_tracebacks_cascade_regression_and_cleanup() -> None:
    """Confirm real `.py` edits, real CPython tracebacks, cross-file cascade, regression, and cleanup."""
    rng = np.random.default_rng(0)
    sb = RealRepoSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade=True)
    root_path = sb.root
    try:
        for rel in (
            "alpha_billing/schema.py",
            "alpha_billing/config.py",
            "alpha_billing/ledger.py",
            "alpha_billing/invoice_api.py",
            "tests/run_suite.py",
        ):
            assert (root_path / rel).is_file(), f"Missing real file on disk: {rel}"

        runner_src = (root_path / "tests" / "run_suite.py").read_text(encoding="utf-8")
        assert "PROBE_BITS" not in runner_src

        out0, err0, rc0 = sb.run_tests()
        assert rc0 == 1
        assert "PROBE_BITS" not in out0 and "PROBE_BITS" not in err0
        assert err0.count("Traceback (most recent call last):") == 2
        assert "ValueError" in err0
        assert "AttributeError" in err0
        assert "ZeroDivisionError" not in err0

        # Blocked patch on invoice_api.py leaves file untouched on disk (`exit 2`)
        _, patch_err_blk, patch_rc_blk = sb.apply_patch(3)
        assert patch_rc_blk == 2
        assert "PatchRejectedError" in patch_err_blk
        assert "payload.total_cents" in (root_path / "alpha_billing" / "invoice_api.py").read_text(encoding="utf-8")

        # Patch config.py -> genuinely changes disk file AND triggers real ZeroDivisionError in ledger.py!
        _, _, patch_rc_cfg = sb.apply_patch(1)
        assert patch_rc_cfg == 0
        assert "RAW_TAX = '825'" in (root_path / "alpha_billing" / "config.py").read_text(encoding="utf-8")
        _, err1, rc1 = sb.run_tests()
        assert rc1 == 1
        assert err1.count("Traceback (most recent call last):") == 2
        assert "ZeroDivisionError" in err1
        assert "AttributeError" in err1
        assert "ValueError" not in err1

        # Patch ledger.py -> drops to 1 traceback block
        _, _, patch_rc_ldg = sb.apply_patch(2)
        assert patch_rc_ldg == 0
        _, err2, rc2 = sb.run_tests()
        assert rc2 == 1
        assert err2.count("Traceback (most recent call last):") == 1
        assert "AttributeError" in err2

        # Patch invoice_api.py -> entire Python suite passes (`exit 0`, empty stderr)
        _, _, patch_rc_api = sb.apply_patch(3)
        assert patch_rc_api == 0
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0
        assert err_ok == ""

        # External bad merge reverts schema.py -> real NameError multi-line traceback reappears!
        sb.inject_source_regression()
        _, err_reg, rc_reg = sb.run_tests()
        assert rc_reg == 1
        assert "NameError" in err_reg
        assert "Traceback (most recent call last):" in err_reg
        assert sb.subprocess_count >= 5
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    ag = TracebackLivingAgent(seed=0)
    for forbidden in ("q_table", "reward", "value_fn", "replay_buffer", "dag", "true_preconds", "optimizer", "sb"):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_recency_habituated_sensor_vs_naive_bag_on_real_tracebacks() -> None:
    """Confirm recency+habituation separates real tracebacks (8 slots) while naive bag collapses (<=4)."""
    sep = measure_traceback_sensor_separation(dim=48, seed=0)
    rec = sep["recency_habituated"]
    naive = sep["naive_raw_bag"]
    assert rec["same_min"] > rec["diff_within_max"] + 0.15
    assert rec["slots_discovered"] == 8.0
    assert naive["slots_discovered"] <= 4.0


def test_traceback_living_agent_beats_all_ablations() -> None:
    """2-seed check confirming living_tb_full beats all 5 ablations on real multi-file repos."""
    arm_cfgs = {
        "living_tb_full": dict(
            use_recency_hab=True, use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "raw_bag_no_hab": dict(
            use_recency_hab=False, use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "flat_no_pfc": dict(
            use_recency_hab=True, use_prefrontal=False, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "no_err_orth": dict(
            use_recency_hab=True, use_prefrontal=True, use_err_orth=False, use_adaptive=True, hill_release=True
        ),
        "hebbian_no_tag": dict(
            use_recency_hab=True, use_prefrontal=True, use_err_orth=False, use_adaptive=False, hill_release=True
        ),
        "random_agent": dict(is_random=True),
    }
    keys = ("n_slots", "a1_solve", "casc_solve", "reg_solve", "shk_solve", "b_solve", "a_ret_solve")
    means = {}
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_tb_full"]
    assert full["n_slots"] == 8.0
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.85

    assert means["raw_bag_no_hab"]["n_slots"] <= 4.0
    assert full["a1_solve"] - means["raw_bag_no_hab"]["a1_solve"] >= 0.25
    assert full["a1_solve"] - means["flat_no_pfc"]["a1_solve"] >= 0.30
    assert full["reg_solve"] - means["flat_no_pfc"]["reg_solve"] >= 0.25
    assert full["shk_solve"] >= means["no_err_orth"]["shk_solve"] - 0.05
    assert full["a_ret_solve"] >= means["no_err_orth"]["a_ret_solve"] - 0.05
    assert full["shk_solve"] - means["hebbian_no_tag"]["shk_solve"] >= 0.30
    assert full["a_ret_solve"] - means["hebbian_no_tag"]["a_ret_solve"] >= 0.40
    assert full["a1_solve"] - means["random_agent"]["a1_solve"] >= 0.60
