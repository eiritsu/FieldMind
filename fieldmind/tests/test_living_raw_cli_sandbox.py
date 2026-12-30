"""Tests for pure raw-CLI sandbox (ZERO PROBE_BITS) and unsupervised symptom-cortex agent."""

from __future__ import annotations

import numpy as np

from fieldmind.living_raw_cli_sandbox import (
    RawCLIFSSandbox,
    RawCLILivingAgent,
    measure_jittered_stderr_separation,
    run_single_seed,
)


def test_raw_cli_sandbox_has_zero_probe_bits_real_cascade_and_cleanup() -> None:
    """Confirm ZERO PROBE_BITS, rotating jitter, real `cksum` cascade, exit codes, and cleanup."""
    rng = np.random.default_rng(0)
    sb = RawCLIFSSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade_checksum=True)
    root_path = sb.root
    try:
        probe_script = (root_path / "bin" / "probe").read_text(encoding="utf-8")
        assert "PROBE_BITS" not in probe_script

        out1, err1, rc1 = sb.probe()
        out2, err2, rc2 = sb.probe()
        assert rc1 == 1 and rc2 == 1
        assert "PROBE_BITS" not in out1 and "PROBE_BITS" not in err1
        assert "PROBE_BITS" not in out2 and "PROBE_BITS" not in err2
        # Rotating `[pid=... ts=...ms]` jitter breaks exact string equality across probes
        assert err1 != err2
        assert len([ln for ln in err1.splitlines() if ln.strip()]) == 2

        # Blocked restart -> real POSIX exit code 2
        _, cmd_err_blk, cmd_rc_blk = sb.run_tool(3)
        assert cmd_rc_blk == 2
        assert "ubuntu-systemd-denied" in cmd_err_blk
        _, err_still, rc_still = sb.probe()
        assert rc_still == 1
        assert len([ln for ln in err_still.splitlines() if ln.strip()]) == 2

        # Patch config.json -> real `cksum` mismatch triggers STALE_BUILD dynamically!
        _, _, cmd_rc_patch = sb.run_tool(1)
        assert cmd_rc_patch == 0
        _, err_after_patch, rc_after_patch = sb.probe()
        assert rc_after_patch == 1
        assert len([ln for ln in err_after_patch.splitlines() if ln.strip()]) == 2
        assert "artifact digest stale" in err_after_patch
        assert "malformed json" not in err_after_patch

        # Rebuild artifact.sha -> drops to 1 stderr line
        _, _, cmd_rc_bld = sb.run_tool(2)
        assert cmd_rc_bld == 0
        _, err_after_bld, rc_after_bld = sb.probe()
        assert rc_after_bld == 1
        assert len([ln for ln in err_after_bld.splitlines() if ln.strip()]) == 1

        # Restart service -> healthy (`exit 0`, empty stderr)
        _, _, cmd_rc_rst = sb.run_tool(3)
        assert cmd_rc_rst == 0
        _, err_ok, rc_ok = sb.probe()
        assert rc_ok == 0
        assert err_ok == ""

        # External `.build.lock` regression -> unhealthy again with 1 stderr line
        sb.inject_lock_regression()
        _, err_reg, rc_reg = sb.probe()
        assert rc_reg == 1
        assert len([ln for ln in err_reg.splitlines() if ln.strip()]) == 1
        assert sb.subprocess_count >= 8
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    ag = RawCLILivingAgent(seed=0)
    for forbidden in ("q_table", "reward", "value_fn", "replay_buffer", "dag", "true_preconds", "optimizer", "sb"):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_unsupervised_symptom_cortex_discovers_exact_slots_under_jitter() -> None:
    """Verify cosine separation under jitter and exact 8 emergent slots (4 Ubuntu + 4 Alpine)."""
    sep = measure_jittered_stderr_separation(dim=32, seed=0)
    assert sep["same_fault_min"] > sep["diff_fault_max"] + 0.15

    rng = np.random.default_rng(7)
    ag = RawCLILivingAgent(seed=0)
    for cl in ("A", "B"):
        with RawCLIFSSandbox(cl, np.array([1, 1, 1, 1], dtype=np.float64), rng) as sb:
            for _ in range(6):
                _, err_txt, _ = sb.probe()
                active = ag.perceive_stderr(err_txt, learn=True)
                assert int(np.sum(active > 0.5)) == 4

    assert ag.n_slots == 8


def test_raw_cli_living_agent_beats_all_ablations() -> None:
    """2-seed check confirming living_raw_full clears all phases without PROBE_BITS."""
    arm_cfgs = {
        "living_raw_full": dict(use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True),
        "flat_no_pfc": dict(use_prefrontal=False, use_err_orth=True, use_adaptive=True, hill_release=True),
        "no_err_orth": dict(use_prefrontal=True, use_err_orth=False, use_adaptive=True, hill_release=True),
        "hebbian_no_tag": dict(use_prefrontal=True, use_err_orth=False, use_adaptive=False, hill_release=True),
        "random_agent": dict(is_random=True),
    }
    keys = ("n_slots", "a1_solve", "casc_solve", "reg_solve", "shk_solve", "b_solve", "a_ret_solve")
    means = {}
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_raw_full"]
    assert full["n_slots"] == 8.0
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.85

    assert full["a1_solve"] - means["flat_no_pfc"]["a1_solve"] >= 0.30
    assert full["reg_solve"] - means["flat_no_pfc"]["reg_solve"] >= 0.25
    assert full["a_ret_solve"] - means["no_err_orth"]["a_ret_solve"] >= 0.30
    assert full["shk_solve"] - means["hebbian_no_tag"]["shk_solve"] >= 0.30
    assert full["a_ret_solve"] - means["hebbian_no_tag"]["a_ret_solve"] >= 0.40
    assert full["a1_solve"] - means["random_agent"]["a1_solve"] >= 0.60
