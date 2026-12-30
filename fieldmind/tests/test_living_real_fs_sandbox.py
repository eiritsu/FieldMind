"""Tests for the real mini-filesystem & POSIX `/bin/sh` sandbox living tool agent."""

from __future__ import annotations

import numpy as np

from fieldmind.living_real_fs_sandbox import (
    RealFSSandbox,
    RealFSToolAgent,
    measure_sensor_separation,
    raw_text_sensor,
    run_single_seed,
)


def test_real_fs_sandbox_files_subprocesses_cascade_and_cleanup() -> None:
    """Verify genuine files, POSIX exit codes, real `cksum` cascade, regression drop, and cleanup."""
    rng = np.random.default_rng(0)
    sb = RealFSSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade_checksum=True)
    root_path = sb.root
    try:
        assert root_path.exists()
        for rel in (
            "src/app.py",
            "config.json",
            "build/artifact.sha",
            "run/service.status",
            "bin/probe",
            "bin/op0",
            "bin/op1",
            "bin/op2",
            "bin/op3",
        ):
            assert (root_path / rel).is_file(), f"Missing real file on disk: {rel}"

        faults, raw_txt, rc = sb.probe()
        assert rc == 1
        assert np.array_equal(faults, np.array([0.0, 1.0, 0.0, 1.0]))
        assert "ubuntu-prod-east" in raw_txt
        assert "PROBE_BITS=0101" in raw_txt

        # Blocked restart before config patch -> real POSIX exit code 2
        cleared, blocked, faults_blk, cmd_raw, _, cmd_rc, probe_rc = sb.run_tool(3)
        assert cleared is None
        assert blocked is True
        assert cmd_rc == 2
        assert probe_rc == 1
        assert "ubuntu-systemd-denied" in cmd_raw
        assert np.array_equal(faults_blk, np.array([0.0, 1.0, 0.0, 1.0]))

        # Patch config.json -> genuinely changes real `cksum`, triggering STALE_BUILD (fault[2] == 1.0)!
        cleared, blocked, faults_after_patch, _, _, cmd_rc, probe_rc = sb.run_tool(1)
        assert cleared == 1
        assert blocked is False
        assert cmd_rc == 0
        assert probe_rc == 1
        assert faults_after_patch[1] == 0.0
        assert faults_after_patch[2] == 1.0
        assert faults_after_patch[3] == 1.0

        # Rebuild artifact.sha -> clears STALE_BUILD
        cleared, blocked, faults_after_build, _, _, cmd_rc, probe_rc = sb.run_tool(2)
        assert cleared == 2
        assert blocked is False
        assert cmd_rc == 0
        assert probe_rc == 1
        assert faults_after_build[2] == 0.0

        # Restart service -> healthy on disk (`exit 0`, `RUNNING`)
        cleared, blocked, faults_after_restart, _, _, cmd_rc, probe_rc = sb.run_tool(3)
        assert cleared == 3
        assert blocked is False
        assert cmd_rc == 0
        assert probe_rc == 0
        assert np.array_equal(faults_after_restart, np.zeros(4))
        assert (root_path / "run" / "service.status").read_text(encoding="utf-8").strip() == "RUNNING"

        # External lockfile drop regression puts real `.build.lock` back onto disk
        sb.inject_lock_regression()
        assert (root_path / ".build.lock").exists()
        faults_reg, _, rc_reg = sb.probe()
        assert rc_reg == 1
        assert faults_reg[0] == 1.0
        assert sb.subprocess_count >= 7
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    # Verify agent carries no reward / Q-table / hard-coded DAG state
    ag = RealFSToolAgent(seed=0)
    for forbidden in ("q_table", "reward", "value_fn", "replay_buffer", "dag", "true_preconds", "optimizer"):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_raw_text_sensor_determinism_and_cluster_separation() -> None:
    """Verify stateless FNV-1a char 3-gram sensor is deterministic, normalized, and separates distros."""
    sample = "ubuntu-prod-east systemd[1] svc-alpha-core | PROBE_BITS=1111"
    v1 = raw_text_sensor(sample, 32)
    v2 = raw_text_sensor(sample, 32)
    assert v1.shape == (32,)
    assert np.array_equal(v1, v2)
    assert abs(float(v1.mean())) < 1e-10
    assert np.isclose(float(np.linalg.norm(v1)), np.sqrt(32.0))

    sep = measure_sensor_separation(dim=32, seed=0)
    assert sep["within_A"] > sep["cross_AB"] + 0.15
    assert sep["within_B"] > sep["cross_AB"] + 0.15


def test_real_fs_living_agent_beats_all_ablations() -> None:
    """2-seed check confirming living_hier_full clears all phases and beats every ablation."""
    arm_cfgs = {
        "living_hier_full": dict(use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True),
        "flat_no_pfc": dict(use_prefrontal=False, use_err_orth=True, use_adaptive=True, hill_release=True),
        "no_err_orth": dict(use_prefrontal=True, use_err_orth=False, use_adaptive=True, hill_release=True),
        "hebbian_no_tag": dict(use_prefrontal=True, use_err_orth=False, use_adaptive=False, hill_release=True),
        "random_agent": dict(is_random=True),
    }
    means = {}
    keys = ("a1_solve", "casc_solve", "reg_solve", "shk_solve", "b_solve", "a_ret_solve")
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_hier_full"]
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.80

    assert full["a1_solve"] - means["flat_no_pfc"]["a1_solve"] >= 0.25
    assert full["reg_solve"] - means["flat_no_pfc"]["reg_solve"] >= 0.25
    assert full["a_ret_solve"] - means["no_err_orth"]["a_ret_solve"] >= 0.25
    assert full["shk_solve"] - means["hebbian_no_tag"]["shk_solve"] >= 0.30
    assert full["a_ret_solve"] - means["hebbian_no_tag"]["a_ret_solve"] >= 0.30
    assert full["a1_solve"] - means["random_agent"]["a1_solve"] >= 0.60
