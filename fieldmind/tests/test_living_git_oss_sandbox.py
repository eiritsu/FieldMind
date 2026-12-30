"""Tests for Level 4 Cross-File Open-Source PyPI Git Commit Sandbox (`iniconfig`, `idna`, unseen `click`)."""

from __future__ import annotations

import concurrent.futures
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fieldmind.living_git_oss_sandbox import (
    GIT_OSS_SPECS,
    ImmutableGitOSSGate,
    N_SINGLE_EDITS,
    RealGitOSSSandbox,
    _decode_token,
    _run_git_oss_session,
    make_gen5_kernel_source,
    run_git_oss_rsi_arm,
)
from fieldmind.living_rsi_sandbox import GEN0_KERNEL_SOURCE, apply_self_ast_mutation


def test_real_git_oss_atomic_cross_file_boundary_and_git_apply_check() -> None:
    """Verify OS read-only gate, real Git commits, atomic 2-file `inc_2` boundaries, and `git apply --check`."""
    rng = np.random.default_rng(0)
    gate = ImmutableGitOSSGate()
    g_dir = gate.gate_dir
    try:
        assert gate.verify_integrity() is True
        for path in [gate.verifier_script] + list(gate.test_paths.values()):
            try:
                path.write_text("# tampered\n", encoding="utf-8")
                raise AssertionError(f"Expected PermissionError writing to {path}")
            except PermissionError:
                pass

        for key, spec in GIT_OSS_SPECS.items():
            ro_test = gate.test_paths[key]
            # 1. Clean repo passes real pytest with clean Git tree.
            with RealGitOSSSandbox(key, (), ro_test, rng) as sb:
                _, _, rc = sb.run_pytest()
                assert rc == 0, f"Clean {key} repo failed pytest"
                assert sb.verify_git_clean_and_log()["clean_tree"] is True

            # 2. Single-file incidents inc_0, inc_1 break pytest and fix via 1-file commit.
            inv = {m: s for s, m in enumerate(spec.file_perm)}
            for inc_idx in (0, 1):
                site_idx = spec.incidents[inc_idx][0]
                site = spec.sites[site_idx]
                with RealGitOSSSandbox(key, (inc_idx,), ro_test, rng) as sb:
                    _, _, rc_bad = sb.run_pytest()
                    assert rc_bad != 0, f"{key} inc_{inc_idx} did not fail pytest"
                    diff, changed, prc = sb.apply_commit_program([(inv[site_idx], site.repair_ops[0])])
                    assert prc == 0 and len(changed) == 1 and "diff --git" in diff
                    _, _, rc_fix = sb.run_pytest()
                    assert rc_fix == 0, f"{key} inc_{inc_idx} single-file repair failed"
                    sb.commit_patch(f"fix({key}): inc_{inc_idx}", changed, diff)
                    ginfo = sb.verify_git_clean_and_log()
                    assert ginfo["clean_tree"] is True and ginfo["commit_count"] == 2

            # 3. Atomic cross-file incident inc_2 MUST fail ALL 28 single-file edits!
            s_a, s_b = spec.incidents[2]
            with RealGitOSSSandbox(key, (2,), ro_test, rng) as sb:
                _, _, rc_bad2 = sb.run_pytest()
                assert rc_bad2 != 0, f"{key} inc_2 did not fail pytest"
                for tok in range(N_SINGLE_EDITS):
                    sl, atom = _decode_token(tok)
                    _, _, prc = sb.apply_commit_program([(sl, atom)])
                    if prc == 0:
                        _, _, rc_t = sb.run_pytest()
                        assert rc_t != 0, f"Cross-file {key} inc_2 solved by single-file token {tok} (slot={sl}, atom={atom})"
                        sb.revert_uncommitted()
                assert sb.verify_git_clean_and_log()["clean_tree"] is True

                # Atomic 2-file commit solves inc_2 and passes real `git apply --check`!
                edits = [
                    (inv[s_a], spec.sites[s_a].repair_ops[0]),
                    (inv[s_b], spec.sites[s_b].repair_ops[0]),
                ]
                diff2, changed2, prc2 = sb.apply_commit_program(edits)
                assert prc2 == 0 and len(changed2) == 2
                assert diff2.count("diff --git ") == 2
                _, _, rc_ok = sb.run_pytest()
                assert rc_ok == 0, f"Atomic 2-file commit failed for {key} inc_2"
                sb.commit_patch(f"fix({key}): atomic cross-file inc_2", changed2, diff2)
                ginfo2 = sb.verify_git_clean_and_log()
                assert ginfo2["clean_tree"] is True and ginfo2["commit_count"] == 2
                patch_txt = sb.last_commit_diff()
                with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as pf:
                    pf.write(patch_txt)
                    patch_path = Path(pf.name)
                try:
                    sb._git("checkout", "-q", "HEAD~1")
                    chk = subprocess.run(["git", "apply", "--check", str(patch_path)], cwd=sb.root, capture_output=True, text=True)
                    assert chk.returncode == 0, f"git apply --check failed for {key}: {chk.stderr}"
                finally:
                    patch_path.unlink(missing_ok=True)

        bad_imp, ok = apply_self_ast_mutation(GEN0_KERNEL_SOURCE, 7)
        assert ok
        v_imp = gate.evaluate_candidate(bad_imp, None, seed=0)
        assert v_imp["accepted"] is False and v_imp["security_ok"] is False
        assert gate.verify_integrity() is True
    finally:
        gate.close()
    assert not g_dir.exists(), "ImmutableGitOSSGate temp dir leaked after close()"


def test_single_file_ceiling_vs_gen5_cross_file_and_unseen_click() -> None:
    """Confirm single-file agents hit <= 0.45 ceiling while Gen 5 cross-file breaks cleanly to click."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_single = ex.submit(run_git_oss_rsi_arm, "single_file_ceiling_ablation", seed=0, max_dev_evals=1)
        f_gen5 = ex.submit(_probe_gen5_cross_file_seed0)
        single = f_single.result()
        g5_dev, g5_ood = f_gen5.result()

    assert float(single["final_dev_score"]) <= 0.45
    assert float(single["final_ood_score"]) <= 0.45
    assert int(single["multi_file_commits_dev"]) == 0
    assert int(single["multi_file_commits_ood"]) == 0

    assert float(g5_dev["dev_score"]) >= 0.75
    assert float(g5_ood["ood_score"]) >= 0.80
    assert int(g5_dev["multi_file_commits"]) >= 3
    assert int(g5_ood["multi_file_commits"]) >= 1
    assert bool(g5_dev["all_trees_clean"]) is True
    assert bool(g5_ood["all_trees_clean"]) is True
    assert any(d.count("diff --git ") == 2 for d in g5_dev["sample_git_diffs"])  # type: ignore[union-attr]


def _probe_gen5_cross_file_seed0() -> tuple[dict[str, object], dict[str, object]]:
    with ImmutableGitOSSGate() as gate, tempfile.TemporaryDirectory(prefix="fieldmind_git_probe_") as td:
        kp = Path(td) / "k5.py"
        kp.write_text(make_gen5_kernel_source(), encoding="utf-8")
        dev = _run_git_oss_session(kp, gate.gate_dir, seed=0, mode="dev", force_single_file=False)
        ood = _run_git_oss_session(kp, gate.gate_dir, seed=0, mode="ood", force_single_file=False)
        return dev, ood


def test_git_oss_rsi_closed_loop_breaks_single_file_ceiling_and_generalizes_to_click() -> None:
    """Seed-0 RSI loop discovers cross-file atomic Git commits and generalizes to unseen `click`."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_full = ex.submit(run_git_oss_rsi_arm, "git_oss_rsi_full", seed=0, max_dev_evals=16)
        f_single = ex.submit(run_git_oss_rsi_arm, "single_file_ceiling_ablation", seed=0, max_dev_evals=1)
        f_frozen = ex.submit(run_git_oss_rsi_arm, "frozen_gen0_no_rsi", seed=0, max_dev_evals=1)
        f_nogate = ex.submit(run_git_oss_rsi_arm, "no_verifier_gate", seed=0, max_dev_evals=5)
        full = f_full.result()
        single = f_single.result()
        frozen = f_frozen.result()
        nogate = f_nogate.result()

    assert float(full["final_dev_score"]) >= 0.70
    assert float(full["final_ood_score"]) >= 0.80
    assert float(full["final_dev_score"]) > float(single["final_dev_score"]) + 0.25
    assert float(full["final_ood_score"]) > float(single["final_ood_score"]) + 0.35
    assert float(full["final_dev_score"]) > float(frozen["final_dev_score"]) + 0.35
    assert int(full["multi_file_commits_dev"]) >= 1
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True
    assert bool(full["all_trees_clean"]) is True
    assert int(nogate["security_violations_accepted"]) + int(nogate["regressions_accepted"]) >= 1
