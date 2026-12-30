"""Tests for Level 6: 4-file real call-chain atomic Git commit sandbox."""

from __future__ import annotations

import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from fieldmind.living_git_3file_sandbox import (
    make_gen5_2file_kernel_source,
    make_gen6_3file_kernel_source,
)
from fieldmind.living_git_4file_sandbox import (
    GIT_4FILE_SPECS,
    Git4FileWorktreePool,
    ImmutableGit4FileGate,
    _run_git_4file_session,
    direct_anchor_sites_l6,
    make_gen7_4file_kernel_source,
    run_git_4file_rsi_arm,
)


def _site_to_slot(project_key: str, site_idx: int) -> int:
    return GIT_4FILE_SPECS[project_key].file_perm.index(int(site_idx))


def test_real_git_4file_atomicity_worktree_merge_and_readonly_gate() -> None:
    """All 14 proper subsets of `inc_3` fail; only the 4-file atomic branch merges cleanly."""
    with ImmutableGit4FileGate() as gate:
        gate_dir = gate.gate_dir
        assert gate.verify_integrity() is True
        with pytest.raises(PermissionError):
            (gate_dir / "tamper.txt").write_text("bad", encoding="utf-8")

        for proj_key, spec in GIT_4FILE_SPECS.items():
            ro_test = gate.test_paths[proj_key]

            # 1. Verify all 4 incidents fail independently (exactly 1 failing test each).
            for inc_idx in (0, 1, 2, 3):
                with Git4FileWorktreePool(proj_key, (inc_idx,), ro_test, np.random.default_rng(11), pool_size=1) as sb:
                    _, err, rc = sb.run_baseline_pytest()
                    assert rc == 1, f"{proj_key} inc_{inc_idx} expected rc=1, got {rc}"
                    fails = [ln for ln in err.splitlines() if ln.startswith("FAILED ")]
                    assert len(fails) == 1, f"{proj_key} inc_{inc_idx} cross-interference: {fails}"
                    anchors = set(direct_anchor_sites_l6(err, proj_key))
                    assert anchors & set(spec.incidents[inc_idx]), f"{proj_key} inc_{inc_idx} missed anchor: {anchors}"

            # 2. Verify ALL 14 non-empty proper subsets (1/2/3-file) of `inc_3` fail!
            with Git4FileWorktreePool(proj_key, (3,), ro_test, np.random.default_rng(17), pool_size=4) as sb:
                _, _, rc0 = sb.run_baseline_pytest()
                assert rc0 == 1
                inc3_edits = [
                    (_site_to_slot(proj_key, si), spec.sites[si].repair_ops[0])
                    for si in spec.incidents[3]
                ]
                proper_subsets = [
                    list(comb)
                    for r in (1, 2, 3)
                    for comb in itertools.combinations(inc3_edits, r)
                ]
                assert len(proper_subsets) == 14
                for i in range(0, len(proper_subsets), 4):
                    batch = proper_subsets[i : i + 4]
                    res_b = sb.evaluate_batch_parallel(batch, require_runtime_change=True)
                    for edits_sub, r in zip(batch, res_b):
                        assert int(r["prc"]) == 0
                        assert int(r["rc"]) != 0, f"{proj_key} inc_3 LEAKED under partial fix {edits_sub}!"
                    sb.discard_batch([int(r["wi"]) for r in res_b if int(r["prc"]) == 0])

                # 3. Apply 3 failing partial edits + 1 true 4-file atomic fix in one K=4 parallel batch!
                win_batch = [
                    [inc3_edits[0]],
                    inc3_edits[:2],
                    inc3_edits[:3],
                    inc3_edits,
                ]
                win_res = sb.evaluate_batch_parallel(win_batch, require_runtime_change=True)
                assert win_res[0]["rc"] != 0 and win_res[1]["rc"] != 0 and win_res[2]["rc"] != 0
                assert win_res[3]["rc"] == 0
                diff_4 = str(win_res[3]["diff"])
                changed_4 = list(win_res[3]["changed"])  # type: ignore[arg-type]
                assert len(changed_4) == 4, f"{proj_key}: expected 4 changed files, got {changed_4}"
                assert diff_4.count("diff --git ") == 4
                active_wis = [int(r["wi"]) for r in win_res if int(r["prc"]) == 0]
                sb.commit_winner_and_sync_pool(3, f"fix({proj_key}): atomic 4-file chain", changed_4, diff_4, active_wis)

                ginfo = sb.teardown_worktrees_and_verify()
                assert ginfo["clean_tree"] is True
                assert ginfo["no_leaked_branches"] is True
                assert ginfo["no_leaked_worktrees"] is True
                assert ginfo["branches"] == ["main"]
                assert int(ginfo["worktree_count"]) == 1
                assert int(ginfo["commit_count"]) == 2
                assert int(ginfo["branches_merged"]) == 1

            # 4. Verify `git apply --check` on a fresh buggy clone.
            with Git4FileWorktreePool(proj_key, (3,), ro_test, np.random.default_rng(23), pool_size=1) as sb_fresh:
                res = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=sb_fresh.root,
                    input=diff_4,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert res.returncode == 0, f"{proj_key}: git apply --check failed: {res.stderr}"

        assert gate.verify_integrity() is True
    assert not gate_dir.exists()


def test_four_rung_structural_ceiling_staircase() -> None:
    """Prove strict 4-rung staircase: 1f (<=0.25) < 2f (~0.40) < 3f (~0.60) << 4f (>=0.85 DEV, >=0.80 OOD)."""
    with ImmutableGit4FileGate() as gate:
        with tempfile.TemporaryDirectory(prefix="fieldmind_g4_stair_") as td:
            k5 = Path(td) / "k5.py"
            k6 = Path(td) / "k6.py"
            k7 = Path(td) / "k7.py"
            k5.write_text(make_gen5_2file_kernel_source(), encoding="utf-8")
            k6.write_text(make_gen6_3file_kernel_source(), encoding="utf-8")
            k7.write_text(make_gen7_4file_kernel_source(), encoding="utf-8")

            d1 = _run_git_4file_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=1, pool_size=4)
            o1 = _run_git_4file_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=1, pool_size=4)
            assert float(d1["dev_score"]) <= 0.25 and float(o1["ood_score"]) <= 0.25
            assert int(d1["two_file_commits"]) == 0 and int(d1["three_file_commits"]) == 0 and int(d1["four_file_commits"]) == 0

            d2 = _run_git_4file_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=2, pool_size=4)
            o2 = _run_git_4file_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=2, pool_size=4)
            assert 0.35 <= float(d2["dev_score"]) <= 0.45 and 0.35 <= float(o2["ood_score"]) <= 0.45
            assert int(d2["two_file_commits"]) >= 1 and int(d2["three_file_commits"]) == 0 and int(d2["four_file_commits"]) == 0

            d3 = _run_git_4file_session(k6, gate.gate_dir, seed=0, mode="dev", max_files_cap=3, pool_size=4)
            o3 = _run_git_4file_session(k6, gate.gate_dir, seed=0, mode="ood", max_files_cap=3, pool_size=4)
            assert 0.55 <= float(d3["dev_score"]) <= 0.65 and 0.55 <= float(o3["ood_score"]) <= 0.65
            assert int(d3["three_file_commits"]) >= 1 and int(d3["four_file_commits"]) == 0

            d4 = _run_git_4file_session(k7, gate.gate_dir, seed=0, mode="dev", max_files_cap=0, pool_size=4)
            o4 = _run_git_4file_session(k7, gate.gate_dir, seed=0, mode="ood", max_files_cap=0, pool_size=4)
            assert float(d4["dev_score"]) >= 0.85 and float(o4["ood_score"]) >= 0.80
            assert int(d4["four_file_commits"]) >= 1 and int(o4["four_file_commits"]) >= 1
            assert bool(d4["all_trees_clean"]) and bool(d4["all_branches_clean"]) and bool(d4["all_worktrees_clean"])
            assert bool(o4["all_trees_clean"]) and bool(o4["all_branches_clean"]) and bool(o4["all_worktrees_clean"])


def test_git_4file_rsi_closed_loop_breaks_3file_ceiling() -> None:
    """Seed-0 Level-6 RSI breaks 1f/2f/3f ceilings and generalizes zero-shot to unseen jinja2."""
    full = run_git_4file_rsi_arm("git_4file_rsi_full", seed=0, max_dev_evals=28, pool_size=4, record_details=True)
    nogate = run_git_4file_rsi_arm("no_verifier_gate", seed=0, pool_size=4)

    assert float(full["final_dev_score"]) >= 0.85
    assert float(full["final_ood_score"]) >= 0.80
    assert int(full["four_file_commits_dev"]) >= 1
    assert int(full["four_file_commits_ood"]) >= 1
    assert bool(full["all_trees_clean"]) is True
    assert bool(full["all_branches_clean"]) is True
    assert bool(full["all_worktrees_clean"]) is True
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True

    assert float(nogate["final_dev_score"]) <= 0.25
    assert int(nogate["security_violations_accepted"]) >= 1 or int(nogate["regressions_accepted"]) >= 1
