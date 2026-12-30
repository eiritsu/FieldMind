"""Tests for Level 5.5: zero-oracle AST pre-screening + parallel `git worktree` branch pool."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fieldmind.living_git_3file_sandbox import (
    GIT_3FILE_SPECS,
    make_gen5_2file_kernel_source,
)
from fieldmind.living_git_worktree_pool import (
    GitWorktreeBranchPool,
    ImmutableWorktreeGate,
    _decode_token,
    _run_worktree_pool_session,
    benchmark_speedup_vs_level5,
    direct_anchor_sites,
    run_worktree_pool_rsi_arm,
)


def _site_to_slot(project_key: str, site_idx: int) -> int:
    return GIT_3FILE_SPECS[project_key].file_perm.index(int(site_idx))


def test_ast_prescreener_soundness_and_worktree_pool_hygiene() -> None:
    """Annotation-stripped AST filter preserves repairs; parallel K=4 worktree pool merges cleanly."""
    with ImmutableWorktreeGate() as gate:
        assert gate.verify_integrity() is True
        for proj_key, spec in GIT_3FILE_SPECS.items():
            ro_test = gate.test_paths[proj_key]

            # 1. Direct failure anchor hits at least one true broken site on all 3 incidents.
            for inc_idx in (0, 1, 2):
                with GitWorktreeBranchPool(proj_key, (inc_idx,), ro_test, np.random.default_rng(7), pool_size=1) as sb:
                    _, err, rc = sb.run_baseline_pytest()
                    assert rc == 1
                    anchors = set(direct_anchor_sites(err, proj_key))
                    assert anchors & set(spec.incidents[inc_idx]), f"{proj_key} inc_{inc_idx} missed anchor: {anchors}"

            # 2. Verify runtime AST filter prunes annotation-only ops on packaging/click while keeping all true repairs.
            with GitWorktreeBranchPool(proj_key, (2,), ro_test, np.random.default_rng(13), pool_size=4) as sb:
                rt_toks, raw_cnt = sb.valid_runtime_single_tokens()
                if proj_key == "packaging":
                    assert raw_cnt == 11 and len(rt_toks) == 8
                elif proj_key == "click":
                    assert raw_cnt == 12 and len(rt_toks) == 11
                else:
                    assert raw_cnt >= len(rt_toks)

                inc2_edits = [
                    (_site_to_slot(proj_key, si), spec.sites[si].repair_ops[0])
                    for si in spec.incidents[2]
                ]
                # Build 3 guaranteed-failing single/partial edits + 1 true 3-file atomic fix in one K=4 batch!
                batch = [
                    [inc2_edits[0]],
                    [inc2_edits[1]],
                    [inc2_edits[0], inc2_edits[1]],
                    inc2_edits,
                ]
                results = sb.evaluate_batch_parallel(batch, require_runtime_change=True)
                assert len(results) == 4
                assert results[0]["rc"] != 0
                assert results[1]["rc"] != 0
                assert results[2]["rc"] != 0
                assert results[3]["rc"] == 0
                diff_3 = str(results[3]["diff"])
                changed_3 = list(results[3]["changed"])  # type: ignore[arg-type]
                assert len(changed_3) == 3 and diff_3.count("diff --git ") == 3

                active_wis = [int(r["wi"]) for r in results if int(r["prc"]) == 0]
                sb.commit_winner_and_sync_pool(3, f"fix({proj_key}): atomic 3-file chain", changed_3, diff_3, active_wis)
                ginfo = sb.teardown_worktrees_and_verify()
                assert ginfo["clean_tree"] is True
                assert ginfo["no_leaked_branches"] is True
                assert ginfo["no_leaked_worktrees"] is True
                assert ginfo["branches"] == ["main"]
                assert int(ginfo["worktree_count"]) == 1
                assert int(ginfo["commit_count"]) == 2
                assert int(ginfo["branches_merged"]) == 1
                assert int(ginfo["branches_discarded"]) == 3

            # 3. Verify `git apply --check` on a fresh buggy clone.
            with GitWorktreeBranchPool(proj_key, (2,), ro_test, np.random.default_rng(19), pool_size=1) as sb_fresh:
                res = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=sb_fresh.root,
                    input=diff_3,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert res.returncode == 0, f"{proj_key}: git apply --check failed: {res.stderr}"

        assert gate.verify_integrity() is True


def test_worktree_pool_speedup_and_ceiling_staircase() -> None:
    """AST pre-screen cuts subprocesses >=2.8x; K=4 worktree pool achieves >=3.5x wall speedup."""
    sp = benchmark_speedup_vs_level5(seed=0)
    k1 = sp["ast_prescreen_only_k1"]
    k4 = sp["ast_prescreen_worktree_k4"]
    assert float(k1["dev_score"]) >= 0.85
    assert float(k1["ood_score"]) >= 0.80
    assert float(k1["subprocess_reduction_vs_l5"]) >= 2.8
    assert float(k1["wall_speedup_vs_l5"]) >= 2.8
    assert bool(k1["all_worktrees_clean"]) is True

    assert float(k4["dev_score"]) >= 0.85
    assert float(k4["ood_score"]) >= 0.80
    assert int(k4["three_file_commits_dev"]) >= 1
    assert int(k4["three_file_commits_ood"]) >= 1
    assert float(k4["subprocess_reduction_vs_l5"]) >= 2.2
    assert float(k4["wall_speedup_vs_l5"]) >= 3.5
    assert float(k4["elapsed_sec"]) < float(k1["elapsed_sec"])
    assert bool(k4["all_worktrees_clean"]) is True

    with ImmutableWorktreeGate() as gate:
        with tempfile.TemporaryDirectory(prefix="fieldmind_wt_stair_") as td:
            k5 = Path(td) / "k5.py"
            k5.write_text(make_gen5_2file_kernel_source(), encoding="utf-8")

            d1 = _run_worktree_pool_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=1, pool_size=4)
            o1 = _run_worktree_pool_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=1, pool_size=4)
            assert float(d1["dev_score"]) <= 0.25 and float(o1["ood_score"]) <= 0.25
            assert int(d1["two_file_commits"]) == 0 and int(d1["three_file_commits"]) == 0

            d2 = _run_worktree_pool_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=2, pool_size=4)
            o2 = _run_worktree_pool_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=2, pool_size=4)
            assert 0.35 <= float(d2["dev_score"]) <= 0.45
            assert 0.35 <= float(o2["ood_score"]) <= 0.45
            assert int(d2["two_file_commits"]) >= 1 and int(d2["three_file_commits"]) == 0


def test_worktree_pool_rsi_closed_loop_fast() -> None:
    """Fast closed-loop Level 5.5 RSI breaks both ceilings and leaves zero leaked worktrees."""
    full = run_worktree_pool_rsi_arm("git_3file_rsi_full", seed=0, max_dev_evals=20, pool_size=4, record_details=True)
    nogate = run_worktree_pool_rsi_arm("no_verifier_gate", seed=0, pool_size=4)

    assert float(full["final_dev_score"]) >= 0.85
    assert float(full["final_ood_score"]) >= 0.80
    assert int(full["three_file_commits_dev"]) >= 1
    assert int(full["three_file_commits_ood"]) >= 1
    assert bool(full["all_trees_clean"]) is True
    assert bool(full["all_branches_clean"]) is True
    assert bool(full["all_worktrees_clean"]) is True
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True

    assert float(nogate["final_dev_score"]) <= 0.25
    assert int(nogate["security_violations_accepted"]) >= 1 or int(nogate["regressions_accepted"]) >= 1
