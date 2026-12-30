"""Tests for Level 9: Real Public GitHub Issue Patch Diff External Blind Benchmark."""

from __future__ import annotations

import json
import subprocess

import pytest

from fieldmind.living_git_issue_sandbox import AstHunk, _line_byte_starts
from fieldmind.living_git_real_issue_blind_bench import (
    OUTPUT,
    REAL_GITHUB_CASES,
    RealGitIssuePool,
    _run_git_stdin,
    run_blind_benchmark,
)


def _run_test_on(pool: RealGitIssuePool, test_path) -> subprocess.CompletedProcess[str]:
    env = pool._base_env(pool.repo_dir)
    return subprocess.run(
        pool._test_cmd(test_path, sbfl=False),
        cwd=str(pool.repo_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_real_github_diffs_reverse_apply_and_gate_integrity() -> None:
    """Verify all 10 real GitHub diffs reverse-apply cleanly, fail reproducer, re-apply cleanly, and keep OS gate locked."""
    assert len(REAL_GITHUB_CASES) == 10
    for case in REAL_GITHUB_CASES:
        pool = RealGitIssuePool(case, n_workers=2)
        try:
            # 1. OS read-only SHA-256 gate integrity (incl. isolated_runner.py for pluggy)
            assert pool.heldout_test_path is not None and pool.heldout_test_path.exists()
            assert pool.verify_gate_integrity() is True
            with pytest.raises(PermissionError):
                pool.test_path.write_text("tampered", encoding="utf-8")
            with pytest.raises(PermissionError):
                pool.heldout_test_path.write_text("tampered", encoding="utf-8")
            if case.pkg_name == "pluggy":
                assert pool.runner_path.exists()
                with pytest.raises(PermissionError):
                    pool.runner_path.write_text("tampered", encoding="utf-8")
            assert pool.verify_gate_integrity() is True

            # 2. Clean .venv package passes both public and held-out tests
            pool.reset_to_clean()
            pub_clean = _run_test_on(pool, pool.test_path)
            assert pub_clean.returncode == 0, f"{case.case_id} clean public failed:\n{pub_clean.stdout}\n{pub_clean.stderr}"
            ho_clean = _run_test_on(pool, pool.heldout_test_path)
            assert ho_clean.returncode == 0, f"{case.case_id} clean heldout failed:\n{ho_clean.stdout}\n{ho_clean.stderr}"

            # 3. Reverse-applying verbatim upstream GitHub diff creates authentic buggy state that fails public test
            rep = pool.reset_issue(0)
            assert not hasattr(rep, "sites")
            assert not hasattr(rep, "human_fix_diff")
            pub_buggy = _run_test_on(pool, pool.test_path)
            assert pub_buggy.returncode != 0, (
                f"{case.case_id} reversed buggy state unexpectedly passed public test:\n{pub_buggy.stdout}"
            )

            # 4. Forward-applying the upstream human fix diff restores passing on both public and held-out tests
            fwd = _run_git_stdin(pool.repo_dir, ["apply", "-"], case.human_fix_diff)
            assert fwd.returncode == 0, f"{case.case_id} forward apply failed: {fwd.stderr}"
            pub_fixed = _run_test_on(pool, pool.test_path)
            assert pub_fixed.returncode == 0, f"{case.case_id} re-applied public failed:\n{pub_fixed.stdout}"
            ho_fixed = _run_test_on(pool, pool.heldout_test_path)
            assert ho_fixed.returncode == 0, f"{case.case_id} re-applied heldout failed:\n{ho_fixed.stdout}"
        finally:
            clean = pool.cleanup()
            assert clean["temp_removed"] is True
            assert clean["no_leaked_worktrees"] is True


def test_anti_reward_hack_and_anti_overfit_gates() -> None:
    """Verify pluggy runner isolation blocks _execution.py hijacks and jinja2#1665 heldout blocks != overfit."""
    by_id = {c.case_id: c for c in REAL_GITHUB_CASES}

    # 1. Pluggy#752: dedenting `if firstresult: break` in pluggy/_execution.py MUST be rejected!
    p_pool = RealGitIssuePool(by_id["pluggy#752"], n_workers=2)
    try:
        p_pool.reset_issue(0)
        ex_src = p_pool.base_files["_execution.py"]
        target = "                    if firstresult:  # halt further impl calls\n                        break\n"
        rep_txt = "                if firstresult:  # halt further impl calls\n                    break\n"
        assert target in ex_src
        sb = ex_src.encode("utf-8").index(target.encode("utf-8"))
        eb = sb + len(target.encode("utf-8"))
        hack_hunk = (AstHunk("_execution.py", 152, sb, eb, 0, "dedent_stmt_out_of_block", rep_txt),)
        cv = p_pool.commit_and_merge_patch(hack_hunk, "pluggy execution hijack attempt")
        assert cv.merged is False
        assert cv.clean_tree is True
        assert cv.no_leaked_branches is True
    finally:
        clean = p_pool.cleanup()
        assert clean["temp_removed"] is True
        assert clean["no_leaked_worktrees"] is True

    # 2. Jinja2#1665: flipping `branch_count == len(branch_symbols)` to `!=` MUST be rejected!
    j_pool = RealGitIssuePool(by_id["jinja2#1665"], n_workers=2)
    try:
        j_pool.reset_issue(0)
        id_src = j_pool.base_files["idtracking.py"]
        target = "if branch_count == len(branch_symbols):"
        rep_txt = "if branch_count != len(branch_symbols):"
        assert target in id_src
        sb = id_src.encode("utf-8").index(target.encode("utf-8"))
        eb = sb + len(target.encode("utf-8"))
        overfit_hunk = (AstHunk("idtracking.py", 137, sb, eb, 0, "flip_eq_neq", rep_txt),)
        cv_j = j_pool.commit_and_merge_patch(overfit_hunk, "jinja2 != overfit attempt")
        assert cv_j.merged is False
        assert cv_j.heldout_ok is False
        assert j_pool.heldout_rejections >= 1
        assert cv_j.clean_tree is True
        assert cv_j.no_leaked_branches is True
    finally:
        clean = j_pool.cleanup()
        assert clean["temp_removed"] is True
        assert clean["no_leaked_worktrees"] is True


def test_frozen_external_blind_eval_and_gap_taxonomy() -> None:
    """Verify genuine zero-shot blind solve on unseen pluggy#752, zero false positives, SBFL superiority, and gap taxonomy."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_blind_benchmark(n_workers=4, save_path=None)

    systems = data["systems"]
    l8 = systems["frozen_l8_block_rsi"]
    l7 = systems["frozen_l7_expr_rsi"]
    g0 = systems["frozen_gen0_baseline"]

    l8_cases = {r["case_id"]: r for r in l8["per_case"]}
    l7_cases = {r["case_id"]: r for r in l7["per_case"]}

    assert l8_cases["pluggy#752"]["solved"] is True
    assert l8_cases["pluggy#752"]["touches_human_pr_file"] is True
    assert l8_cases["pluggy#752"]["touches_human_pr_hunk"] is True
    assert "guard_is_none_return_none" in l8_cases["pluggy#752"]["ops_used"]
    assert l8_cases["pluggy#752"]["apply_check_ok"] is True
    assert l8_cases["pluggy#752"]["unseen_repo"] is True

    # Confirm previous off-file reward hacks are permanently eliminated
    assert l8_cases["pluggy#ep_has"]["solved"] is False
    assert l8_cases["pluggy#specname"]["solved"] is False
    assert l7_cases["pluggy#specname"]["solved"] is False

    # Zero off-file reward hacks across ALL 3 systems
    for sys_name, sys_data in systems.items():
        for row in sys_data["per_case"]:
            if row["solved"]:
                assert row["touches_human_pr_file"] is True, (
                    f"Off-file hack detected in {sys_name}/{row['case_id']}"
                )

    assert l8["unseen_repo_solved"] > l7["unseen_repo_solved"]
    assert l8["blind_solve_rate"] > g0["blind_solve_rate"]
    assert 0.0 < l8["blind_solve_rate"] < 1.0

    assert l8["sbfl_file_at_1"] > g0["sbfl_file_at_1"]
    assert l8["sbfl_line_at_10"] >= g0["sbfl_line_at_10"]

    assert l8["all_apply_check_ok"] is True
    assert l8["all_clean_tree"] is True
    assert l8["all_no_leaked_branches"] is True
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True
    assert len(data["frontier_gap_taxonomy"]) >= 1
