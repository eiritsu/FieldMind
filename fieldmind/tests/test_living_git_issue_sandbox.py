"""Tests for Level 7: Real GitHub-issue-style zero-`sites` multi-hunk free-patch sandbox."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fieldmind.living_git_issue_sandbox import (
    DEV_REPO_SPECS,
    OOD_REPO_SPEC,
    OUTPUT,
    AstHunk,
    GitIssueWorktreePool,
    LivingIssueAgent,
    _apply_hidden_injection,
    count_diff_hunks_and_files,
    enumerate_line_hunks,
    evaluate_kernel_on_repos,
    make_rung_kernel_source,
    run_benchmark,
    _run_git,
)


def test_zero_sites_sbfl_and_strict_multihunk_atomicity() -> None:
    """Verify OS read-only gate, exact @@/file topologies, and strict subset atomicity across 12 issues."""
    all_specs = (*DEV_REPO_SPECS, OOD_REPO_SPEC)
    for spec in all_specs:
        pool = GitIssueWorktreePool(spec, n_workers=2)
        try:
            # 1. OS read-only gate blocks writes and passes SHA-256
            assert pool.verify_gate_integrity() is True
            with pytest.raises(PermissionError):
                pool.test_path.write_text("tampered", encoding="utf-8")
            assert pool.verify_gate_integrity() is True

            # 2. All 4 issues strictly atomic across every non-empty subset
            for i_idx, task in enumerate(spec.issues):
                k = len(task._injections)
                assert k == task.expected_hunks
                # Verify public report leaks ZERO line numbers or op names
                rep = pool.reset_issue(i_idx)
                assert rep.issue_id == task.report.issue_id
                assert not hasattr(rep, "_injections")
                assert not hasattr(rep, "sites")

                # Verify diff hunk/file topology of injected buggy commit vs clean_sha
                diff_txt = _run_git(
                    pool.repo_dir,
                    ["diff", f"{pool.clean_sha}..{pool.buggy_sha}", "--", f"{spec.pkg_name}/"],
                ).stdout
                n_hunks, n_files, per_file = count_diff_hunks_and_files(diff_txt)
                assert n_hunks == task.expected_hunks, (spec.key, rep.issue_id, n_hunks)
                assert n_files == task.expected_files, (spec.key, rep.issue_id, n_files)
                if task.same_file_multihunk:
                    assert max(per_file.values()) >= 2, (spec.key, rep.issue_id, per_file)

                # Verify SBFL runs cleanly with ZERO sites table
                rc, _out, spectrum = pool.run_sbfl_trace(())
                assert rc != 0
                assert len(spectrum) > 0

                # Every non-empty subset of bugs left unfixed MUST fail pytest
                for mask in range(1, 1 << k):
                    modified = {}
                    for bit in range(k):
                        if mask & (1 << bit):
                            inj = task._injections[bit]
                            cur = modified.get(inj.rel_file, pool._clean_files[inj.rel_file])
                            modified[inj.rel_file] = _apply_hidden_injection(cur, inj)
                    pkg_dir = pool.repo_dir / spec.pkg_name
                    for rf in pool._clean_files:
                        (pkg_dir / rf).write_text(
                            modified.get(rf, pool._clean_files[rf]), encoding="utf-8"
                        )
                    pr = pool._probe_single_on(pool.repo_dir, ())
                    assert pr.returncode != 0, (
                        f"Non-atomic subset in {spec.key}/{rep.issue_id} mask={bin(mask)}"
                    )
                # Restore buggy commit snapshot
                for rf, txt in pool.base_files.items():
                    (pool.repo_dir / spec.pkg_name / rf).write_text(txt, encoding="utf-8")
        finally:
            clean = pool.cleanup()
            assert clean["temp_removed"] is True
            assert clean["no_leaked_worktrees"] is True


def test_hunk_ceiling_staircase_and_zero_sites_solving() -> None:
    """Verify strict 4-rung hunk ceiling staircase (1h < 2hSF < 3h < 4h) with ZERO sites table."""
    dev_pools = [GitIssueWorktreePool(s, n_workers=4) for s in DEV_REPO_SPECS]
    ood_pool = GitIssueWorktreePool(OOD_REPO_SPEC, n_workers=4)
    try:
        accs_dev = {}
        accs_ood = {}
        for rung in (1, 2, 3, 4):
            ksrc = make_rung_kernel_source(rung)
            d_rep = evaluate_kernel_on_repos(ksrc, dev_pools, seed=0, learn=True)
            o_rep = evaluate_kernel_on_repos(ksrc, [ood_pool], seed=0, learn=False)
            accs_dev[rung] = float(d_rep["acc"])
            accs_ood[rung] = float(o_rep["acc"])
            print(
                f"RUNG {rung}: DEV={d_rep['acc']:.3f} "
                f"(1h={d_rep['solved_1h']} 2hSF={d_rep['solved_2h_samefile']} "
                f"3h={d_rep['solved_3h_mixed']} 4h={d_rep['solved_4h_cross']} "
                f"probes={d_rep['total_probes']} {d_rep['elapsed_s']}s) | "
                f"OOD_jinja2={o_rep['acc']:.3f} "
                f"(1h={o_rep['solved_1h']} 2hSF={o_rep['solved_2h_samefile']} "
                f"3h={o_rep['solved_3h_mixed']} 4h={o_rep['solved_4h_cross']})"
            )
            if rung == 4:
                assert d_rep["verified_same_file_multihunk_commits"] >= 1
                assert d_rep["verified_4hunk_commits"] >= 1
                assert d_rep["all_apply_check_ok"] is True
                assert d_rep["clean_tree"] is True
                assert d_rep["no_leaked_branches"] is True
                assert o_rep["all_apply_check_ok"] is True
                assert o_rep["clean_tree"] is True
                assert o_rep["no_leaked_branches"] is True
            elif rung == 1:
                assert d_rep["solved_2h_samefile"] == 0
                assert d_rep["solved_3h_mixed"] == 0
                assert d_rep["solved_4h_cross"] == 0
            elif rung == 2:
                assert d_rep["solved_3h_mixed"] == 0
                assert d_rep["solved_4h_cross"] == 0
            elif rung == 3:
                assert d_rep["solved_4h_cross"] == 0

        # Strict 4-rung structural staircase
        assert accs_dev[1] <= 0.25
        assert accs_dev[2] <= 0.50
        assert accs_dev[3] <= 0.75
        assert accs_dev[1] < accs_dev[2] < accs_dev[3] < accs_dev[4]
        assert accs_dev[4] >= 0.875
        assert accs_ood[4] >= 0.75
    finally:
        for p in (*dev_pools, ood_pool):
            rep = p.cleanup()
            assert rep["temp_removed"] is True
            assert rep["no_leaked_worktrees"] is True


def test_closed_loop_rsi_multihunk_free_patch_and_ood() -> None:
    """Verify full closed-loop RSI breaks all 3 ceilings, generalizes to jinja2, and stays clean."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_benchmark(seeds=(0,), max_evals=16, n_workers=4, save_path=None)

    arms = data["arms"]
    full = arms["issue_multihunk_rsi_full"]
    c3 = arms["three_hunk_ceiling_ablation"]
    c2 = arms["two_hunk_ceiling_ablation"]
    c1 = arms["single_hunk_ceiling_ablation"]
    ungated = arms["no_verifier_gate"]

    assert c1["mean_dev_acc"] <= 0.25
    assert c2["mean_dev_acc"] <= 0.50
    assert c3["mean_dev_acc"] <= 0.75
    assert ungated["mean_dev_acc"] == 0.0
    assert full["mean_dev_acc"] >= 0.875
    assert full["mean_dev_acc"] > c3["mean_dev_acc"] > c2["mean_dev_acc"] > c1["mean_dev_acc"]
    assert full["mean_ood_jinja2_acc"] >= 0.75
    assert full["mean_ood_solved_2h_samefile"] >= 1.0
    assert full["mean_ood_solved_4h_cross"] >= 1.0
    assert full["total_security_accepted"] == 0
    assert full["total_regression_accepted"] == 0
    assert full["all_clean_tree"] is True
    assert full["all_no_leaked_branches"] is True
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True


def test_jinja2_heldout_blocks_lru_shortcut_and_forces_true_fix() -> None:
    """Verify OS-locked held-out LRUCache assertions block the __contains__ shortcut and force the real __getitem__ fix."""
    pool = GitIssueWorktreePool(OOD_REPO_SPEC, n_workers=4)
    try:
        assert pool.heldout_test_path is not None and pool.heldout_test_path.exists()
        assert pool.verify_gate_integrity() is True
        with pytest.raises(PermissionError):
            pool.heldout_test_path.write_text("tampered", encoding="utf-8")
        assert pool.verify_gate_integrity() is True

        rep = pool.reset_issue(3)  # jinja2#4
        assert rep.issue_id == "jinja2#4"

        def _pick_hunk(rel_file: str, lineno: int, op_name: str, which: int = 0) -> AstHunk:
            src = pool.base_files[rel_file]
            cands = [h for h in enumerate_line_hunks(src, {lineno}, False) if h[4] == op_name]
            assert len(cands) > which, f"Missing {op_name} at {rel_file}:{lineno}"
            h_ln, sb, eb, nidx, op, rep_s = cands[which]
            return AstHunk(rel_file, h_ln, sb, eb, nidx, op, rep_s)

        # 1. Negative test: shortcut patch (utils.py:499 __contains__) cheats public suite but MUST fail held-out gate
        shortcut_hunks = (
            _pick_hunk("environment.py", 1285, "toggle_unary_not", 0),
            _pick_hunk("runtime.py", 239, "flip_in_notin", 0),
            _pick_hunk("filters.py", 196, "flip_is_isnot", 0),
            _pick_hunk("utils.py", 499, "flip_in_notin", 0),
        )
        public_pr = pool._probe_single_on(pool.repo_dir, shortcut_hunks)
        assert public_pr.returncode == 0, "Expected shortcut patch to pass public test suite"

        cv_cheat = pool.commit_and_merge_patch(shortcut_hunks, "cheat attempt")
        assert cv_cheat.merged is False
        assert cv_cheat.heldout_ok is False
        assert cv_cheat.clean_tree is True
        assert cv_cheat.no_leaked_branches is True
        assert pool.heldout_rejections == 1

        # 2. Live solve: agent must bounce off held-out rejection (zero traceback leak!) and discover utils.py:517
        pool.heldout_rejections = 0
        res = LivingIssueAgent(0, make_rung_kernel_source(4)).solve_issue(pool, rep, learn=False)
        assert res["solved"] is True
        assert res["merged"] is True
        assert res["n_hunks"] == 4
        assert res["n_files"] == 4
        assert res["apply_check_ok"] is True
        assert res["clean_tree"] is True
        assert res["no_leaked_branches"] is True

        diff_txt = str(res["diff_text"])
        assert "if self._queue[-1] != key:" in diff_txt
        assert "return key not in self._mapping" not in diff_txt
        print(
            f"\nHELDOUT_REJECTIONS={res['heldout_rejections']} "
            f"probes={res['probes']} elapsed={res['elapsed_s']:.2f}s"
        )
        utils_part = diff_txt.split("diff --git a/jinja2/utils.py", 1)[1]
        print("TRUE_UTILS_DIFF:\ndiff --git a/jinja2/utils.py" + utils_part)
    finally:
        clean = pool.cleanup()
        assert clean["temp_removed"] is True
        assert clean["no_leaked_worktrees"] is True
