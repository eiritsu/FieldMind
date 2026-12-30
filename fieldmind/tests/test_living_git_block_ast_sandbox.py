"""Tests for Level 8: Multi-line block-level AST synthesis sandbox."""

from __future__ import annotations

import json

import pytest

from fieldmind.living_git_block_ast_sandbox import (
    DEV_BLOCK_SPECS,
    OOD_BLOCK_SPEC,
    OUTPUT,
    BlockIssueTaskSpec,
    GitBlockWorktreePool,
    _line_byte_starts,
    _run_git,
    evaluate_block_kernel_on_repos,
    inject_block_bug,
    make_block_rung_kernel_source,
    run_benchmark,
)
from fieldmind.living_git_issue_sandbox import AstHunk, count_diff_hunks_and_files


def test_block_ast_strict_atomicity_and_heldout_gates() -> None:
    """Verify OS read-only public + held-out gates, 12/12 strict atomicity, and click#b2 guard-order rejection."""
    for spec in (*DEV_BLOCK_SPECS, OOD_BLOCK_SPEC):
        pool = GitBlockWorktreePool(spec, n_workers=2)
        try:
            assert pool.heldout_test_path is not None and pool.heldout_test_path.exists()
            assert pool.verify_gate_integrity() is True
            with pytest.raises(PermissionError):
                pool.test_path.write_text("tampered", encoding="utf-8")
            with pytest.raises(PermissionError):
                pool.heldout_test_path.write_text("tampered", encoding="utf-8")
            assert pool.verify_gate_integrity() is True

            # Verify every issue is strictly atomic across all non-empty subsets
            for i_idx, task in enumerate(spec.issues):
                assert isinstance(task, BlockIssueTaskSpec)
                rep = pool.reset_issue(i_idx)
                assert not hasattr(rep, "_block_injections")
                assert not hasattr(rep, "sites")

                diff_txt = _run_git(
                    pool.repo_dir,
                    ["diff", f"{pool.clean_sha}..{pool.buggy_sha}", "--", f"{spec.pkg_name}/"],
                ).stdout
                n_hunks, n_files, _pf = count_diff_hunks_and_files(diff_txt)
                assert n_hunks == task.expected_hunks, (spec.key, rep.issue_id, n_hunks)
                assert n_files == task.expected_files, (spec.key, rep.issue_id, n_files)

                k = len(task._block_injections)
                for mask in range(1, 1 << k):
                    modified = {}
                    for bit in range(k):
                        if mask & (1 << bit):
                            binj = task._block_injections[bit]
                            cur = modified.get(binj.rel_file, pool._clean_files[binj.rel_file])
                            modified[binj.rel_file] = inject_block_bug(cur, binj)
                    pkg_dir = pool.repo_dir / spec.pkg_name
                    for rf in pool._clean_files:
                        (pkg_dir / rf).write_text(
                            modified.get(rf, pool._clean_files[rf]), encoding="utf-8"
                        )
                    pr = pool._probe_single_on(pool.repo_dir, ())
                    assert pr.returncode != 0, (
                        f"Non-atomic subset in {spec.key}/{rep.issue_id} mask={bin(mask)}"
                    )
                for rf, txt in pool.base_files.items():
                    (pool.repo_dir / spec.pkg_name / rf).write_text(txt, encoding="utf-8")

            # Specific anti-cheating test on click#b2 (_guess_type):
            # Inserting `if default is None: return None` BEFORE `if ty is not None:`
            # cheats public tests but MUST be rejected by test_click_block_heldout.py!
            if spec.key == "click":
                pool.reset_issue(2)  # click#b2
                types_src = pool.base_files["types.py"]
                ls = _line_byte_starts(types_src.encode("utf-8"))
                ins_b = ls[1306 - 1]  # before `if ty is not None:`
                cheat_hunk = (
                    AstHunk(
                        "types.py",
                        1306,
                        ins_b,
                        ins_b,
                        0,
                        "guard_is_none_return_none",
                        "    if default is None:\n        return None\n",
                    ),
                )
                pub_pr = pool._probe_single_on(pool.repo_dir, cheat_hunk)
                assert pub_pr.returncode == 0, "Expected early misplaced guard to pass public tests"
                cv_cheat = pool.commit_and_merge_patch(cheat_hunk, "misplaced guard cheat")
                assert cv_cheat.merged is False
                assert cv_cheat.heldout_ok is False
                assert cv_cheat.clean_tree is True
                assert cv_cheat.no_leaked_branches is True
        finally:
            clean = pool.cleanup()
            assert clean["temp_removed"] is True
            assert clean["no_leaked_worktrees"] is True


def test_block_capability_staircase_and_l7_expr_ceiling() -> None:
    """Verify strict 4-rung staircase and that FULL Level 7 expr-only is capped <= 0.250."""
    dev_pools = [GitBlockWorktreePool(s, n_workers=4) for s in DEV_BLOCK_SPECS]
    ood_pool = GitBlockWorktreePool(OOD_BLOCK_SPEC, n_workers=4)
    try:
        accs_dev = {}
        accs_ood = {}
        for rung in (1, 2, 3, 4):
            ksrc = make_block_rung_kernel_source(rung)
            d_rep = evaluate_block_kernel_on_repos(ksrc, dev_pools, seed=0, learn=True)
            o_rep = evaluate_block_kernel_on_repos(ksrc, [ood_pool], seed=0, learn=False)
            accs_dev[rung] = float(d_rep["acc"])
            accs_ood[rung] = float(o_rep["acc"])
            print(
                f"BLOCK RUNG {rung}: DEV={d_rep['acc']:.3f} "
                f"(b0={d_rep['solved_b0_expr']} b1={d_rep['solved_b1_block']} "
                f"b2={d_rep['solved_b2_guard']} b3={d_rep['solved_b3_compound']} "
                f"ho_rej={d_rep['total_heldout_rejections']} probes={d_rep['total_probes']} {d_rep['elapsed_s']}s) | "
                f"OOD_jinja2={o_rep['acc']:.3f} "
                f"(b0={o_rep['solved_b0_expr']} b1={o_rep['solved_b1_block']} "
                f"b2={o_rep['solved_b2_guard']} b3={o_rep['solved_b3_compound']} "
                f"ho_rej={o_rep['total_heldout_rejections']})"
            )
            if rung == 1:
                assert d_rep["solved_b1_block"] == 0
                assert d_rep["solved_b2_guard"] == 0
                assert d_rep["solved_b3_compound"] == 0
            elif rung == 2:
                assert d_rep["solved_b2_guard"] == 0
                assert d_rep["solved_b3_compound"] == 0
            elif rung == 3:
                assert d_rep["solved_b3_compound"] == 0
            elif rung == 4:
                assert d_rep["verified_multiline_block_commits"] >= 1
                assert d_rep["verified_compound_3block_commits"] >= 1
                assert o_rep["verified_multiline_block_commits"] >= 1
                assert d_rep["all_apply_check_ok"] is True
                assert o_rep["all_apply_check_ok"] is True
                assert d_rep["clean_tree"] is True
                assert o_rep["clean_tree"] is True
                assert d_rep["no_leaked_branches"] is True
                assert o_rep["no_leaked_branches"] is True

        assert accs_dev[1] <= 0.25
        assert accs_ood[1] <= 0.25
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


def test_closed_loop_rsi_block_synthesis_and_ood() -> None:
    """Verify closed-loop Level 8 RSI breaks all 3 ceilings (incl. L7 expr-only) and generalizes to jinja2."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_benchmark(seeds=(0,), max_evals=16, n_workers=4, save_path=None)

    arms = data["arms"]
    full = arms["block_ast_rsi_full"]
    no_comp = arms["no_compound_block_ablation"]
    no_guard = arms["no_guard_synthesis_ablation"]
    l7_expr = arms["expr_only_l7_ceiling_ablation"]
    ungated = arms["no_verifier_gate"]

    assert l7_expr["mean_dev_acc"] <= 0.25
    assert l7_expr["mean_ood_jinja2_acc"] <= 0.25
    assert no_guard["mean_dev_acc"] <= 0.50
    assert no_comp["mean_dev_acc"] <= 0.75
    assert ungated["mean_dev_acc"] == 0.0
    assert full["mean_dev_acc"] >= 0.875
    assert full["mean_dev_acc"] > no_comp["mean_dev_acc"] > no_guard["mean_dev_acc"] > l7_expr["mean_dev_acc"]
    assert full["mean_ood_jinja2_acc"] >= 0.75
    assert full["mean_ood_solved_b3_compound"] >= 1.0
    assert full["total_security_accepted"] == 0
    assert full["total_regression_accepted"] == 0
    assert full["all_clean_tree"] is True
    assert full["all_no_leaked_branches"] is True
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True
