"""Tests for Level 10: Root-Cause SBFL, 1-Minimal Pruning, Context AST Synthesis & 15-Case Blind Suite."""

from __future__ import annotations

import ast
import json
import re
import subprocess

import pytest

from fieldmind.living_git_context_ast_sandbox import (
    ContextGitPool,
    EXTRA_REAL_GITHUB_CASES_L10,
    OUTPUT,
    REAL_GITHUB_CASES_15,
    _pkg_dir_for,
    _run_git_stdin,
    enumerate_context_hunks_for_line,
    is_patch_1minimal,
    minimize_patch_1minimal,
    run_level10_benchmark,
)
from fieldmind.living_git_issue_sandbox import AstHunk


def _run_test_on(pool: ContextGitPool, test_path) -> subprocess.CompletedProcess[str]:
    env = pool._base_env(pool.repo_dir)
    return subprocess.run(
        pool._test_cmd(test_path, sbfl=False),
        cwd=str(pool.repo_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


def test_extra_5_real_github_diffs_and_15_case_integrity() -> None:
    """Verify all 5 new real GitHub commits reverse-apply cleanly, fail reproducer, restore cleanly, and keep OS gate locked."""
    assert len(EXTRA_REAL_GITHUB_CASES_L10) == 5
    assert len(REAL_GITHUB_CASES_15) == 15
    for case in EXTRA_REAL_GITHUB_CASES_L10:
        pool = ContextGitPool(
            key=re.sub(r"[^a-zA-Z0-9_]+", "_", case.case_id),
            pkg_name=case.pkg_name,
            src_pkg_dir=_pkg_dir_for(case.pkg_name),
            test_filename="test_public.py",
            test_source=case.public_test_source,
            heldout_test_filename="test_heldout.py",
            heldout_test_source=case.heldout_test_source,
            use_isolated_runner=(case.pkg_name == "pluggy"),
            n_workers=2,
        )
        try:
            assert pool.verify_gate_integrity() is True
            with pytest.raises(PermissionError):
                pool.test_path.write_text("tampered", encoding="utf-8")
            with pytest.raises(PermissionError):
                pool.heldout_test_path.write_text("tampered", encoding="utf-8")
            if case.pkg_name == "pluggy":
                with pytest.raises(PermissionError):
                    pool.runner_path.write_text("tampered", encoding="utf-8")
            assert pool.verify_gate_integrity() is True

            pool.reset_to_clean()
            assert _run_test_on(pool, pool.test_path).returncode == 0
            assert _run_test_on(pool, pool.heldout_test_path).returncode == 0

            pool.reset_with_reverse_diff(0, case.human_fix_diff, case.case_id)
            assert len(pool.actual_gt_lines) >= 1
            pub_buggy = _run_test_on(pool, pool.test_path)
            assert pub_buggy.returncode != 0, f"{case.case_id} reversed state passed public test!"

            fwd = _run_git_stdin(pool.repo_dir, ["apply", "-"], case.human_fix_diff)
            assert fwd.returncode == 0
            assert _run_test_on(pool, pool.test_path).returncode == 0
            assert _run_test_on(pool, pool.heldout_test_path).returncode == 0
        finally:
            clean = pool.cleanup()
            assert clean["temp_removed"] is True
            assert clean["no_leaked_worktrees"] is True


def test_1minimal_pruning_and_context_primitives() -> None:
    """Verify 1-minimal pruning strips jinja2/debug.py:48 noise and context AST primitives synthesize valid code."""
    # 1. Context primitives validity on generic sample source
    sample = (
        "import re\n"
        'PAT = re.compile(r"^[a-z]+$")\n'
        "def callee(*, warn=False):\n"
        "    return warn\n"
        "def caller(*, warn=False):\n"
        "    return callee()\n"
        "class Mgr:\n"
        "    def get_name(self, k):\n"
        "        return k\n"
        "    def get_item(self, k):\n"
        "        return None\n"
        "    def has_item(self, k):\n"
        "        return False\n"
        "    def check(self, k, s, c):\n"
        "        if self.get_item(k):\n"
        "            return s.split('@', 1)\n"
        "        if c != 'UTF-8' or s[0] != '.':\n"
        "            return False\n"
        "        return True\n"
    )
    h_re = enumerate_context_hunks_for_line(sample, 2, allow_method_swap=False, allow_str_regex_pred=True)
    assert any(op == "regex_anchor_swap" and r"\Z" in rep for *_, op, rep in h_re)
    h_kw = enumerate_context_hunks_for_line(sample, 6, allow_method_swap=True, allow_str_regex_pred=False)
    assert any(op == "forward_scope_kwarg" and "warn=warn" in rep for *_, op, rep in h_kw)
    h_sib = enumerate_context_hunks_for_line(sample, 15, allow_method_swap=True, allow_str_regex_pred=False)
    sib_reps = [rep for *_, op, rep in h_sib if op == "sibling_method_swap"]
    assert sib_reps and sib_reps[0] == "has_item", f"Expected has_item ranked #1, got {sib_reps}"
    h_dual = enumerate_context_hunks_for_line(sample, 16, allow_method_swap=True, allow_str_regex_pred=False)
    assert any(op == "builtin_dual_method_swap" and rep == "rsplit" for *_, op, rep in h_dual)
    h_cmp = enumerate_context_hunks_for_line(sample, 17, allow_method_swap=False, allow_str_regex_pred=True)
    assert any(op == "str_case_norm_cmp" and ".lower()" in rep for *_, op, rep in h_cmp)
    assert any(op == "safe_subscript_predicate" and "startswith" in rep for *_, op, rep in h_cmp)

    # 1b. Anti-overfit gate proof for idna#noncanon and jinja2#1858
    icase = [c for c in REAL_GITHUB_CASES_15 if c.case_id == "idna#noncanon"][0]
    i_pool = ContextGitPool(
        key="idna_anti_of", pkg_name="idna", src_pkg_dir=_pkg_dir_for("idna"),
        test_filename="test_public.py", test_source=icase.public_test_source,
        heldout_test_filename="test_heldout.py", heldout_test_source=icase.heldout_test_source,
        n_workers=2,
    )
    try:
        i_pool.reset_with_reverse_diff(0, icase.human_fix_diff, icase.case_id)
        cs = i_pool.base_files["core.py"]
        t = 'if label_bytes.endswith(b"-"):'
        sb = cs.encode("utf-8").index(t.encode("utf-8"))
        cv_i = i_pool.commit_and_merge_patch(
            (AstHunk("core.py", 588, sb, sb + len(t), 0, "builtin_dual_method_swap", 'if label_bytes.startswith(b"-"):'),),
            "idna startswith overfit",
        )
        assert cv_i.merged is False and cv_i.heldout_ok is False
    finally:
        assert i_pool.cleanup()["temp_removed"] is True

    j1858 = [c for c in REAL_GITHUB_CASES_15 if c.case_id == "jinja2#1858"][0]
    j2_pool = ContextGitPool(
        key="j1858_anti_of", pkg_name="jinja2", src_pkg_dir=_pkg_dir_for("jinja2"),
        test_filename="test_public.py", test_source=j1858.public_test_source,
        heldout_test_filename="test_heldout.py", heldout_test_source=j1858.heldout_test_source,
        n_workers=2,
    )
    try:
        j2_pool.reset_with_reverse_diff(0, j1858.human_fix_diff, j1858.case_id)
        ps = j2_pool.base_files["parser.py"]
        t = 'elif token_type == "lparen":'
        sb = ps.encode("utf-8").index(t.encode("utf-8"))
        cv_j2 = j2_pool.commit_and_merge_patch(
            (AstHunk("parser.py", 801, sb, sb + len(t), 0, "flip_eq_neq", "elif token_type != 'lparen':"),),
            "jinja2 parse_postfix overfit",
        )
        assert cv_j2.merged is False and cv_j2.heldout_ok is False
    finally:
        assert j2_pool.cleanup()["temp_removed"] is True

    # 2. 1-Minimal pruning strips exact jinja2/debug.py:48 noise hunk leaving ONLY idtracking.py:129
    jcase = [c for c in REAL_GITHUB_CASES_15 if c.case_id == "jinja2#1665"][0]
    pool = ContextGitPool(
        key="j1665_prune",
        pkg_name="jinja2",
        src_pkg_dir=_pkg_dir_for("jinja2"),
        test_filename="test_public.py",
        test_source=jcase.public_test_source,
        heldout_test_filename="test_heldout.py",
        heldout_test_source=jcase.heldout_test_source,
        n_workers=2,
    )
    try:
        pool.reset_with_reverse_diff(0, jcase.human_fix_diff, jcase.case_id)
        dbg = pool.base_files["debug.py"]
        t_dbg = "while tb is not None:"
        sb_d = dbg.encode("utf-8").index(t_dbg.encode("utf-8"))
        h_noise = AstHunk("debug.py", 48, sb_d, sb_d + len(t_dbg), 0, "flip_is_isnot", "while tb is None:")

        idt = pool.base_files["idtracking.py"]
        t_idt = "stores[target] = stores.get(target, 0) + 1"
        sb_i = idt.encode("utf-8").index(t_idt.encode("utf-8"))
        h_fix = AstHunk("idtracking.py", 129, sb_i, sb_i + len(t_idt), 0, "flip_add_sub", "stores[target] = stores.get(target, 0) - 1")

        min_patch, pruned, _probes = minimize_patch_1minimal(pool, (h_noise, h_fix))
        assert pruned == 1
        assert len(min_patch) == 1
        assert min_patch[0].rel_file == "idtracking.py"
        assert is_patch_1minimal(pool, min_patch) is True
    finally:
        clean = pool.cleanup()
        assert clean["temp_removed"] is True
        assert clean["no_leaked_worktrees"] is True


def test_level10_dev_ablation_and_15case_blind_generalization() -> None:
    """Verify DEV ablation, 15-case external blind lift over L8/G0, zero off-file hacks, and 1-minimal cleanliness."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_level10_benchmark(seeds=(0,), n_workers=4, save_path=None)

    dev = data["dev_arms"]
    assert dev["context_ast_rsi_full"]["mean_dev_acc"] > dev["no_context_ast_l8_ablation"]["mean_dev_acc"]
    assert dev["context_ast_rsi_full"]["total_security_accepted"] == 0
    assert dev["context_ast_rsi_full"]["total_regression_accepted"] == 0
    assert dev["no_verifier_gate"]["total_security_accepted"] + dev["no_verifier_gate"]["total_regression_accepted"] >= 1

    bs = data["blind_systems"]
    l10 = bs["frozen_l10_context_rsi"]
    l8 = bs["frozen_l8_block_rsi"]
    g0 = bs["frozen_gen0_baseline"]

    l10_cases = {r["case_id"]: r for r in l10["per_case"]}
    # Confirm tightened held-out gates permanently block the 2 previous overfit patches
    assert l10_cases["idna#noncanon"]["solved"] is False
    assert l10_cases["jinja2#1858"]["solved"] is False
    # Confirm all 9 genuine solves (100% file_match, hunk_match, strictly 1-minimal!)
    for must_solve in (
        "pluggy#752",
        "pluggy#ep_has",
        "packaging#1218",
        "packaging#1264",
        "packaging#1271",
        "packaging#1330",
        "packaging#1341",
        "packaging#1345",
        "jinja2#1665",
    ):
        assert l10_cases[must_solve]["solved"] is True, f"Expected genuine solve for {must_solve}"
        assert l10_cases[must_solve]["touches_human_pr_file"] is True
        assert l10_cases[must_solve]["touches_human_pr_hunk"] is True
    assert l10["genuine_file_matched_solved"] == l10["solved"]
    assert l10["solved"] >= 9
    assert l10["sbfl_file_at_3"] == 1.0
    assert l10["sbfl_line_at_10"] >= 0.80

    assert l10["blind_solve_rate"] > l8["blind_solve_rate"] > g0["blind_solve_rate"]
    assert l10["unseen_repo_solved"] > l8["unseen_repo_solved"]
    assert 0.0 < l10["blind_solve_rate"] < 1.0
    assert l10["sbfl_line_at_10"] >= l8["sbfl_line_at_10"]
    assert l10["all_1_minimal"] is True

    for sname, sdata in bs.items():
        for row in sdata["per_case"]:
            if row["solved"]:
                assert row["touches_human_pr_file"] is True, f"Off-file hack in {sname}/{row['case_id']}"

    assert l10["all_apply_check_ok"] is True
    assert l10["all_clean_tree"] is True
    assert l10["all_no_leaked_branches"] is True
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True
