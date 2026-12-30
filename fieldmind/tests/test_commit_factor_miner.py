"""Tests for Level 15: Autonomous Historical Git Commit Mining & Zero-Toy Blind Transfer."""

from __future__ import annotations

import ast
import glob
import shutil
import tempfile
from pathlib import Path

import numpy as np

from fieldmind.commit_factor_miner import (
    build_noisy_training_git_repos,
    check_factor_specificity,
    harvest_commit_slices,
    run_level15_commit_mining_bench,
)
from fieldmind.universal_factor_induction import UniversalInducedFactor, _meta_name_node


def test_strict_31_keyword_zero_hardcoding_ast_audit() -> None:
    """Verify the entire Stage 1-4 commit mining algorithm contains ZERO of 31 domain keywords."""
    src = (Path(__file__).resolve().parents[1] / "commit_factor_miner.py").read_text(encoding="utf-8")
    algo_part = src.split("def _commit_files", 1)[0]
    tree = ast.parse(algo_part)
    forbidden = {
        "set", "dict", "fromkeys", "difference_update", "pop", "discard",
        "startswith", "endswith", "removesuffix", "hasattr", "all", "any",
        "decode", "encode", "punycode", "ValueError", "IDNAError",
        "HookCaller", "HookImpl", "_hookimpls", "plugin", "get_plugin", "get_name",
        "click", "jinja2", "idna", "pluggy", "packaging", "all_names",
        "filelock", "docstring_parser",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            assert val not in forbidden, f"Hardcoded domain literal {val!r} found in commit_factor_miner algorithm!"
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Hardcoded domain symbol {node.id!r} found in commit_factor_miner algorithm!"
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden, f"Hardcoded domain attr {node.attr!r} found in commit_factor_miner algorithm!"


def test_mdl_specificity_gate_blocks_degenerate_wildcards() -> None:
    """Verify MDL Specificity Gate rejects collapsed `?E1 ==> ?E2`, identity, and unbound RHS metas."""
    # 1. Collapsed bare wildcard LHS
    stub_wild = UniversalInducedFactor(
        "bad_wild", "ANCHOR_EXPR_EDIT", None, None,
        _meta_name_node("E1"), (_meta_name_node("E2"),),
        "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
    )
    rep_wild = check_factor_specificity(stub_wild)
    assert rep_wild.passed is False
    assert rep_wild.reason == "bare_wildcard_lhs"

    # 2. Identity transform
    expr = ast.parse("a + b", mode="eval").body
    stub_id = UniversalInducedFactor(
        "bad_id", "ANCHOR_EXPR_EDIT", None, None,
        expr, (expr,),
        "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
    )
    rep_id = check_factor_specificity(stub_id)
    assert rep_id.passed is False
    assert rep_id.reason == "identity_target"

    # 3. Unbound metavariable in RHS
    lhs = ast.parse("__FM_U_V1__.foo(__FM_U_V2__)", mode="eval").body
    rhs = ast.parse("__FM_U_V1__.bar(__FM_U_V9__)", mode="eval").body
    stub_unbound = UniversalInducedFactor(
        "bad_unbound", "ANCHOR_EXPR_EDIT", None, None,
        lhs, (rhs,),
        "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
    )
    rep_unbound = check_factor_specificity(stub_unbound)
    assert rep_unbound.passed is False
    assert "V9" in rep_unbound.unbound_rhs_metas


def test_stage1_temporal_cutoff_and_noise_filtering() -> None:
    """Verify Stage 1 respects `--before` temporal cutoff and filters docs/formatting/non-F2P noise."""
    tmp = Path(tempfile.mkdtemp(prefix="fm_l15_t1_"))
    try:
        repos = build_noisy_training_git_repos(tmp)
        slices_cut, st_cut = harvest_commit_slices(repos[0], before_iso="2025-01-01T00:00:00Z")
        slices_all, st_all = harvest_commit_slices(repos[0], before_iso=None)
        # Future decoy commit at 2025-12-01 is seen only when cutoff is omitted
        assert st_all["commits_seen"] == st_cut["commits_seen"] + 1
        assert st_cut["commits_skipped_non_py"] >= 1
        assert st_cut["commits_skipped_no_ast_change"] >= 1
        assert st_cut["commits_skipped_not_f2p"] >= 1
        assert len(slices_cut) >= 7
        for sl in slices_cut:
            assert sl.commit_iso < "2025-01-01T00:00:00Z"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_level15_zero_toy_end_to_end_real_github_blind_transfer() -> None:
    """End-to-end Level 15: 0 toy pairs -> mine from noisy Git repos -> 8/8 real coupled blind (vs 0/8 J==0)."""
    res = run_level15_commit_mining_bench(save_path=None)
    mf = res["mining_full"]
    a_full = res["arms"]["l15_mined_full"]
    a_nc = res["arms"]["l15_mined_no_coupling"]
    a_nospec = res["arms"]["l15_no_specificity_gate_audit"]

    # Stage 1-4 mining integrity
    assert mf["n_mined_factors"] >= 7
    assert mf["commits_skipped_non_py"] >= 2
    assert mf["commits_skipped_no_ast_change"] >= 2
    assert mf["commits_skipped_not_f2p"] >= 1
    assert (
        mf["commits_skipped_non_py"]
        + mf["commits_skipped_no_ast_change"]
        + mf["commits_skipped_not_f2p"]
    ) >= 7
    assert mf["rejected_specificity"] >= 1
    assert a_nospec["n_spurious_degenerate_factors"] >= 1

    # Zero-toy real blind transfer (6 GitHub PRs + 2 L14 unseen coupled tasks)
    assert a_full["n_cases"] == 8
    assert a_full["n_solved"] == 8, f"Expected 8/8 zero-toy blind transfer, got {a_full}"
    assert a_full["all_1_minimal"] is True
    assert a_nc["n_solved"] == 0, f"Expected 0/8 at J==0, got {a_nc}"

    # SWR offline sleep consolidation occurred
    assert mf["swr_stats"]["field_slow_norm_after"] > mf["swr_stats"]["field_slow_norm_before"]
    assert mf["swr_stats"]["bridge_slow_norm_after"] > mf["swr_stats"]["bridge_slow_norm_before"]

    # Zero leaked temp directories
    leaked = glob.glob(tempfile.gettempdir() + "/fm_l15_*")
    assert not leaked, f"Leaked temp dirs: {leaked}"
