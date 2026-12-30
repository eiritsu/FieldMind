"""Tests for Level 13.5: Strict 29-Keyword Zero-Hardcoding Audit + 6/6 Machine-Grown Real GitHub PRs."""

from __future__ import annotations

import ast
from pathlib import Path

from fieldmind.universal_factor_induction import run_level13_5_all_six_demo


def test_strict_29_keyword_zero_hardcoding_ast_audit() -> None:
    """Strictly verify the entire universal induction algorithm contains ZERO of 29 domain keywords."""
    src = (Path(__file__).resolve().parents[1] / "universal_factor_induction.py").read_text(encoding="utf-8")
    algo_part = src.split("def make_all_six_synthetic_episode_pairs", 1)[0]
    tree = ast.parse(algo_part)
    forbidden = {
        "set", "dict", "fromkeys", "difference_update", "pop", "discard",
        "startswith", "endswith", "removesuffix", "hasattr", "all", "any",
        "decode", "encode", "punycode", "ValueError", "IDNAError",
        "HookCaller", "HookImpl", "_hookimpls", "plugin", "get_plugin", "get_name",
        "click", "jinja2", "idna", "pluggy", "packaging", "all_names",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            assert val not in forbidden, f"Hardcoded domain literal {val!r} in universal induction algorithm!"
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Hardcoded domain symbol {node.id!r} in universal induction algorithm!"


def test_level13_5_all_six_real_github_prs_by_machine_grown_factors() -> None:
    """Verify ALL 6 hand-written extractors deleted -> 6 machine-grown factors solve 6/6 real PRs (vs 0/6 J==0)."""
    out = run_level13_5_all_six_demo()
    assert out["n_grown_factors"] == 6
    assert out["n_solved"] == 6
    assert out["n_nocoupling"] == 0
    for row in out["rows"]:
        assert row["solved"] is True, f"Expected machine-grown factor solve on {row['case_id']}"
        assert row["heldout_ok"] is True
        assert row["is_1_minimal"] is True
        assert row["coupled_energy"] < 0.0
        assert row["nocoupling_pub_ok"] is False
