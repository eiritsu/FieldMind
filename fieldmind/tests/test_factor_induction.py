"""Tests for Level 13: Zero-Hardcoding Coupled AST/DFG Factor Induction & Real `click#help_order` Transfer."""

from __future__ import annotations

import ast
from pathlib import Path

from fieldmind.code_energy_field import CodeEnergyField
from fieldmind.factor_induction import (
    ContrastEpisode,
    build_graph_from_induced_factors,
    induce_coupled_factor,
    run_level13_demo,
)
from fieldmind.living_git_context_ast_sandbox import RootCauseSpectrumLine
from fieldmind.living_git_issue_sandbox import apply_surgical_hunks


def test_zero_hardcoding_ast_audit() -> None:
    """Strictly verify the induction algorithm contains ZERO domain-specific keywords."""
    src = (Path(__file__).resolve().parents[1] / "factor_induction.py").read_text(encoding="utf-8")
    algo_part = src.split("def make_synthetic_demo_episodes", 1)[0]
    tree = ast.parse(algo_part)
    forbidden = {
        "set", "dict", "fromkeys", "difference_update", "pop", "discard",
        "deque", "popleft", "click", "all_names", "help_option_names",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.strip()
            assert val not in forbidden, f"Hardcoded domain literal {val!r} found in induction algorithm!"
        if isinstance(node, ast.Name):
            assert node.id not in forbidden, f"Hardcoded domain symbol {node.id!r} found in induction algorithm!"


def test_induces_second_unrelated_coupled_family_zero_shot() -> None:
    """Prove the EXACT SAME inductor grows a totally different coupled factor (`set`+`discard` -> `dict`+`pop`)."""
    ep1 = ContrastEpisode(
        name="ep_a",
        buggy_src=(
            "def prune_one(vals, bad):\n"
            "    box = set(vals)\n"
            "    box.discard(bad)\n"
            "    return list(box)\n"
        ),
        fixed_src=(
            "def prune_one(vals, bad):\n"
            "    box = dict.fromkeys(vals)\n"
            "    box.pop(bad, None)\n"
            "    return list(box)\n"
        ),
        check_fn=lambda ns: ns["prune_one"](["z", "a", "m", "a"], "m") == ["z", "a"],
    )
    ep2 = ContrastEpisode(
        name="ep_b",
        buggy_src=(
            "def clean_two(seq, x, y):\n"
            "    acc = set(seq)\n"
            "    acc.discard(x)\n"
            "    acc.discard(y)\n"
            "    return list(acc)\n"
        ),
        fixed_src=(
            "def clean_two(seq, x, y):\n"
            "    acc = dict.fromkeys(seq)\n"
            "    acc.pop(x, None)\n"
            "    acc.pop(y, None)\n"
            "    return list(acc)\n"
        ),
        check_fn=lambda ns: True,
    )
    f = induce_coupled_factor([ep1, ep2], factor_id="grown_discard_factor")
    assert f is not None
    # Physical 4-corner probing MUST discover runtime crashes on (1,0) and (0,1) and PASS on (1,1)!
    assert f.probe_outcomes[(1, 0)].startswith("CRASH:")
    assert f.probe_outcomes[(0, 1)].startswith("CRASH:")
    assert f.probe_outcomes[(1, 1)] == "PASS"
    assert float(f.j_def_use[1, 0]) < 0.0 and float(f.j_def_use[0, 1]) < 0.0 and float(f.j_def_use[1, 1]) > 0.0

    # Zero-shot transfer to completely unseen function with different names & 3 discard sites!
    unseen = (
        "def keep_ordered_minus(entries, a, b, c):\n"
        "    kept = set(entries)\n"
        "    kept.discard(a)\n"
        "    kept.discard(b)\n"
        "    kept.discard(c)\n"
        "    return list(kept)\n"
    )
    sl = RootCauseSpectrumLine("u.py", 2, "keep_ordered_minus", 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g = build_graph_from_induced_factors(
        {"u.py": unseen}, [(2.5, sl)], [f], raw_out="AssertionError: order mismatch"
    )
    assert len(g.nodes) == 4  # 1 Def + 3 Use nodes!
    res_c = CodeEnergyField(g, seed=0).relax(enable_coupling=True)
    res_nc = CodeEnergyField(g, seed=0).relax(enable_coupling=False)
    assert res_c.chosen_states == (1, 1, 1, 1) and len(res_c.hunks) == 4 and res_c.syntax_valid
    assert res_nc.chosen_states != (1, 1, 1, 1)

    patched = apply_surgical_hunks(unseen, [(h.start_b, h.end_b, h.replacement) for h in res_c.hunks])
    assert patched is not None
    ns: dict = {}
    exec(compile(patched, "<unseen>", "exec"), ns)
    assert ns["keep_ordered_minus"](["q", "z", "a", "z", "b", "c", "m"], "a", "b", "c") == ["q", "z", "m"]


def test_level13_zero_shot_real_click_help_order() -> None:
    """Verify hand-written DEF_USE deleted -> machine-grown factor solves real `pallets/click` zero-shot!"""
    out = run_level13_demo()
    assert out["empty_nodes"] == 0
    assert out["probe_outcomes"]["1,0"].startswith("CRASH:")
    assert out["probe_outcomes"]["0,1"].startswith("CRASH:")
    assert out["probe_outcomes"]["1,1"] == "PASS"
    assert out["nocoupling_pub_ok"] is False
    assert out["grown_states"] == [1, 1, 1]
    assert out["grown_coupled_energy"] < 0.0
    assert out["grown_merged"] is True
    assert out["grown_heldout_ok"] is True
    assert out["grown_1minimal"] is True
