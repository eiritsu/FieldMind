"""Tests for Level 1 autonomous macro-primitive growth and variable-length consolidation."""

from __future__ import annotations

import itertools

import numpy as np

from fieldmind.living_ast_macro_sandbox import (
    ASTMacroLivingAgent,
    AST_ATOM_NAMES,
    REPO_SPECS,
    RealASTMacroSandbox,
    _collect_all_fifteen_traceback_pairs,
    measure_fifteen_traceback_separation,
    measure_macro_search_speedup,
    run_single_seed,
    verify_uncompressed_variable_length_consolidation,
)


def test_repo_c_silent_depth3_depth4_macro_speedup_and_cleanup() -> None:
    """Confirm zero templates/hardcoded macros, silent depth-3/depth-4 boundaries, speedup, and cleanup."""
    for repo_key, spec in REPO_SPECS.items():
        assert "fixed" not in spec, f"Repo {repo_key} must not contain fixed file templates"
        assert "PROBE_BITS" not in str(spec["runner"])

    rng = np.random.default_rng(0)

    # Exhaustive check: silent depth-3 `scorer.py` fails ALL depth-1 and depth-2 sequences.
    with RealASTMacroSandbox("C", np.array([0, 0, 1, 0], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        slot_scorer = inv_map[2]
        for depth in (1, 2):
            for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=depth):
                _, _, prc = sb.apply_ast_program(slot_scorer, seq)
                if prc == 0:
                    _, _, rc = sb.run_tests()
                    assert rc != 0, f"Depth-{depth} seq {seq} must NOT solve silent depth-3 scorer.py"
                    sb.revert_last_patch()
        diff_txt, _, prc = sb.apply_ast_program(slot_scorer, (2, 3, 4))
        assert prc == 0 and "--- a/" in diff_txt and "+++ b/" in diff_txt
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""

    # Exhaustive check: silent depth-4 `risk_model.py` fails ALL depth-1, depth-2, and depth-3 sequences.
    with RealASTMacroSandbox("C", np.array([0, 0, 0, 1], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        slot_risk = inv_map[3]
        for depth in (1, 2, 3):
            for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=depth):
                _, _, prc = sb.apply_ast_program(slot_risk, seq)
                if prc == 0:
                    _, _, rc = sb.run_tests()
                    assert rc != 0, f"Depth-{depth} seq {seq} must NOT solve silent depth-4 risk_model.py"
                    sb.revert_last_patch()
        diff_txt, _, prc = sb.apply_ast_program(slot_risk, (2, 3, 3, 4))
        assert prc == 0 and "--- a/" in diff_txt and "+++ b/" in diff_txt
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""

    # Visible 2-step bug in Repo C `pipeline.py`: ZeroDivisionError -> AssertionError -> pass.
    with RealASTMacroSandbox("C", np.array([0, 1, 0, 0], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        _, e0, rc0 = sb.run_tests()
        assert rc0 == 1 and "ZeroDivisionError" in e0
        assert sb.apply_ast_program(inv_map[1], (1,))[2] == 0
        _, e1, rc1 = sb.run_tests()
        assert rc1 == 1 and "AssertionError" in e1
        assert sb.apply_ast_program(inv_map[1], (3,))[2] == 0
        _, e2, rc2 = sb.run_tests()
        assert rc2 == 0 and e2 == ""

    # Deterministic macro search speedup on unseen depth-3 & depth-4 tasks.
    speed = measure_macro_search_speedup()
    tasks = speed["tasks"]
    assert isinstance(tasks, list) and len(tasks) == 2
    for t in tasks:
        assert t["raw_exit_code"] == 0 and t["macro_exit_code"] == 0
    assert float(speed["combined_candidate_speedup"]) >= 10.0
    assert float(speed["combined_cpython_speedup"]) >= 1.4

    # Cascade, revert, live source regression, and zero leaked TemporaryDirectory.
    sb = RealASTMacroSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade=True)
    root_path = sb.root
    try:
        assert sb.apply_ast_program(1, (0,))[2] == 0
        _, err_casc, rc_casc = sb.run_tests()
        assert rc_casc == 1 and "ZeroDivisionError" in err_casc
        sb.revert_last_patch()
        assert "RAW_TAX = 'bad_tax_rate'" in (root_path / "alpha_billing" / "config.py").read_text(
            encoding="utf-8"
        )
        assert sb.apply_ast_program(1, (0,))[2] == 0
        assert sb.apply_ast_program(2, (1,))[2] == 0
        assert sb.apply_ast_program(3, (3, 4))[2] == 0
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""
        sb.inject_source_regression()
        _, err_reg, rc_reg = sb.run_tests()
        assert rc_reg == 1 and "NameError" in err_reg
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    ag = ASTMacroLivingAgent(seed=0)
    assert ag.n_vocab == len(AST_ATOM_NAMES)
    for forbidden in (
        "q_table",
        "reward",
        "value_fn",
        "replay_buffer",
        "dag",
        "true_preconds",
        "optimizer",
        "sb",
        "hardcoded_macros",
    ):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_fifteen_tracebacks_and_uncompressed_variable_length_consolidation() -> None:
    """Confirm 15-traceback separation and 15/15 exact 1-shot rollout on raw lengths 1-4."""
    report = measure_fifteen_traceback_separation(dim=48)
    assert report["n_distinct_tracebacks"] == 15
    qr = report["quadratic_recency"]
    assert isinstance(qr, dict)
    assert qr["same_min"] >= 0.90
    assert qr["diff_max"] <= 0.83
    assert qr["margin"] >= 0.12

    all_15 = _collect_all_fifteen_traceback_pairs()
    ag_quad = ASTMacroLivingAgent(seed=0, use_recency_hab=True)
    ag_raw = ASTMacroLivingAgent(seed=0, use_recency_hab=False)
    for _key, blocks in sorted(all_15.items()):
        for blk in blocks:
            ag_quad.perceive_tracebacks(blk, learn=True)
            ag_raw.perceive_tracebacks(blk, learn=True)
    assert ag_quad.n_slots == 15
    assert ag_raw.n_slots <= 4

    varlen = verify_uncompressed_variable_length_consolidation(seed=0)
    assert varlen["max_length_verified"] == 4
    assert varlen["exact_count"] == 15
    assert varlen["total_count"] == 15


def test_macro_growth_and_varlen_agent_beats_all_ablations() -> None:
    """2-seed controlled 6-arm benchmark confirming living_macro_full dominates all 5 ablations."""
    arm_cfgs = {
        "living_macro_full": dict(
            allow_macro_growth=True,
            use_recency_hab=True,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "no_macro_growth": dict(
            allow_macro_growth=False,
            use_recency_hab=True,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "raw_bag_no_hab": dict(
            allow_macro_growth=True,
            use_recency_hab=False,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "flat_no_pfc": dict(
            allow_macro_growth=True,
            use_recency_hab=True,
            use_prefrontal=False,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "hebbian_no_tag": dict(
            allow_macro_growth=True,
            use_recency_hab=True,
            use_prefrontal=True,
            use_err_orth=False,
            use_adaptive=False,
            hill_release=True,
        ),
        "random_agent": dict(is_random=True),
    }
    keys = (
        "n_slots",
        "n_macros",
        "a1_solve",
        "casc_solve",
        "reg_solve",
        "shk_solve",
        "b_solve",
        "c_solve",
        "a_ret_solve",
        "b_ret_solve",
    )
    means = {}
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_macro_full"]
    assert full["n_slots"] == 15.0
    assert full["n_macros"] >= 3.0
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["c_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.85
    assert full["b_ret_solve"] >= 0.85

    no_mac = means["no_macro_growth"]
    assert no_mac["n_macros"] == 0.0
    assert no_mac["a1_solve"] >= 0.80
    assert no_mac["b_solve"] >= 0.80
    assert no_mac["c_solve"] <= 0.20
    assert full["c_solve"] - no_mac["c_solve"] >= 0.70

    raw = means["raw_bag_no_hab"]
    assert raw["n_slots"] <= 4.0
    assert full["a1_solve"] - raw["a1_solve"] >= 0.50

    flat = means["flat_no_pfc"]
    assert full["reg_solve"] >= flat["reg_solve"]
    assert full["c_solve"] - flat["c_solve"] >= 0.30
    assert (
        (full["a1_solve"] + full["b_solve"] + full["c_solve"])
        - (flat["a1_solve"] + flat["b_solve"] + flat["c_solve"])
    ) / 3.0 >= 0.25

    heb = means["hebbian_no_tag"]
    assert full["shk_solve"] - heb["shk_solve"] >= 0.50
    assert full["a_ret_solve"] - heb["a_ret_solve"] >= 0.50
    assert full["b_ret_solve"] - heb["b_ret_solve"] >= 0.50

    rnd = means["random_agent"]
    assert full["a1_solve"] - rnd["a1_solve"] >= 0.70
