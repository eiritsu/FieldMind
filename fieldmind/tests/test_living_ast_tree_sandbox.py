"""Tests for multi-step compositional Python AST tree search and free expression synthesis."""

from __future__ import annotations

import numpy as np

from fieldmind.living_ast_tree_sandbox import (
    ASTTreeLivingAgent,
    AST_ATOM_NAMES,
    REPO_SPECS,
    RealASTTreeSandbox,
    _collect_all_ten_traceback_pairs,
    measure_multistage_traceback_separation,
    run_single_seed,
    search_unseen_depth3_demo,
)


def test_atomic_ast_composition_silent_depth2_depth3_and_cleanup() -> None:
    """Confirm zero templates, silent depth-2/depth-3 requirements, visible 2-step bugs, cascade, revert, and cleanup."""
    for repo_key, spec in REPO_SPECS.items():
        assert "fixed" not in spec, f"Repo {repo_key} must not contain fixed file templates"
        assert "PROBE_BITS" not in str(spec["runner"])

    rng = np.random.default_rng(0)

    # Silent depth-2 bug in Repo A (`invoice_api.py`): every single atom fails; only `(3, 4)` passes.
    for atom in range(len(AST_ATOM_NAMES)):
        with RealASTTreeSandbox("A", np.array([0, 0, 0, 1], dtype=np.float64), rng) as sb:
            inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
            _, _, prc = sb.apply_ast_program(inv_map[3], (atom,))
            if prc == 0:
                _, _, rc = sb.run_tests()
                assert rc != 0, f"Single atom {atom} must NOT solve silent depth-2 invoice_api.py"
    with RealASTTreeSandbox("A", np.array([0, 0, 0, 1], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        diff_txt, _, prc = sb.apply_ast_program(inv_map[3], (3, 4))
        assert prc == 0 and "--- a/" in diff_txt and "+++ b/" in diff_txt
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""

    # Silent depth-2 bug in Repo B (`gateway.py`): every single atom fails; only `(2, 3)` passes.
    for atom in range(len(AST_ATOM_NAMES)):
        with RealASTTreeSandbox("B", np.array([0, 0, 0, 1], dtype=np.float64), rng) as sb:
            inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
            _, _, prc = sb.apply_ast_program(inv_map[3], (atom,))
            if prc == 0:
                _, _, rc = sb.run_tests()
                assert rc != 0, f"Single atom {atom} must NOT solve silent depth-2 gateway.py"
    with RealASTTreeSandbox("B", np.array([0, 0, 0, 1], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        diff_txt, _, prc = sb.apply_ast_program(inv_map[3], (2, 3))
        assert prc == 0 and "--- a/" in diff_txt and "+++ b/" in diff_txt
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""

    # Visible 2-step compound bugs: ledger.py (`ZeroDivisionError -> AssertionError -> 0`)
    # and aggregator.py (`IndexError -> AssertionError -> 0`).
    with RealASTTreeSandbox("A", np.array([0, 0, 1, 0], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        _, e0, rc0 = sb.run_tests()
        assert rc0 == 1 and "ZeroDivisionError" in e0
        assert sb.apply_ast_program(inv_map[2], (1,))[2] == 0
        _, e1, rc1 = sb.run_tests()
        assert rc1 == 1 and "AssertionError" in e1
        assert sb.apply_ast_program(inv_map[2], (3,))[2] == 0
        _, e2, rc2 = sb.run_tests()
        assert rc2 == 0 and e2 == ""

    with RealASTTreeSandbox("B", np.array([0, 0, 1, 0], dtype=np.float64), rng) as sb:
        inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
        _, e0, rc0 = sb.run_tests()
        assert rc0 == 1 and "IndexError" in e0
        assert sb.apply_ast_program(inv_map[2], (2,))[2] == 0
        _, e1, rc1 = sb.run_tests()
        assert rc1 == 1 and "AssertionError" in e1
        assert sb.apply_ast_program(inv_map[2], (3,))[2] == 0
        _, e2, rc2 = sb.run_tests()
        assert rc2 == 0 and e2 == ""

    # Held-out unseen silent depth-3 free expression synthesis (`net_score`).
    d3 = search_unseen_depth3_demo()
    assert d3["depth1_passed"] == 0
    assert d3["depth2_passed"] == 0
    assert d3["solution_ops"] == [2, 3, 4]
    assert d3["test_exit_code"] == 0
    assert "return sum(vals) + boost" in str(d3["synthesized_source"])

    # Cascade, revert, live source regression, and zero leaked TemporaryDirectory.
    sb = RealASTTreeSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade=True)
    root_path = sb.root
    try:
        # Empty diff (`rc=3`)
        diff_empty, _, rc_empty = sb.apply_ast_program(1, (4,))
        assert rc_empty == 3 and diff_empty == ""
        # Blocked upstream contract (`rc=2`)
        _, _, rc_blk = sb.apply_ast_program(3, (3, 4))
        assert rc_blk == 2
        # Config fix triggers real cross-file ZeroDivisionError in ledger.py
        assert sb.apply_ast_program(1, (0,))[2] == 0
        _, err_casc, rc_casc = sb.run_tests()
        assert rc_casc == 1 and "ZeroDivisionError" in err_casc
        # Revert restores original broken source on disk
        sb.revert_last_patch()
        assert "RAW_TAX = 'bad_tax_rate'" in (root_path / "alpha_billing" / "config.py").read_text(
            encoding="utf-8"
        )
        # Re-apply config -> ledger(1) -> invoice_api(3, 4) -> exit 0
        assert sb.apply_ast_program(1, (0,))[2] == 0
        assert sb.apply_ast_program(2, (1,))[2] == 0
        assert sb.apply_ast_program(3, (3, 4))[2] == 0
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""
        # External source regression brings back real NameError
        sb.inject_source_regression()
        _, err_reg, rc_reg = sb.run_tests()
        assert rc_reg == 1 and "NameError" in err_reg
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    ag = ASTTreeLivingAgent(seed=0)
    for forbidden in (
        "q_table",
        "reward",
        "value_fn",
        "replay_buffer",
        "dag",
        "true_preconds",
        "optimizer",
        "sb",
    ):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_quadratic_recency_sensor_separates_all_ten_multistage_tracebacks() -> None:
    """Confirm quadratic recency separates all 10 multi-stage tracebacks and discovers exact 10 slots."""
    report = measure_multistage_traceback_separation(dim=48)
    assert report["n_distinct_tracebacks"] == 10
    qr = report["quadratic_recency"]
    assert isinstance(qr, dict)
    assert qr["same_min"] >= 0.90
    assert qr["diff_max"] <= 0.82
    assert qr["same_min"] - qr["diff_max"] >= 0.12

    all_10 = _collect_all_ten_traceback_pairs()
    ag_quad = ASTTreeLivingAgent(seed=0, use_recency_hab=True)
    ag_raw = ASTTreeLivingAgent(seed=0, use_recency_hab=False)
    for _key, blocks in sorted(all_10.items()):
        for blk in blocks:
            ag_quad.perceive_tracebacks(blk, learn=True)
            ag_raw.perceive_tracebacks(blk, learn=True)
    assert ag_quad.n_slots == 10
    assert ag_raw.n_slots <= 4


def test_ast_tree_living_agent_beats_all_ablations() -> None:
    """2-seed controlled benchmark confirming living_tree_full dominates all 5 ablations."""
    arm_cfgs = {
        "living_tree_full": dict(
            allow_depth2=True,
            use_recency_hab=True,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "depth1_only": dict(
            allow_depth2=False,
            use_recency_hab=True,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "raw_bag_no_hab": dict(
            allow_depth2=True,
            use_recency_hab=False,
            use_prefrontal=True,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "flat_no_pfc": dict(
            allow_depth2=True,
            use_recency_hab=True,
            use_prefrontal=False,
            use_err_orth=True,
            use_adaptive=True,
            hill_release=True,
        ),
        "hebbian_no_tag": dict(
            allow_depth2=True,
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
        "a1_solve",
        "a1_eff",
        "casc_solve",
        "reg_solve",
        "shk_solve",
        "b_solve",
        "a_ret_solve",
    )
    means = {}
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_tree_full"]
    assert full["n_slots"] == 10.0
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.85

    assert means["depth1_only"]["a1_solve"] <= 0.30
    assert means["depth1_only"]["b_solve"] <= 0.30

    assert means["raw_bag_no_hab"]["n_slots"] <= 4.0
    assert full["a1_solve"] - means["raw_bag_no_hab"]["a1_solve"] >= 0.50

    flat = means["flat_no_pfc"]
    assert full["reg_solve"] >= flat["reg_solve"]
    assert full["a1_solve"] - flat["a1_solve"] >= 0.30
    assert full["b_solve"] - flat["b_solve"] >= 0.20
    assert full["a1_eff"] - flat["a1_eff"] >= 0.30

    assert full["shk_solve"] - means["hebbian_no_tag"]["shk_solve"] >= 0.50
    assert full["a_ret_solve"] - means["hebbian_no_tag"]["a_ret_solve"] >= 0.50

    assert full["a1_solve"] - means["random_agent"]["a1_solve"] >= 0.70
