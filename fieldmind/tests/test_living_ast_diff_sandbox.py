"""Tests for template-free compositional Python AST / unified-diff synthesis sandbox."""

from __future__ import annotations

import numpy as np

from fieldmind.living_ast_diff_sandbox import (
    ASTDiffLivingAgent,
    REPO_SPECS,
    RealASTRepoSandbox,
    run_single_seed,
    synthesize_ast_patch,
)


def test_template_free_ast_diff_synthesis_cascade_revert_and_unseen_repo() -> None:
    """Confirm zero fixed templates, zero-shot generalization on unseen code, cascade, revert, and cleanup."""
    for repo_key, spec in REPO_SPECS.items():
        assert "fixed" not in spec, f"Repo {repo_key} must not contain fixed file templates"
        assert "PROBE_BITS" not in str(spec["runner"])

    # Zero-shot verification on completely unseen variable/function names
    s0 = synthesize_ast_patch("CACHE_TTL = UNKNOWN_TTL\n", 0)
    assert s0.strip() == "CACHE_TTL = 2"
    s1 = synthesize_ast_patch("MAX_MB = 'invalid_num'\ndef cfg():\n    return int(MAX_MB)\n", 1)
    assert "MAX_MB = '100'" in s1
    s2 = synthesize_ast_patch("def ratio(hits):\n    zero_cap = 0\n    return hits // zero_cap\n", 2)
    assert "zero_cap = 100" in s2
    s3 = synthesize_ast_patch("def read():\n    entry = {'ttl': 60}\n    return entry.ttl\n", 3)
    assert "entry['ttl']" in s3

    rng = np.random.default_rng(0)
    sb = RealASTRepoSandbox("A", np.array([0, 1, 0, 1], dtype=np.float64), rng, cascade=True)
    root_path = sb.root
    try:
        # Empty AST diff (`rc=3`)
        diff_empty, _, rc_empty = sb.apply_ast_diff(file_slot=1, ast_op=3)
        assert rc_empty == 3 and diff_empty == ""

        # Blocked upstream contract (`rc=2`)
        _, _, rc_blk = sb.apply_ast_diff(file_slot=3, ast_op=3)
        assert rc_blk == 2

        # Synthesize real unified_diff on config.py -> triggers real ZeroDivisionError in ledger.py!
        diff_cfg, _, rc_cfg = sb.apply_ast_diff(file_slot=1, ast_op=1)
        assert rc_cfg == 0
        assert "-RAW_TAX = 'bad_tax_rate'" in diff_cfg
        assert "+RAW_TAX = '100'" in diff_cfg
        _, err_casc, rc_casc = sb.run_tests()
        assert rc_casc == 1
        assert "ZeroDivisionError" in err_casc

        # Revert restores original broken source on disk
        sb.revert_last_patch()
        assert "RAW_TAX = 'bad_tax_rate'" in (root_path / "alpha_billing" / "config.py").read_text(encoding="utf-8")

        # Re-apply AST patches across config -> ledger -> invoice_api -> suite passes (`exit 0`)
        assert sb.apply_ast_diff(1, 1)[2] == 0
        assert sb.apply_ast_diff(2, 2)[2] == 0
        assert sb.apply_ast_diff(3, 3)[2] == 0
        _, err_ok, rc_ok = sb.run_tests()
        assert rc_ok == 0 and err_ok == ""

        # External source regression brings back real NameError traceback
        sb.inject_source_regression()
        _, err_reg, rc_reg = sb.run_tests()
        assert rc_reg == 1 and "NameError" in err_reg
    finally:
        sb.close()

    assert not root_path.exists(), "TemporaryDirectory leaked after close()"

    ag = ASTDiffLivingAgent(seed=0)
    for forbidden in ("q_table", "reward", "value_fn", "replay_buffer", "dag", "true_preconds", "optimizer", "sb"):
        assert not hasattr(ag, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_all_eight_bugs_synthesized_from_ast_with_unified_diffs() -> None:
    """Confirm all 8 bugs across Repo A & B synthesize valid unified diffs and pass CPython tests."""
    rng = np.random.default_rng(1)
    for repo in ("A", "B"):
        with RealASTRepoSandbox(repo, np.array([1, 1, 1, 1], dtype=np.float64), rng) as sb:
            inv_map = {mod: slot for slot, mod in enumerate(sb.file_map)}
            for mod_idx in range(4):
                diff_txt, err_txt, rc = sb.apply_ast_diff(inv_map[mod_idx], mod_idx)
                assert rc == 0, f"{repo} mod {mod_idx} failed: {err_txt}"
                assert diff_txt.startswith("--- a/") and "+++ b/" in diff_txt
            _, tb_after, test_rc = sb.run_tests()
            assert test_rc == 0 and tb_after == "", f"Repo {repo} failed after AST synthesis: {tb_after}"


def test_ast_diff_living_agent_beats_all_ablations() -> None:
    """2-seed check confirming living_ast_full dominates all 4 ablations with zero templates."""
    arm_cfgs = {
        "living_ast_full": dict(
            use_recency_hab=True, use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "raw_bag_no_hab": dict(
            use_recency_hab=False, use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "flat_no_pfc": dict(
            use_recency_hab=True, use_prefrontal=False, use_err_orth=True, use_adaptive=True, hill_release=True
        ),
        "hebbian_no_tag": dict(
            use_recency_hab=True, use_prefrontal=True, use_err_orth=False, use_adaptive=False, hill_release=True
        ),
        "random_agent": dict(is_random=True),
    }
    keys = ("n_slots", "a1_solve", "a1_eff", "casc_solve", "reg_solve", "shk_solve", "b_solve", "a_ret_solve")
    means = {}
    for name, cfg in arm_cfgs.items():
        rows = [run_single_seed(seed=s, **cfg) for s in (0, 1)]
        means[name] = {k: float(np.mean([r[k] for r in rows])) for k in keys}

    full = means["living_ast_full"]
    assert full["n_slots"] == 8.0
    assert full["a1_solve"] >= 0.90
    assert full["casc_solve"] >= 0.90
    assert full["reg_solve"] >= 0.90
    assert full["shk_solve"] >= 0.90
    assert full["b_solve"] >= 0.90
    assert full["a_ret_solve"] >= 0.85

    assert means["raw_bag_no_hab"]["n_slots"] <= 4.0
    assert full["a1_solve"] - means["raw_bag_no_hab"]["a1_solve"] >= 0.40
    flat = means["flat_no_pfc"]
    assert full["reg_solve"] >= flat["reg_solve"]
    assert full["b_solve"] - flat["b_solve"] >= 0.20 - 1e-9
    assert full["a1_eff"] - flat["a1_eff"] >= 0.15
    assert (
        (full["a1_solve"] + full["b_solve"] + full["a_ret_solve"])
        - (flat["a1_solve"] + flat["b_solve"] + flat["a_ret_solve"])
    ) / 3.0 >= 0.25
    assert full["shk_solve"] - means["hebbian_no_tag"]["shk_solve"] >= 0.40
    assert full["a_ret_solve"] - means["hebbian_no_tag"]["a_ret_solve"] >= 0.40
    assert full["a1_solve"] - means["random_agent"]["a1_solve"] >= 0.60
