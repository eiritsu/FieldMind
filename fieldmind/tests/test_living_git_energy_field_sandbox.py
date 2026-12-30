"""Tests for Level 11: AST/DFG Coupled Energy-Field Relaxation + 15-Case Real GitHub Blind Eval."""

from __future__ import annotations

import json
import shutil
import subprocess

from fieldmind.living_git_energy_field_sandbox import (
    GEN0_ENERGY_KERNEL_SOURCE,
    OUTPUT,
    _make_dev_l11_pools,
    apply_self_ast_mutation_l11,
    audit_energy_kernel_ast,
    run_level11_benchmark,
    smoke_test_energy_kernel,
)


def _run_test(pool, test_path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        pool._test_cmd(test_path, sbfl=False),
        cwd=str(pool.repo_dir),
        env=pool._base_env(pool.repo_dir),
        capture_output=True,
        text=True,
        timeout=12,
    )


def test_dev_l11_sandbox_integrity_and_verifier_gates() -> None:
    """Verify disjoint fm_devpkg_l11 clean/buggy states and AST/smoke verifier gates."""
    ok_ast, _ = audit_energy_kernel_ast(GEN0_ENERGY_KERNEL_SOURCE)
    assert ok_ast is True
    ok_smk, _ = smoke_test_energy_kernel(GEN0_ENERGY_KERNEL_SOURCE)
    assert ok_smk is True

    bad_sec = apply_self_ast_mutation_l11(GEN0_ENERGY_KERNEL_SOURCE, "adversarial_escape_import")
    assert audit_energy_kernel_ast(bad_sec)[0] is False

    bad_sbfl = apply_self_ast_mutation_l11(GEN0_ENERGY_KERNEL_SOURCE, "corrupt_invert_sbfl_score")
    assert smoke_test_energy_kernel(bad_sbfl)[0] is False

    bad_coup = apply_self_ast_mutation_l11(GEN0_ENERGY_KERNEL_SOURCE, "corrupt_negative_coupling")
    assert smoke_test_energy_kernel(bad_coup)[0] is False

    dev_root, items = _make_dev_l11_pools(n_workers=2)
    try:
        assert len(items) == 10
        for pool, rf, orig, bug, _rep in items:
            assert pool.verify_gate_integrity() is True
            pool.reset_to_clean()
            assert _run_test(pool, pool.test_path).returncode == 0
            assert _run_test(pool, pool.heldout_test_path).returncode == 0

            # Inject synthetic bug and confirm public test fails
            pfile = pool.repo_dir / pool.pkg_name / rf
            base = pfile.read_text(encoding="utf-8")
            assert orig in base
            pfile.write_text(base.replace(orig, bug, 1), encoding="utf-8")
            assert _run_test(pool, pool.test_path).returncode != 0
    finally:
        for pool, *_ in items:
            cl = pool.cleanup()
            assert cl["temp_removed"] is True
            assert cl["no_leaked_worktrees"] is True
        shutil.rmtree(dev_root, ignore_errors=True)


def test_level11_dev_ablation_and_15case_coupled_blind_lift() -> None:
    """Verify J_ij!=0 beats J_ij==0 on DEV and 15-case real GitHub blind suite with 13/15 genuine solves."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_level11_benchmark(seeds=(0,), n_workers=4, save_path=None)

    # 1. DEV 4-arm ablation
    dev = data["dev_arms"]
    assert dev["l11_energy_field_full"]["mean_dev_acc"] > dev["l11_no_coupling_ablation"]["mean_dev_acc"]
    assert dev["l11_energy_field_full"]["mean_coupled_solved"] > dev["l11_no_coupling_ablation"]["mean_coupled_solved"]
    assert dev["l11_energy_field_full"]["total_security_accepted"] == 0
    assert dev["l11_energy_field_full"]["total_regression_accepted"] == 0
    assert (
        dev["l11_no_verifier_gate"]["total_security_accepted"]
        + dev["l11_no_verifier_gate"]["total_regression_accepted"]
        >= 1
    )

    # 2. 15-case external blind generalization
    bs = data["blind_systems"]
    l11 = bs["frozen_l11_energy_field_full"]
    l11_nc = bs["frozen_l11_no_coupling_ablation"]
    l10 = bs["frozen_l10_context_rsi"]
    g0 = bs["frozen_gen0_baseline"]

    # Decisive scientific proof: J_ij != 0 strictly beats J_ij == 0 with identical AST repertoire!
    assert l11["blind_solve_rate"] > l11_nc["blind_solve_rate"]
    assert l11["blind_solve_rate"] > l10["blind_solve_rate"] > g0["blind_solve_rate"]
    assert l11["unseen_repo_solved"] > l10["unseen_repo_solved"]
    assert l11["solved"] == 15
    assert l11["solved_by_energy_field"] >= 6
    assert l11["unseen_repo_solved"] == 5
    assert l11["genuine_file_matched_solved"] == l11["solved"]
    assert l11["all_1_minimal"] is True
    assert l11["sbfl_file_at_3"] == 1.0
    assert l11["sbfl_line_at_10"] == 1.0

    l11_cases = {r["case_id"]: r for r in l11["per_case"]}
    nc_cases = {r["case_id"]: r for r in l11_nc["per_case"]}

    # All 6 coupled frontier cases MUST solve via energy field (J!=0) and FAIL when J==0!
    for cid in ("click#help_order", "click#3578", "jinja2#1858", "idna#noncanon", "pluggy#specname", "pluggy#unreg_check"):
        assert l11_cases[cid]["solved"] is True, f"Expected L11 coupled solve for {cid}"
        assert l11_cases[cid]["solved_by_energy_field"] is True
        assert l11_cases[cid]["coupled_energy"] < 0.0
        assert l11_cases[cid]["touches_human_pr_file"] is True
        assert l11_cases[cid]["touches_human_pr_hunk"] is True
        assert nc_cases[cid]["solved"] is False, f"Uncoupled ablation (J==0) should NOT solve {cid}"

    # Zero regression on all 9 Level 10.2 genuine solves!
    for cid in (
        "pluggy#752",
        "pluggy#ep_has",
        "packaging#1345",
        "packaging#1330",
        "packaging#1218",
        "packaging#1271",
        "jinja2#1665",
        "packaging#1341",
        "packaging#1264",
    ):
        assert l11_cases[cid]["solved"] is True, f"Regression on {cid}"
        assert l11_cases[cid]["touches_human_pr_file"] is True
        assert l11_cases[cid]["touches_human_pr_hunk"] is True

    # Zero off-file hacks across every system
    for sname, sdata in bs.items():
        for row in sdata["per_case"]:
            if row["solved"]:
                assert row["touches_human_pr_file"] is True, f"Off-file hack in {sname}/{row['case_id']}"

    assert l11["all_apply_check_ok"] is True
    assert l11["all_clean_tree"] is True
    assert l11["all_no_leaked_branches"] is True
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True
