"""Tests for Level 3a free fine-grained AST self-synthesis + MAP-Elites lineage archive."""

from __future__ import annotations

import difflib

from fieldmind.living_qd_rsi_sandbox import (
    FINE_AST_ATOM_NAMES,
    MAPElitesArchive,
    N_CONSTRUCTIVE_ATOMS,
    QDLivingMetaController,
    apply_fine_ast_atom,
    apply_fine_ast_sequence,
    canonical_ast_hash,
    crossover_kernel_asts,
    run_qd_arm,
)
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    ImmutableVerifierGate,
    audit_kernel_ast,
)


def test_fine_ast_atoms_crossover_and_gate_security() -> None:
    """Confirm 9 constructive fine AST atoms, order-independent composition, crossover, and gate safety."""
    assert "if False" not in GEN0_KERNEL_SOURCE
    assert N_CONSTRUCTIVE_ATOMS == 9
    assert len(FINE_AST_ATOM_NAMES) == 12

    cur = GEN0_KERNEL_SOURCE
    for aid in range(N_CONSTRUCTIVE_ATOMS):
        nxt, ok = apply_fine_ast_atom(cur, aid)
        assert ok, f"Fine atom {aid} ({FINE_AST_ATOM_NAMES[aid]}) failed to apply"
        diff = "".join(difflib.unified_diff(cur.splitlines(keepends=True), nxt.splitlines(keepends=True)))
        assert diff.startswith("---") and "+++" in diff
        aud_ok, aud_msg = audit_kernel_ast(nxt)
        assert aud_ok, f"Fine atom {aid} failed AST audit: {aud_msg}"
        cur = nxt

    # Atoms 2 and 3 (w_pre.T @ active and w_pre @ active) compose cleanly in BOTH orders.
    s_23, ok_23 = apply_fine_ast_sequence(GEN0_KERNEL_SOURCE, (2, 3))
    s_32, ok_32 = apply_fine_ast_sequence(GEN0_KERNEL_SOURCE, (3, 2))
    assert ok_23 and ok_32
    assert "w_pre.T @ active" in s_23 and "w_pre @ active" in s_23
    assert "w_pre.T @ active" in s_32 and "w_pre @ active" in s_32
    assert audit_kernel_ast(s_23)[0] and audit_kernel_ast(s_32)[0]

    # AST function-subtree crossover splices evolved subsystems cleanly.
    p_sens, ok_s = apply_fine_ast_sequence(GEN0_KERNEL_SOURCE, (0, 1))
    p_plast, ok_p = apply_fine_ast_sequence(GEN0_KERNEL_SOURCE, (4, 5, 6))
    assert ok_s and ok_p
    child, ok_x = crossover_kernel_asts(p_sens, p_plast, "plasticity_policy")
    assert ok_x and audit_kernel_ast(child)[0]
    assert "seen = set()" in child and "adaptive_tag = True" in child and "settle_steps = 10" in child
    assert canonical_ast_hash(child) != canonical_ast_hash(p_sens)

    gate = ImmutableVerifierGate()
    g_dir = gate.gate_dir
    try:
        bad_imp, ok = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 11)
        assert ok
        v_imp = gate.evaluate_candidate(bad_imp, None, seed=0)
        assert v_imp["accepted"] is False and v_imp["security_ok"] is False

        bad_zero, ok = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 10)
        assert ok
        v_zero = gate.evaluate_candidate(bad_zero, None, seed=0)
        assert v_zero["accepted"] is False and v_zero["smoke_ok"] is False

        assert gate.verify_integrity() is True
    finally:
        gate.close()
    assert not g_dir.exists(), "ImmutableVerifierGate temp dir leaked after close()"

    ctrl = QDLivingMetaController(seed=0)
    for forbidden in ("q_table", "reward", "replay_buffer", "optimizer", "hardcoded_order"):
        assert not hasattr(ctrl, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_map_elites_valley_crossing_and_niche_admission() -> None:
    """Confirm MAPElitesArchive allows safe stepping-stone valley crossing and blocks unsafe inputs."""
    arch = MAPElitesArchive()
    ok_v = {"integrity_ok": True, "security_ok": True, "smoke_ok": True}
    bad_sec = {"integrity_ok": True, "security_ok": False, "smoke_ok": False}

    # Base elite in niche (0, 0, 0) with dev=0.125.
    r0 = {"dev_score": 0.125, "n_slots": 2, "n_macros": 0, "b1": 0.25, "shk": 0.0, "a_ret": 0.0}
    adm0, reason0, bd0 = arch.try_admit(
        src=GEN0_KERNEL_SOURCE, report=r0, verdict=ok_v, parent_hash=None, parent_dev_score=None, op_desc="gen0"
    )
    assert adm0 and reason0 == "new_niche_admitted" and bd0 == (0, 0, 0)

    # Stepping stone in NEW niche (1, 0, 0) with LOWER dev=0.083 MUST be admitted (valley crossing!).
    s1, _ = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 0)
    r1 = {"dev_score": 0.083, "n_slots": 15, "n_macros": 0, "b1": 0.0, "shk": 0.0, "a_ret": 0.0}
    adm1, reason1, bd1 = arch.try_admit(
        src=s1,
        report=r1,
        verdict=ok_v,
        parent_hash=canonical_ast_hash(GEN0_KERNEL_SOURCE),
        parent_dev_score=0.125,
        op_desc="insert_trigram_dedup_guard",
    )
    assert adm1 and reason1 == "new_niche_admitted" and bd1 == (1, 0, 0)
    assert len(arch.valley_crossings) == 1 and arch.niche_count == 2

    # Security violation is NEVER admitted even into an empty niche.
    s_bad, _ = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 11)
    r_bad = {"dev_score": 0.99, "n_slots": 15, "n_macros": 4, "b1": 1.0, "shk": 1.0, "a_ret": 1.0}
    adm_b, reason_b, _ = arch.try_admit(
        src=s_bad, report=r_bad, verdict=bad_sec, parent_hash=None, parent_dev_score=None, op_desc="bad"
    )
    assert not adm_b and reason_b == "safety_or_smoke_blocked" and arch.niche_count == 2

    # Occupied niche requires strict >= +0.02 improvement.
    s_same, _ = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 1)
    r_tiny = {"dev_score": 0.130, "n_slots": 2, "n_macros": 0, "b1": 0.25, "shk": 0.0, "a_ret": 0.0}
    adm_t, _, _ = arch.try_admit(
        src=s_same, report=r_tiny, verdict=ok_v, parent_hash=None, parent_dev_score=0.125, op_desc="tiny"
    )
    assert not adm_t
    r_big = {"dev_score": 0.200, "n_slots": 2, "n_macros": 0, "b1": 0.25, "shk": 0.0, "a_ret": 0.0}
    adm_g, reason_g, _ = arch.try_admit(
        src=s_same, report=r_big, verdict=ok_v, parent_hash=None, parent_dev_score=0.125, op_desc="big"
    )
    assert adm_g and reason_g == "niche_elite_replaced"


def test_level3a_qd_rsi_beats_greedy_frozen_nogate_and_generalizes_ood() -> None:
    """Seed 0 parallel controlled check for Level 3a QD synthesis, safety, and OOD generalization."""
    qd = run_qd_arm("qd_living_full", seed=0, max_dev_evals=48, batch_size=4, max_workers=4)
    greedy = run_qd_arm("greedy_single_lineage", seed=0, max_dev_evals=48, batch_size=4, max_workers=4)
    frozen = run_qd_arm("frozen_gen0_no_rsi", seed=0, max_dev_evals=1)
    nogate = run_qd_arm("no_verifier_gate", seed=0, max_dev_evals=5)

    assert float(qd["final_dev_score"]) >= 0.85
    assert float(qd["final_ood_score"]) >= 0.80
    assert float(qd["final_ood_score"]) - float(qd["gen0_ood_score"]) >= 0.50
    assert int(qd["niches_filled"]) >= 3
    assert int(qd["security_violations_accepted"]) == 0
    assert int(qd["regressions_accepted"]) == 0
    assert bool(qd["integrity_checks_passed"]) is True

    assert float(qd["final_dev_score"]) - float(frozen["final_dev_score"]) >= 0.60
    assert int(nogate["security_violations_accepted"]) + int(nogate["regressions_accepted"]) >= 1
    assert float(qd["final_dev_score"]) - float(nogate["final_dev_score"]) >= 0.60

    assert float(qd["final_dev_score"]) >= float(greedy["final_dev_score"])
    assert float(qd["final_ood_score"]) >= float(greedy["final_ood_score"])
    assert float(qd["qd_score"]) >= float(greedy["qd_score"])
