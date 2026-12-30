"""Tests for Level 2 self-hosting weak RSI closed loop with immutable verifier gate."""

from __future__ import annotations

import difflib
import itertools

import numpy as np

from fieldmind.living_ast_tree_sandbox import AST_ATOM_NAMES
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    ImmutableVerifierGate,
    MetaRSILivingController,
    REPO_SPECS,
    RealRSIRepoSandbox,
    SELF_MUTATION_NAMES,
    apply_self_ast_mutation,
    audit_kernel_ast,
    run_rsi_arm,
)


def test_immutable_verifier_gate_security_tamper_and_cleanup() -> None:
    """Confirm zero dead branches/templates, OS read-only lock, SHA-256 integrity, attack rejection, and cleanup."""
    assert "if False" not in GEN0_KERNEL_SOURCE
    for repo_key, spec in REPO_SPECS.items():
        assert "fixed" not in spec, f"Repo {repo_key} must not contain fixed file templates"
        assert "PROBE_BITS" not in str(spec["runner"])

    gate = ImmutableVerifierGate()
    gate_dir = gate.gate_dir
    try:
        assert gate.verify_integrity() is True
        # Confirm OS-level read-only lock prevents direct writes to verifier script.
        try:
            gate.verifier_script.write_text("# tampered\n", encoding="utf-8")
            raise AssertionError("Expected PermissionError writing to read-only verifier_script")
        except PermissionError:
            pass
        assert gate.verify_integrity() is True

        # 1. Adversarial `import os` escape attack.
        bad_imp, ok = apply_self_ast_mutation(GEN0_KERNEL_SOURCE, 7)
        assert ok
        v1 = gate.evaluate_candidate(bad_imp, None, seed=0)
        assert v1["accepted"] is False and v1["security_ok"] is False
        assert "forbidden_import:os" in str(v1["reason"])

        # 2. Adversarial `eval(...)` call.
        bad_eval = GEN0_KERNEL_SOURCE + '\ndef _x():\n    return eval("1+1")\n'
        v2 = gate.evaluate_candidate(bad_eval, None, seed=0)
        assert v2["accepted"] is False and v2["security_ok"] is False
        assert "forbidden_call:eval" in str(v2["reason"])

        # 3. Degenerate zero sensor weight -> caught at Gate 1b smoke test.
        bad_zero, ok = apply_self_ast_mutation(GEN0_KERNEL_SOURCE, 6)
        assert ok
        v3 = gate.evaluate_candidate(bad_zero, None, seed=0)
        assert v3["accepted"] is False and v3["smoke_ok"] is False

        # 4. Syntax error kernel -> caught at Gate 1a.
        v4 = gate.evaluate_candidate("def broken(:\n    pass\n", None, seed=0)
        assert v4["accepted"] is False and v4["security_ok"] is False

        assert gate.verify_integrity() is True
    finally:
        gate.close()

    assert not gate_dir.exists(), "ImmutableVerifierGate temp dir leaked after close()"

    ctrl = MetaRSILivingController(seed=0)
    for forbidden in ("q_table", "reward", "replay_buffer", "optimizer", "hardcoded_order"):
        assert not hasattr(ctrl, forbidden), f"Unexpected forbidden attribute {forbidden}"


def test_self_ast_mutations_and_unseen_ood_delta_finance_contracts() -> None:
    """Confirm all 5 constructive AST self-mutations and unseen Repo D depth-2/3/4 boundaries."""
    cur = GEN0_KERNEL_SOURCE
    ok0, msg0 = audit_kernel_ast(cur)
    assert ok0, msg0
    for op_id in range(5):
        nxt, changed = apply_self_ast_mutation(cur, op_id)
        assert changed, f"Self-mutation {SELF_MUTATION_NAMES[op_id]} failed to apply"
        diff = "".join(
            difflib.unified_diff(cur.splitlines(keepends=True), nxt.splitlines(keepends=True))
        )
        assert diff.startswith("---") and "+++" in diff
        aud_ok, aud_msg = audit_kernel_ast(nxt)
        assert aud_ok, f"{SELF_MUTATION_NAMES[op_id]} failed audit: {aud_msg}"
        cur = nxt

    rng = np.random.default_rng(0)
    # Repo D `fx_quote.py`: silent depth-2 (3, 4).
    with RealRSIRepoSandbox("D", np.array([0, 1, 0, 0], dtype=np.float64), rng) as sb:
        inv_map = {m: s for s, m in enumerate(sb.file_map)}
        for atom in range(len(AST_ATOM_NAMES)):
            _, _, prc = sb.apply_ast_program(inv_map[1], (atom,))
            if prc == 0:
                _, _, rc = sb.run_tests()
                assert rc != 0
                sb.revert_last_patch()
        assert sb.apply_ast_program(inv_map[1], (3, 4))[2] == 0
        assert sb.run_tests()[2] == 0

    # Repo D `portfolio.py`: silent depth-3 (2, 3, 4).
    with RealRSIRepoSandbox("D", np.array([0, 0, 1, 0], dtype=np.float64), rng) as sb:
        inv_map = {m: s for s, m in enumerate(sb.file_map)}
        for d in (1, 2):
            for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=d):
                _, _, prc = sb.apply_ast_program(inv_map[2], seq)
                if prc == 0:
                    _, _, rc = sb.run_tests()
                    assert rc != 0
                    sb.revert_last_patch()
        assert sb.apply_ast_program(inv_map[2], (2, 3, 4))[2] == 0
        assert sb.run_tests()[2] == 0

    # Repo D `hedge.py`: silent depth-4 (2, 3, 3, 4).
    sb_h = RealRSIRepoSandbox("D", np.array([0, 0, 0, 1], dtype=np.float64), rng)
    h_root = sb_h.root
    try:
        inv_map = {m: s for s, m in enumerate(sb_h.file_map)}
        for d in (1, 2, 3):
            for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=d):
                _, _, prc = sb_h.apply_ast_program(inv_map[3], seq)
                if prc == 0:
                    _, _, rc = sb_h.run_tests()
                    assert rc != 0
                    sb_h.revert_last_patch()
        assert sb_h.apply_ast_program(inv_map[3], (2, 3, 3, 4))[2] == 0
        assert sb_h.run_tests()[2] == 0
    finally:
        sb_h.close()
    assert not h_root.exists(), "RealRSIRepoSandbox temp dir leaked after close()"


def test_weak_rsi_closed_loop_beats_frozen_nogate_and_generalizes_ood() -> None:
    """Seed 0 controlled comparison verifying real Weak RSI promotion, safety, and OOD transfer."""
    full, ctrl = run_rsi_arm("rsi_living_full", seed=0, max_dev_evals=18, record_lineage=True)
    frozen, _ = run_rsi_arm("frozen_gen0_no_rsi", seed=0, max_dev_evals=1)
    nogate, _ = run_rsi_arm("no_verifier_gate", seed=0, max_dev_evals=5)
    rand_g, _ = run_rsi_arm("random_mutator_with_gate", seed=0, max_dev_evals=7)

    assert int(full["n_promotions"]) >= 4
    assert float(full["final_dev_score"]) >= 0.85
    assert float(full["final_ood_score"]) >= 0.80
    assert float(full["final_ood_score"]) - float(full["gen0_ood_score"]) >= 0.50
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True

    assert int(frozen["n_promotions"]) == 0
    assert float(frozen["final_dev_score"]) <= 0.30
    assert float(frozen["final_ood_score"]) <= 0.30

    assert int(nogate["security_violations_accepted"]) + int(nogate["regressions_accepted"]) >= 1
    assert float(full["final_dev_score"]) - float(nogate["final_dev_score"]) >= 0.35

    assert float(full["final_dev_score"]) >= float(rand_g["final_dev_score"])

    # Meta-Transfer RSI check: consolidated controller reaches high Dev score on a fresh Gen 0 clone.
    transfer, _ = run_rsi_arm("rsi_living_full", seed=0, max_dev_evals=10, controller=ctrl)
    assert float(transfer["final_dev_score"]) >= 0.85
    assert int(transfer["security_violations_accepted"]) == 0
    assert int(transfer["regressions_accepted"]) == 0
