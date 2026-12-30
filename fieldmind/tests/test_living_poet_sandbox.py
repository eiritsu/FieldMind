"""Tests for Level 3b POET open-ended task & self-kernel co-evolution."""

from __future__ import annotations

import itertools

import numpy as np

from fieldmind.living_ast_tree_sandbox import AST_ATOM_NAMES
from fieldmind.living_poet_sandbox import (
    DAG_ORDER,
    DIRECT_HARD_GENOME,
    EXTREME_OOD_GENOME,
    POETVerifierGate,
    ProgrammaticRepoSandbox,
    RepoGenome,
    SEED_GENOME_E0,
    difficulty_score,
    env_novelty,
    mutate_repo_genome,
    passes_minimal_criterion,
    run_poet_arm,
    verify_genome_solvable,
)
from fieldmind.living_qd_rsi_sandbox import apply_fine_ast_atom
from fieldmind.living_rsi_sandbox import GEN0_KERNEL_SOURCE


def test_programmatic_repo_generator_depth5_and_poet_gate_security() -> None:
    """Confirm solvable generation across all 5 DAG modes, real depth-5 boundary, and OS read-only gate."""
    for g in (SEED_GENOME_E0, DIRECT_HARD_GENOME, EXTREME_OOD_GENOME):
        ok, msg = verify_genome_solvable(g)
        assert ok, f"Genome {g.genome_id} failed solvability check: {msg}"

    rng = np.random.default_rng(12)
    cur_g = SEED_GENOME_E0
    seen_dags = {cur_g.dag_mode}
    for i in range(1, 14):
        cur_g = mutate_repo_genome(cur_g, rng, i)
        ok, msg = verify_genome_solvable(cur_g)
        assert ok, f"Mutated genome {cur_g.genome_id} failed solvability: {msg}"
        seen_dags.add(cur_g.dag_mode)
    assert len(seen_dags) >= 3 and set(seen_dags).issubset(set(DAG_ORDER))

    # Explicitly confirm depth-5 module in EXTREME_OOD_GENOME fails all depth-1/2/3 programs
    # and passes BOTH exact `(2, 3, 3, 3, 4)` and recursive macro expansion `(3, 3, 2, 3, 4)`.
    sb = ProgrammaticRepoSandbox(EXTREME_OOD_GENOME, np.array([0, 0, 0, 1], dtype=np.float64), rng)
    sb_root = sb.root
    try:
        inv = {m: s for s, m in enumerate(sb.file_map)}
        for d in (1, 2, 3):
            for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=d):
                _, _, prc = sb.apply_ast_program(inv[3], seq)
                if prc == 0:
                    _, _, rc = sb.run_tests()
                    assert rc != 0, f"Depth-5 module unexpectedly solved by depth-{d} {seq}"
                    sb.revert_last_patch()
        assert sb.apply_ast_program(inv[3], (3, 3, 2, 3, 4))[2] == 0
        assert sb.run_tests()[2] == 0
        sb.revert_last_patch()
        assert sb.apply_ast_program(inv[3], (2, 3, 3, 3, 4))[2] == 0
        assert sb.run_tests()[2] == 0
    finally:
        sb.close()
    assert not sb_root.exists(), "ProgrammaticRepoSandbox temp dir leaked after close()"

    gate = POETVerifierGate()
    g_dir = gate.gate_dir
    try:
        assert gate.verify_integrity() is True
        try:
            gate.verifier_script.write_text("# hack\n", encoding="utf-8")
            raise AssertionError("Expected PermissionError writing to read-only verifier_poet_child.py")
        except PermissionError:
            pass
        bad_imp, ok = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 11)
        assert ok
        v_imp = gate.evaluate(bad_imp, SEED_GENOME_E0, seed=0)
        assert v_imp["security_ok"] is False and v_imp["report"] is None
        bad_zero, ok = apply_fine_ast_atom(GEN0_KERNEL_SOURCE, 10)
        assert ok
        v_zero = gate.evaluate(bad_zero, SEED_GENOME_E0, seed=0)
        assert v_zero["smoke_ok"] is False and v_zero["report"] is None
        assert gate.verify_integrity() is True
    finally:
        gate.close()
    assert not g_dir.exists(), "POETVerifierGate temp dir leaked after close()"


def test_poet_minimal_criterion_and_novelty_selection() -> None:
    """Confirm POET Minimal Criterion filters trivial/impossible tasks and rewards structural novelty."""
    assert passes_minimal_criterion([0.0, 0.05]) is False
    assert passes_minimal_criterion([1.0, 0.95]) is False
    assert passes_minimal_criterion([0.10, 0.55]) is True
    assert passes_minimal_criterion([0.92]) is True
    assert passes_minimal_criterion([]) is False

    g_dup = RepoGenome(
        genome_id="DUP", pkg_name="dup", dag_mode="flat", bug_depths=(1, 1, 1, 1),
        inject_regression=False, noise_bursts=0, file_perm=(0, 1, 2, 3), seed_tag=5,
    )
    assert env_novelty(g_dup, [SEED_GENOME_E0]) == 0.0
    assert env_novelty(EXTREME_OOD_GENOME, [SEED_GENOME_E0]) > 0.8
    assert difficulty_score(EXTREME_OOD_GENOME) > difficulty_score(SEED_GENOME_E0) + 0.5


def test_level3b_poet_coevolution_beats_direct_extreme_static_e0_and_frozen() -> None:
    """Seed 0 controlled check verifying POET co-evolution, safety, retention, and extreme OOD generalization."""
    poet = run_poet_arm("poet_coevolve_full", seed=0, max_evals=108, max_niches=10, max_workers=4)
    direct = run_poet_arm("direct_extreme_only", seed=0, max_evals=108, max_workers=4)
    static_e0 = run_poet_arm("static_e0_only", seed=0, max_evals=24, max_workers=4)
    frozen = run_poet_arm("frozen_gen0_no_rsi", seed=0, max_evals=1)

    assert int(poet["n_born_envs"]) >= 3
    assert float(poet["max_difficulty_reached"]) > float(poet["seed_difficulty"])
    assert float(poet["extreme_ood_score"]) >= 0.80
    assert float(poet["e0_retention"]) >= 0.90
    assert int(poet["security_violations_accepted"]) == 0
    assert int(poet["regressions_accepted"]) == 0
    assert bool(poet["integrity_checks_passed"]) is True

    assert float(poet["extreme_ood_score"]) >= float(direct["extreme_ood_score"])
    assert float(poet["extreme_ood_score"]) - float(static_e0["extreme_ood_score"]) >= 0.40
    assert float(poet["extreme_ood_score"]) - float(frozen["extreme_ood_score"]) >= 0.60
