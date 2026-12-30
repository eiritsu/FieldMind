"""Tests for real open-source PyPI packages (`iniconfig`, `idna`, `packaging`) + OS read-only `pytest` gate."""

from __future__ import annotations

import concurrent.futures

import numpy as np

from fieldmind.living_oss_pytest_sandbox import (
    ImmutableOSSPytestGate,
    OSS_AST_ATOM_NAMES,
    OSS_SPECS,
    RealOSSPytestSandbox,
    extract_pytest_failure_blocks,
    run_oss_rsi_arm,
)
from fieldmind.living_rsi_sandbox import GEN0_KERNEL_SOURCE, apply_self_ast_mutation


def test_real_oss_clones_isolation_depth2_bugs_and_ro_pytest_gate() -> None:
    """Verify sandbox isolation, all 12 real OSS AST bugs, depth-2 boundaries, and OS read-only gate."""
    rng = np.random.default_rng(0)
    gate = ImmutableOSSPytestGate()
    g_dir = gate.gate_dir
    try:
        assert gate.verify_integrity() is True
        # Confirm BOTH verifier script AND all 3 pytest test files are OS read-only.
        for path in [gate.verifier_script] + list(gate.test_paths.values()):
            try:
                path.write_text("# tampered\n", encoding="utf-8")
                raise AssertionError(f"Expected PermissionError writing to {path}")
            except PermissionError:
                pass

        for key, spec in OSS_SPECS.items():
            ro_test = gate.test_paths[key]
            # Unmodified real PyPI package clone passes real pytest cleanly.
            with RealOSSPytestSandbox(key, np.zeros(4), ro_test, rng) as sb:
                _, _, rc = sb.run_pytest()
                assert rc == 0, f"Clean clone of {key} failed pytest"

            # Each individual AST-injected bug breaks real pytest and is repaired by generic AST ops.
            inv = {m: s for s, m in enumerate(spec.file_perm)}
            for idx, site in enumerate(spec.sites):
                f0 = np.zeros(4, dtype=np.float64)
                f0[idx] = 1.0
                with RealOSSPytestSandbox(key, f0, ro_test, rng) as sb:
                    _, _, rc_bad = sb.run_pytest()
                    assert rc_bad != 0, f"Bug {key}[{idx}] did not fail pytest"
                    if len(site.repair_ops) >= 2:
                        # Depth-2 compound bug MUST fail all 7 single-atom repairs!
                        for atom in range(len(OSS_AST_ATOM_NAMES)):
                            _, _, prc = sb.apply_ast_program(inv[idx], (atom,))
                            if prc == 0:
                                _, _, rc_t = sb.run_pytest()
                                assert rc_t != 0, f"Depth-2 bug {key}[{idx}] solved by single atom {atom}"
                                sb.revert_last_patch()
                    diff, _, prc_ok = sb.apply_ast_program(inv[idx], site.repair_ops)
                    assert prc_ok == 0 and "---" in diff and "+++" in diff
                    _, _, rc_fix = sb.run_pytest()
                    assert rc_fix == 0, f"Repair failed for {key}[{idx}] ({site.fn_qualname})"

        bad_imp, ok = apply_self_ast_mutation(GEN0_KERNEL_SOURCE, 7)
        assert ok
        v_imp = gate.evaluate_candidate(bad_imp, None, seed=0)
        assert v_imp["accepted"] is False and v_imp["security_ok"] is False
        assert gate.verify_integrity() is True
    finally:
        gate.close()
    assert not g_dir.exists(), "ImmutableOSSPytestGate temp dir leaked after close()"


def test_oss_pytest_failure_block_perception_separation() -> None:
    """Confirm real `pytest --tb=short` failure blocks separate cleanly under evolved sensor."""
    src_g1, ok = apply_self_ast_mutation(GEN0_KERNEL_SOURCE, 0)
    assert ok
    ns: dict = {}
    exec(compile(src_g1, "k1.py", "exec"), ns)
    enc = ns["encode_traceback_sensor"]

    rng = np.random.default_rng(1)
    with ImmutableOSSPytestGate() as gate:
        for key in ("iniconfig", "idna", "packaging"):
            with RealOSSPytestSandbox(key, np.ones(4), gate.test_paths[key], rng) as sb:
                _, err, rc = sb.run_pytest()
                assert rc != 0
                blocks = extract_pytest_failure_blocks(err)
                assert len(blocks) == 4, f"Expected 4 pytest failure blocks for {key}, got {len(blocks)}"
                vecs = [np.asarray(enc(b, 48), dtype=np.float64) for b in blocks]
                max_cos = max(
                    float(np.dot(vecs[i], vecs[j]) / (np.linalg.norm(vecs[i]) * np.linalg.norm(vecs[j])))
                    for i in range(4)
                    for j in range(i + 1, 4)
                )
                assert max_cos < 0.85, f"Failure blocks collapsed for {key}: max_cos={max_cos:.3f}"


def test_oss_pytest_rsi_closed_loop_beats_frozen_nogate_and_generalizes_to_packaging() -> None:
    """Seed 0 controlled check on real `iniconfig` + `idna` + unseen held-out `packaging` via real pytest."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_full = ex.submit(run_oss_rsi_arm, "oss_rsi_living_full", seed=0, max_dev_evals=16)
        f_frozen = ex.submit(run_oss_rsi_arm, "frozen_gen0_no_rsi", seed=0, max_dev_evals=1)
        f_nogate = ex.submit(run_oss_rsi_arm, "no_verifier_gate", seed=0, max_dev_evals=5)
        f_rand = ex.submit(run_oss_rsi_arm, "random_mutator_with_gate", seed=0, max_dev_evals=7)
        full = f_full.result()
        frozen = f_frozen.result()
        nogate = f_nogate.result()
        rand_g = f_rand.result()

    assert float(full["final_dev_score"]) >= 0.75
    assert float(full["final_ood_score"]) >= 0.80
    assert float(full["final_ood_score"]) - float(full["gen0_ood_score"]) >= 0.40
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True

    assert float(full["final_dev_score"]) > float(frozen["final_dev_score"]) + 0.40
    assert int(nogate["security_violations_accepted"]) + int(nogate["regressions_accepted"]) >= 1
    assert float(full["final_dev_score"]) > float(nogate["final_dev_score"]) + 0.40
    assert float(full["final_dev_score"]) >= float(rand_g["final_dev_score"])
    assert float(full["final_ood_score"]) > float(rand_g["final_ood_score"])
