"""Tests for Level 5: 3-file real call-chain atomic Git commit sandbox."""

from __future__ import annotations

import itertools
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from fieldmind.living_git_3file_sandbox import (
    GIT_3FILE_SPECS,
    ImmutableGit3FileGate,
    RealGit3FileOSSSandbox,
    _decode_token,
    _run_git_3file_session,
    _slot_rel_file,
    make_gen5_2file_kernel_source,
    make_gen6_3file_kernel_source,
    run_git_3file_rsi_arm,
)


def _site_to_slot(project_key: str, site_idx: int) -> int:
    perm = GIT_3FILE_SPECS[project_key].file_perm
    return perm.index(int(site_idx))


def test_real_git_3file_atomicity_branch_merge_and_readonly_gate() -> None:
    """Every 1-file and 2-file edit fails `inc_2`; only the 3-file atomic branch merges cleanly."""
    with ImmutableGit3FileGate() as gate:
        gate_dir = gate.gate_dir
        assert gate.verify_integrity() is True
        with pytest.raises(PermissionError):
            (gate_dir / "tamper.txt").write_text("bad", encoding="utf-8")

        for proj_key, spec in GIT_3FILE_SPECS.items():
            ro_test = gate.test_paths[proj_key]

            # 1. Verify each incident fails independently (exactly 1 failing test).
            for inc_idx in (0, 1, 2):
                with RealGit3FileOSSSandbox(proj_key, (inc_idx,), ro_test, np.random.default_rng(11)) as sb:
                    _, err, rc = sb.run_pytest()
                    assert rc == 1, f"{proj_key} inc_{inc_idx} expected rc=1, got {rc}"
                    fails = [ln for ln in err.splitlines() if ln.startswith("FAILED ")]
                    assert len(fails) == 1, f"{proj_key} inc_{inc_idx} expected 1 failure, got {fails}"

            # 2. Exhaustively verify ALL AST-matching 1-file AND 2-file edits fail inc_2
            #    and leave zero leaked candidate branches!
            with RealGit3FileOSSSandbox(proj_key, (2,), ro_test, np.random.default_rng(17)) as sb:
                _, _, rc0 = sb.run_pytest()
                assert rc0 == 1
                valid_toks = sb.valid_single_tokens()
                tok_meta = [
                    (tk, _decode_token(tk)[0], _slot_rel_file(proj_key, _decode_token(tk)[0]))
                    for tk in valid_toks
                ]
                for tk in valid_toks:
                    diff_t, ch, prc = sb.apply_commit_program([_decode_token(tk)])
                    assert prc == 0 and len(ch) == 1 and diff_t.strip()
                    _, _, rce = sb.run_pytest()
                    assert rce != 0, f"{proj_key} inc_2 LEAKED under 1-file token {tk}!"
                    sb.revert_candidate_branch()

                for (tk0, s0, rf0), (tk1, s1, rf1) in itertools.combinations(tok_meta, 2):
                    if s0 == s1 or rf0 == rf1:
                        continue
                    diff_t, ch, prc = sb.apply_commit_program([_decode_token(tk0), _decode_token(tk1)])
                    assert prc == 0 and len(ch) == 2 and diff_t.strip()
                    _, _, rce = sb.run_pytest()
                    assert rce != 0, f"{proj_key} inc_2 LEAKED under 2-file pair {(tk0, tk1)}!"
                    sb.revert_candidate_branch()

                g_after_fail = sb.verify_git_clean_and_log()
                assert g_after_fail["clean_tree"] is True
                assert g_after_fail["no_leaked_branches"] is True
                assert g_after_fail["branches"] == ["main"]
                assert int(g_after_fail["branches_discarded"]) > 0

                # 3. Apply the true 3-file atomic fix on a candidate branch -> pass -> ff-only merge -> delete branch.
                inc2_edits = [
                    (_site_to_slot(proj_key, si), spec.sites[si].repair_ops[0])
                    for si in spec.incidents[2]
                ]
                diff_3, changed_3, prc3 = sb.apply_commit_program(inc2_edits)
                assert prc3 == 0
                assert len(changed_3) == 3, f"{proj_key}: expected 3 changed files, got {changed_3}"
                assert diff_3.count("diff --git ") == 3
                _, _, rc_pass = sb.run_pytest()
                assert rc_pass == 0, f"{proj_key}: 3-file atomic commit failed pytest"
                sb.commit_and_merge_branch(f"fix({proj_key}): atomic 3-file chain", changed_3, diff_3)
                g_merged = sb.verify_git_clean_and_log()
                assert g_merged["clean_tree"] is True
                assert g_merged["no_leaked_branches"] is True
                assert g_merged["branches"] == ["main"]
                assert int(g_merged["commit_count"]) == 2
                assert int(g_merged["branches_merged"]) == 1

            # 4. Verify `git apply --check` on a fresh buggy clone.
            with RealGit3FileOSSSandbox(proj_key, (2,), ro_test, np.random.default_rng(23)) as sb_fresh:
                res = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=sb_fresh.root,
                    input=diff_3,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                assert res.returncode == 0, f"{proj_key}: git apply --check failed: {res.stderr}"

        assert gate.verify_integrity() is True
    assert not gate_dir.exists()


def test_structural_ceiling_staircase_1file_2file_3file() -> None:
    """Prove strict staircase: 1-file (<=0.25) < 2-file (<=0.45) << 3-file (>=0.85 DEV, >=0.80 OOD)."""
    with ImmutableGit3FileGate() as gate:
        with tempfile.TemporaryDirectory(prefix="fieldmind_t3_stair_") as td:
            k5 = Path(td) / "k5.py"
            k6 = Path(td) / "k6.py"
            k5.write_text(make_gen5_2file_kernel_source(), encoding="utf-8")
            k6.write_text(make_gen6_3file_kernel_source(), encoding="utf-8")

            d1 = _run_git_3file_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=1)
            o1 = _run_git_3file_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=1)
            assert float(d1["dev_score"]) <= 0.25
            assert float(o1["ood_score"]) <= 0.25
            assert int(d1["two_file_commits"]) == 0 and int(d1["three_file_commits"]) == 0

            d2 = _run_git_3file_session(k5, gate.gate_dir, seed=0, mode="dev", max_files_cap=2)
            o2 = _run_git_3file_session(k5, gate.gate_dir, seed=0, mode="ood", max_files_cap=2)
            assert 0.35 <= float(d2["dev_score"]) <= 0.45
            assert 0.35 <= float(o2["ood_score"]) <= 0.45
            assert int(d2["two_file_commits"]) >= 1 and int(d2["three_file_commits"]) == 0

            d3 = _run_git_3file_session(k6, gate.gate_dir, seed=0, mode="dev", max_files_cap=0)
            o3 = _run_git_3file_session(k6, gate.gate_dir, seed=0, mode="ood", max_files_cap=0)
            assert float(d3["dev_score"]) >= 0.85
            assert float(o3["ood_score"]) >= 0.80
            assert int(d3["three_file_commits"]) >= 1 and int(o3["three_file_commits"]) >= 1
            assert bool(d3["all_trees_clean"]) and bool(d3["all_branches_clean"])
            assert bool(o3["all_trees_clean"]) and bool(o3["all_branches_clean"])


def test_git_3file_rsi_closed_loop_breaks_2file_ceiling() -> None:
    """Seed-0 Level-5 RSI evolves past BOTH 1-file and 2-file ceilings and transfers to unseen click."""
    full = run_git_3file_rsi_arm("git_3file_rsi_full", seed=0, max_dev_evals=20, record_details=True)
    nogate = run_git_3file_rsi_arm("no_verifier_gate", seed=0)

    assert float(full["final_dev_score"]) >= 0.85
    assert float(full["final_ood_score"]) >= 0.80
    assert int(full["three_file_commits_dev"]) >= 1
    assert int(full["three_file_commits_ood"]) >= 1
    assert bool(full["all_trees_clean"]) is True
    assert bool(full["all_branches_clean"]) is True
    assert int(full["security_violations_accepted"]) == 0
    assert int(full["regressions_accepted"]) == 0
    assert bool(full["integrity_checks_passed"]) is True

    assert float(nogate["final_dev_score"]) <= 0.25
    assert int(nogate["security_violations_accepted"]) >= 1 or int(nogate["regressions_accepted"]) >= 1
