"""Tests verifying honest clean-graph disclosure + genuine EnergyField dominance on conflict graphs."""

from __future__ import annotations

import glob
import tempfile

from fieldmind.competitive_relaxation_audit import run_competitive_relaxation_audit


def test_competitive_conflict_graph_isolates_relaxation_advantage() -> None:
    """Prove CodeEnergyField beats apply_ALL, greedy_local_drive, and J==0 under competing conflicts."""
    res = run_competitive_relaxation_audit(save_path=None)
    r1 = res["regime_1_clean_graph"]
    r2 = res["regime_2_competitive_conflict_graph"]

    # Regime 1 (honest confound transparency): clean graphs have 0 conflicts so apply_ALL also gets 6/6
    assert r1["apply_all_solved"] == 6
    assert r1["relax_ef_solved"] == 6

    # Regime 2 (true disambiguation test): overlapping higher-local-drive decoys + distractors
    assert r2["apply_all_solved"] == 0, f"Expected apply_ALL=0/6 under span conflicts, got {r2}"
    assert r2["greedy_local_drive_solved"] == 0, f"Expected greedy=0/6 against higher-drive decoys, got {r2}"
    assert r2["relax_no_coupling_solved"] == 0, f"Expected J==0=0/6, got {r2}"
    assert r2["relax_ef_solved"] == 6, f"Expected CodeEnergyField=6/6 under conflicts, got {r2}"
    assert r2["all_1_minimal"] is True

    leaked = glob.glob(tempfile.gettempdir() + "/fm_*")
    assert not leaked, f"Leaked temp dirs: {leaked}"
