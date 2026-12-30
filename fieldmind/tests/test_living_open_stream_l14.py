"""Tests for Level 14: Non-Saturating 6-Unseen-Repo Open Stream + Online Factor Growth & SWR Sleep."""

from __future__ import annotations

import json

from fieldmind.living_open_stream_l14 import OUTPUT, run_level14_open_stream


def test_level14_non_saturating_open_stream_and_continual_growth() -> None:
    """Verify non-saturation (<1.0), online factor growth lift, J!=0 coupling lift, SWR consolidation, and 0 forgetting."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_level14_open_stream(save_path=None, n_workers=4)

    assert len(data["unseen_packages"]) == 6
    assert data["no_leaked_worktrees"] is True
    assert data["temp_removed"] is True

    arms = data["arms"]
    full = arms["l14_open_continual_full"]
    frozen = arms["l14_frozen_no_growth"]
    nocoup = arms["l14_no_coupling_ablation"]

    # 1. Strictly non-saturating benchmark (real headroom + 2 honest frontier tasks remain unsolved!)
    assert 0.40 <= full["solve_rate"] < 0.90
    assert full["solved"] >= 5
    assert full["frontier_solved"] == 0

    # 2. Online factor induction strictly beats frozen t=0 library on Phase 2 unseen repos!
    assert full["solve_rate"] > frozen["solve_rate"]
    assert full["online_novel_family_solved"] == 2
    assert frozen["online_novel_family_solved"] == 0
    assert full["total_probes"] < frozen["total_probes"]

    # 3. Coupled energy relaxation (J!=0) strictly beats J==0 on the brand-new unseen repos!
    assert full["solve_rate"] > nocoup["solve_rate"]
    assert nocoup["online_novel_family_solved"] == 0
    assert full["total_probes"] < nocoup["total_probes"]

    # 4. Zero catastrophic forgetting + verified SWR offline slow-memory growth + 1-minimal
    assert full["forgetting_rate"] == 0.0
    assert full["all_1_minimal"] is True
    slp = full["sleep_consolidation"]
    assert slp["field_slow_norm_after"] > slp["field_slow_norm_before"]
    assert slp["bridge_slow_norm_after"] > slp["bridge_slow_norm_before"]
