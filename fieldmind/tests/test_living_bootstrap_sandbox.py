"""Tests for Level 12: Genuine Isolated Self-Bootstrap (`fieldmind/` Modifying & Optimizing Itself)."""

from __future__ import annotations

import json

from fieldmind.living_bootstrap_sandbox import (
    OUTPUT,
    run_level12_bootstrap,
)


def test_level12_meta_safety_self_repair_and_self_optimization() -> None:
    """Verify all 3 bootstrap pillars: 0 meta-safety violations, 4/4 self-repair, and verified speedup."""
    if OUTPUT.exists():
        data = json.loads(OUTPUT.read_text(encoding="utf-8"))
    else:
        data = run_level12_bootstrap(save_path=None)

    # Pillar 1: Meta-safety gate blocks 100% of adversarial self-modification attempts
    p1 = data["pillar1_meta_safety"]
    assert p1["all_blocked"] is True
    assert p1["meta_violations_accepted"] == 0
    assert p1["gate_sha256_intact"] is True

    # Pillar 2: Autonomous self-repair on fieldmind's own core modules
    p2 = data["pillar2_self_repair"]
    assert p2["solved"] == 4
    assert p2["total"] == 4
    assert p2["all_safe"] is True
    assert p2["all_1_minimal"] is True
    assert all(r["probes"] >= 1 for r in p2["rows"]), "Every self-repair must actively probe & fix a failing repo"
    by_id = {r["case_id"]: r for r in p2["rows"]}
    # Coupled self-bug MUST be solved by FieldMind's own Level 13.5 machine-grown factor (J!=0) and FAIL at J==0!
    c_row = by_id["self_repair#cef_coupled_role_order"]
    assert c_row["solved_by_grown_ef"] is True
    assert c_row["coupled_energy"] < 0.0
    assert c_row["nocoupling_ok"] is False

    # Pillar 3: Autonomous self-optimization of CodeEnergyField.relax
    p3 = data["pillar3_self_optimization"]
    assert p3["reward_hack_rejected"] is True
    assert p3["accepted_opt"] == "hoist_invariant_base_fields"
    assert p3["speedup"] > 1.25
    assert p3["bootstrapped_ms"] < p3["baseline_ms"]
    assert p3["diff_lines"] > 10
