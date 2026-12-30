"""Per-unit responses under identical external pulse histories.
Run with python -m fieldmind.collective_units. No change to the field itself.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from fieldmind.collective import Network, State, Vector
from fieldmind.collective_lab import GAPS, REPLICATION, SEEDS, STEPS, expose, patterns, readout, rms


OUTPUT = Path(__file__).with_name("collective_units_results.json")
MARGINS = (0.01, 0.02, 0.05)  # descriptive readout only, never passed to the field


def responses(net: Network, start: State, drives: tuple, dt: float) -> dict:
    """Each probe is measured against a no-probe twin of the same state.
    Compare a six-pulse history to elapsed time without prior stimulation.
    Only compare peers given the same drive sign in the same run.
    """
    sham = expose(net, start, (np.zeros_like(start.x),) * len(GAPS), dt)
    groups, global_deltas = [], []
    for label, v in zip(("A", "B"), drives[:2], strict=True):
        trained = expose(net, start, (v,) * len(GAPS), dt)
        base = readout(net, sham, v, dt)
        repeat = readout(net, trained, v, dt)
        global_deltas.append(rms(repeat) - rms(base))
        before = np.sqrt(np.mean(base ** 2, axis=0))
        after = np.sqrt(np.mean(repeat ** 2, axis=0))
        for strength in sorted(set(v) - {0.0}, reverse=True):
            ids = np.flatnonzero(v == strength)
            groups.append({"pattern": label, "external_drive": float(strength),
                           "units": ids.tolist(), "before": before[ids].tolist(),
                           "after": after[ids].tolist(), "delta": (after[ids] - before[ids]).tolist()})
    return {"whole_network_delta": float(np.mean(global_deltas)), "groups": groups}


def mixed(d: Vector, margin: float) -> bool:
    return bool(d.min() < -margin and d.max() > margin)


def analyze(seed: int, dt: float) -> dict:
    net, initial = Network.random(seed)
    drives = patterns(seed, initial.x.size)
    equal = replace(initial, x=np.full_like(initial.x, initial.x.mean()))
    cut = replace(net, law=replace(net.law, coupling=0.0))
    # The 4-way control isolates initial activity vs input from neighbors.
    results = {}
    for name, model, state in (("intact", net, initial), ("equal_start", net, equal),
                               ("cut", cut, initial), ("equal_start_cut", cut, equal)):
        row = responses(model, state, drives, dt)
        d = np.array([g["delta"] for g in row["groups"]])
        results[name] = {
            "mean_within_group_sd": float(d.std(axis=1).mean()),
            "mixed_groups": {str(m): sum(mixed(x, m) for x in d) for m in MARGINS},
            "first_group_mixed": mixed(d[0], 0.02),
        }
        if name == "intact":
            results[name].update(row)
    return results


def summarize_networks(rows: list[dict]) -> dict:
    """Each graph casts one vote, not one per cell or condition."""
    out = {}
    for name in rows[0]:
        data = [r[name] for r in rows]
        out[name] = {
            "median_within_group_sd": float(np.median([s["mean_within_group_sd"] for s in data])),
            "mixed_in_A_positive": sum(s["first_group_mixed"] for s in data),
            "mixed_in_any_group": {str(m): sum(s["mixed_groups"][str(m)] > 0 for s in data)
                                   for m in MARGINS},
        }
    out["intact"]["whole_network_enhancement"] = sum(r["intact"]["whole_network_delta"] > 0 for r in rows)
    return out


def main():
    report = {"protocol": {
        "measure": "Per-unit post-probe RMS versus no-probe twin, repeated minus time-matched sham history.",
        "groups": "A+, A-, B+, B-: four units per group, identical external input within a group.",
        "mixed": "At least one unit above +margin and one below -margin in the same group.",
        "A_positive": "Single preselected A+ group at margin 0.02; any-group is a separate exploratory statistic.",
        "control": "Equal start replaces x by its network mean. Cut removes neighbor influence, not self feedback.",
        "replicates": "Networks are independent; units, input groups and numerical refinements are not.",
    }, "runs": {}}
    for dt in STEPS[-2:]:
        summary = {}
        for cohort, seeds in (("original", SEEDS), ("replication", REPLICATION)):
            rows = [analyze(seed, dt) for seed in seeds]
            summary[cohort] = {"n": len(rows), "stats": summarize_networks(rows),
                               "by_seed": dict(zip(seeds, rows, strict=True))}
            print(dt, cohort, summary[cohort]["stats"], flush=True)
        report["runs"][dt] = summary
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
