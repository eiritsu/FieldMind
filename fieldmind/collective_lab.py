"""Eight label-free mechanism probes: python -m fieldmind.collective_lab.

World dynamics live in collective.py. Partitions, durations, interventions,
and all thresholds here belong to the observer, never the feedback loop.
The independent replicate is a random network, not a node or a time sample.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from fieldmind.collective import Dynamics, Network, State, Vector


OUTPUT = Path(__file__).with_name("collective_results.json")
SEEDS = tuple(range(31001, 31021))
REPLICATION = tuple(range(42001, 42021))
STEPS = (0.125, 0.0625, 0.03125)
GAPS = (1.0, 2.5, 1.5, 2.0, 3.0, 2.0)
FROZEN = {"learn_edges": False, "learn_gain": False}


def rms(x: Vector) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def correlation(x: Vector) -> Vector:
    """Regularization avoids near-perfect correlations of nearly silent nodes."""
    z = x - x.mean(axis=0)
    z /= np.sqrt(np.mean(z ** 2, axis=0) + 0.02 ** 2)
    return z.T @ z / len(z)


def groups(corr: Vector, cutoff: float = 0.6) -> Vector:
    """Average-link correlation, no predefined group count or memberships."""
    labels = np.arange(len(corr))
    while True:
        ids = np.unique(labels)
        membership = (ids[:, None] == labels).astype(float)
        membership /= membership.sum(1, keepdims=True)
        similarity = membership @ corr @ membership.T
        np.fill_diagonal(similarity, -np.inf)
        i, j = np.unravel_index(similarity.argmax(), similarity.shape)
        if similarity[i, j] <= cutoff:
            return labels
        labels[labels == ids[j]] = ids[i]


def heldout_gap(labels: Vector, corr: Vector) -> float:
    """Within minus between correlation on disjoint data. No split => no evidence."""
    i, j = np.triu_indices(len(labels), 1)
    same = labels[i] == labels[j]
    if same.all() or not same.any():
        return 0.0
    return float(corr[i[same], j[same]].mean() - corr[i[~same], j[~same]].mean())


def free_network(net: Network, start: State, dt: float, *, edges: bool = True):
    """1. Discover functional groups in [8,24), evaluate only in [24,40)."""
    split, early = net.advance(start, 24, dt=dt, learn_edges=edges)
    _, later = net.advance(split, 72, dt=dt, learn_edges=edges)
    early_c = correlation(early[round(8 / dt):-1])
    later_c = correlation(later[:round(16 / dt)])
    ids = groups(early_c)
    return split, ids, {
        "groups": len(np.unique(ids)),
        "nonsingleton_groups": int((np.bincount(ids) > 1).sum()),
        "gap": heldout_gap(ids, later_c),
        "gap_cut_04": heldout_gap(groups(early_c, 0.4), later_c),
        "gap_cut_08": heldout_gap(groups(early_c, 0.8), later_c),
        "late_activity_sd": float(later[-round(16 / dt):].std(0).mean()),
    }


def pulse(net: Network, s: State, v: Vector, dt: float, tail: float, **options):
    driven, _ = net.advance(s, 1, dt=dt, drive=v, **options)
    return net.advance(driven, tail, dt=dt, **options)


def spread(net: Network, s: State, ids: Vector, dt: float) -> tuple[dict, dict]:
    """2,3. One source fixed before observing the run. Contrast +/- impulses
    to estimate signed influence. Positive-only pulse vs sham measures spread.
    Cutting inter-unit coupling is a separate paired negative control."""
    v = np.zeros_like(s.x)
    v[0] = 0.6
    pos, plus = pulse(net, s, v, dt, 16)
    _, minus = pulse(net, s, -v, dt, 16)
    sham, rest = pulse(net, s, 0 * v, dt, 16)
    isolated = replace(net, law=replace(net.law, coupling=0.0))
    _, cut = pulse(isolated, s, v, dt, 16)
    _, cut_rest = pulse(isolated, s, 0 * v, dt, 16)
    same = ids[1:] == ids[0]
    signed = (plus - minus)[round(2 / dt), 1:] / (2 * v[0])
    interaction = {
        "same_group": float(signed[same].mean()) if same.any() else None,
        "other_groups": float(signed[~same].mean()) if not same.all() else None,
        "same_minus_other": (float(signed[same].mean() - signed[~same].mean())
                             if same.any() and not same.all() else None),
    }
    delta = (plus - rest)[:, 1:]
    remote = net.contacts[1:, 0] == 0
    # Exclude every edge incident to the driven node.
    mask = net.contacts[1:, 1:] > 0
    propagation = {
        "non_source_rms": rms(delta),
        "non_neighbors_rms": rms(delta[:, remote]) if remote.any() else None,
        "cut_non_source_rms": rms((cut - cut_rest)[:, 1:]),
        "remote_edge_delta": rms((pos.w - sham.w)[1:, 1:][mask]) if mask.any() else None,
        "remote_final_rms": rms(delta[-1, remote]) if remote.any() else None,
    }
    return interaction, propagation


def patterns(seed: int, size: int) -> tuple[Vector, Vector, Vector]:
    """Three orthogonal pulses. Equal norm and exactly the same eight sites."""
    rng = np.random.default_rng(seed + 100000)
    sites = rng.choice(size, 8, replace=False)
    signs = np.arange(8)
    drives = np.zeros((3, size))
    for i in range(3):
        drives[i, sites] = 1.2 * (1 - 2 * ((signs >> i) & 1))
    return tuple(drives)


def expose(net: Network, start: State, seq: tuple, dt: float, **options) -> State:
    """Schedule is imposed by the observer, not used in the update equations."""
    s = start
    for v, gap in zip(seq, GAPS, strict=True):
        s, _ = pulse(net, s, v, dt, gap, **options)
    return s


def transplant(start: State, learned: State, *, edges=True, gain=True) -> State:
    """Keep the same fast state and local trace. Swap slow variables only."""
    return replace(start, w=learned.w if edges else start.w, b=learned.b if gain else start.b)


def readout(net: Network, s: State, drive: Vector, dt: float) -> Vector:
    """Probe-induced activity minus a matched sham, with slow updates frozen."""
    _, actual = pulse(net, s, drive, dt, 4, **FROZEN)
    _, sham = pulse(net, s, drive * 0, dt, 4, **FROZEN)
    return actual - sham


def probe_gap(net: Network, a: State, b: State, drive: Vector, dt: float) -> float:
    return rms(readout(net, a, drive, dt) - readout(net, b, drive, dt))


def exposure_effects(net: Network, start: State, stimuli: tuple, dt: float, **options):
    """4-6. Counterbalance identities. Compare to a time-matched no-pulse run.
    Two histories per network are paired measurements, not two replicates.
    """
    a, b, common = stimuli
    zero = np.zeros_like(a)
    sham = expose(net, start, (zero,) * len(GAPS), dt, **options)
    quiet, _ = net.advance(sham, 16, dt=dt, **options)
    retained, responses = [], []
    for familiar, novel in ((a, b), (b, a)):
        trained = expose(net, start, (familiar,) * len(GAPS), dt, **options)
        late, _ = net.advance(trained, 16, dt=dt, **options)
        # Read two histories on identical activations. Do not measure raw drift as recall.
        retained.append([
            probe_gap(net, transplant(start, trained), transplant(start, sham), common, dt),
            probe_gap(net, transplant(start, late), transplant(start, quiet), common, dt),
            rms(late.x - quiet.x),
        ])
        naive = rms(readout(net, sham, familiar, dt))
        repeat = rms(readout(net, trained, familiar, dt))
        change = rms(readout(net, trained, novel, dt))
        responses.append([naive, repeat, change])
    now, later, drift = np.mean(retained, axis=0)
    naive, repeat, change = np.mean(responses, axis=0)
    return (
        {"slow_trace": now, "slow_trace_after_16": later, "raw_activity_gap_after_16": drift},
        {"time_matched_sham": naive, "repeated": repeat, "attenuation": naive - repeat},
        {"new_pattern": change, "new_minus_repeated": change - repeat},
    )


def stability(net: Network, start: State, stimuli: tuple, dt: float) -> dict:
    """6b. After a long rest, do pulses actually displace a settled state?
    Report pre-pulse drift and late sham-corrected changes, not just peak gain.
    """
    a, b, _ = stimuli
    pairs = []
    for familiar, novel in ((a, b), (b, a)):
        trained = expose(net, start, (familiar,) * len(GAPS), dt)
        late, path = net.advance(trained, 64, dt=dt)
        _, base = pulse(net, late, 0 * a, dt, 16)
        _, rep = pulse(net, late, familiar, dt, 16)
        _, new = pulse(net, late, novel, dt, 16)
        prior = path[-round(4 / dt) - 1:]
        pairs.append([rms(prior - prior[-1]),
                      rms(rep[-1] - base[-1]), rms(new[-1] - base[-1])])
    drift, old, new = np.mean(pairs, axis=0)
    # Require both pre-pulse histories to be quiet. This is an offline
    # stratum, not a trigger. Keep the full unfiltered comparison as well.
    settled = max(x[0] for x in pairs) < 0.01
    return {"prior_drift_4": drift, "repeat_late": old, "novel_late": new,
            "novel_minus_repeat_late": new - old,
            "settled_novel_minus_repeat": new - old if settled else None,
            "settled_novel_late": new if settled else None,
            "settled_repeat_late": old if settled else None}


def order_effects(net: Network, start: State, stimuli: tuple, dt: float, **options):
    """7,8. Matched pulse counts and common suffix. Branches share the same
    fast state and test drive, and differ only in specified slow coefficients.
    """
    a, b, common = stimuli
    left = expose(net, start, (a, a, b, b, a, b), dt, **options)
    right = expose(net, start, (b, b, a, a, a, b), dt, **options)

    def gap(**parts):
        return probe_gap(net, transplant(start, left, **parts),
                         transplant(start, right, **parts), common, dt)

    mask = net.contacts > 0
    history = {
        "edge_difference": rms((left.w - right.w)[mask]) if mask.any() else None,
        "same_probe_difference": gap(),
        "edges_only": gap(gain=False),
        "gain_only": gap(edges=False),
    }
    # Does adapting the local parameter do more than merely raise every gain?
    # Test prediction on an independent, fixed trajectory, not each model's own.
    held, _ = pulse(net, start, common, dt, 2, **FROZEN)
    error_zero = rms(held.x)
    errors, uniform, gain_shift = [], [], []
    for branch in (left, right):
        errors.append(rms(held.x - branch.b * held.a))
        uniform.append(rms(held.x - branch.b.mean() * held.a))
        gain_shift.append(rms(net.feedback_gain(branch) - net.feedback_gain(start)))
    feedback = {
        "gain_shift": np.mean(gain_shift),
        "prediction_error_initial": error_zero,
        "prediction_error_learned": np.mean(errors),
        "prediction_error_uniform": np.mean(uniform),
        "advantage_over_uniform": np.mean(uniform) - np.mean(errors),
    }
    return history, feedback


def run_seed(seed: int, dt: float) -> dict:
    net, start = Network.random(seed)
    drives = patterns(seed, start.x.size)
    split, labels, group = free_network(net, start, dt)
    isolated = replace(net, law=replace(net.law, coupling=0.0))
    _, _, cut = free_network(isolated, start, dt)
    _, _, fixed = free_network(net, start, dt, edges=False)
    interactions, propagation = spread(net, split, labels, dt)
    retention, adaptation, novelty = exposure_effects(net, start, drives, dt)
    control, frozen_rep, frozen_new = exposure_effects(net, start, drives, dt, **FROZEN)
    history, feedback = order_effects(net, start, drives, dt)
    off, _ = order_effects(net, start, drives, dt, **FROZEN)
    return {
        "organization": {**group, "isolated_gap": cut["gap"],
                         "advantage_over_isolated": group["gap"] - cut["gap"],
                         "fixed_edges_gap": fixed["gap"],
                         "fixed_edges_late_sd": fixed["late_activity_sd"],
                         "late_sd_change": group["late_activity_sd"] - fixed["late_activity_sd"]},
        "interaction": interactions,
        "spread": propagation,
        "retention": {**retention, "frozen_trace_after_16": control["slow_trace_after_16"],
                      "frozen_raw_gap": control["raw_activity_gap_after_16"]},
        "adaptation": {**adaptation, "frozen_attenuation": frozen_rep["attenuation"],
                       "learning_effect": adaptation["attenuation"] - frozen_rep["attenuation"]},
        "novelty": {**novelty, "frozen_contrast": frozen_new["new_minus_repeated"],
                    **stability(net, start, drives, dt)},
        "history": {**history, "frozen_same_probe": off["same_probe_difference"]},
        "feedback": feedback,
    }


def factorial(seed: int, dt: float) -> dict:
    """Follow-up on fresh graphs: toggle weight and gain updates independently.
    Keep the original stimulus protocol; positive enhancement = repeated minus sham.
    Each contrast is computed on one graph *before* aggregation.
    """
    net, start = Network.random(seed)
    stimuli = patterns(seed, start.x.size)
    cells = {"enhancement": {}, "familiar_preference": {}}
    for mode, edges, gain in (("off", False, False), ("edges", True, False),
                              ("gain", False, True), ("both", True, True)):
        _, rep, nov = exposure_effects(net, start, stimuli, dt, learn_edges=edges, learn_gain=gain)
        cells["enhancement"][mode] = -rep["attenuation"]
        cells["familiar_preference"][mode] = -nov["new_minus_repeated"]
    for scores in cells.values():
        scores["edge_effect_gain_on"] = scores["both"] - scores["gain"]
        scores["edge_effect_gain_off"] = scores["edges"] - scores["off"]
        scores["gain_effect_edges_on"] = scores["both"] - scores["edges"]
        scores["gain_effect_edges_off"] = scores["gain"] - scores["off"]
        scores["interaction"] = scores["edge_effect_gain_on"] - scores["edge_effect_gain_off"]
    return cells


def summarize(rows: list[dict]) -> dict:
    """Descriptive, paired by seed. A zero sample size is not a zero effect."""
    result = {}
    for section, values in rows[0].items():
        result[section] = {}
        for name in values:
            x = [r[section][name] for r in rows if r[section][name] is not None]
            if not x:
                result[section][name] = {"n": 0}
                continue
            arr = np.array(x, dtype=float)
            result[section][name] = {
                "n": len(x), "positive": int((arr > 0).sum()),
                "mean": float(arr.mean()), "median": float(np.median(arr)),
                "q25": float(np.quantile(arr, 0.25)), "q75": float(np.quantile(arr, 0.75)),
            }
    return result


def resolution(coarse: list[dict], fine: list[dict]) -> dict:
    """Keep the same network, input, phase durations and observation windows."""
    errors = []
    for a, b in zip(coarse, fine, strict=True):
        pair = {}
        for section, values in a.items():
            pair[section] = {}
            for key, x in values.items():
                y = b[section][key]
                pair[section][key] = None if x is None or y is None else abs(x - y)
        errors.append(pair)
    return summarize(errors)


def evaluate(probe, seeds: tuple[int, ...]) -> dict:
    runs, summaries, refinement = {}, {}, {}
    previous = None
    for dt in STEPS:
        rows = [probe(seed, dt) for seed in seeds]
        runs[dt] = dict(zip(seeds, rows, strict=True))
        summaries[dt] = summarize(rows)
        if previous is not None:
            refinement[dt] = resolution(previous, rows)
        previous = rows
        print(f"{probe.__name__} dt={dt}: {len(rows)} independent networks complete", flush=True)
    return {"summary": summaries, "absolute_changes_from_double_dt": refinement, "per_network": runs}


def main():
    protocol = {
        "numpy": np.__version__, "seeds": SEEDS, "units": 32, "contact_probability": 0.25,
        "dynamics": asdict(Dynamics()), "dt": STEPS, "integrator": "explicit midpoint",
        "unit_of_analysis": "One independent graph; the other dt values are paired reruns.",
        "free": "No drive. Cluster [8,24); evaluate [24,40). Late SD: final 16 time units to 96.",
        "spread": "Node 0 pulse for 1 time unit at 24. Contrast +/-0.6 and sham; tail 16.",
        "exposure": "Six unit-duration pulses of amplitude +/-1.2, same 8 sites. A and B counterbalanced.",
        "gaps_after_pulses": GAPS,
        "readout": "Probe minus sham over 4 post-pulse units with plasticity frozen; RMS over sites and time.",
        "retention": "Transfer w,b only from exposed vs sham to identical x,a. No semantic recall implied.",
        "settled": "After 64 time units without input, both histories must have RMS drift <0.01 over last 4.",
        "history": "AABBAB vs BBAAAB. Identical suffix, dose, initial state and novel test pulse C.",
        "feedback": "Predict x from a on one held-out C snapshot; uniform control uses the learned mean b.",
        "replication_seeds": REPLICATION,
        "replication": "Same exposure protocol, updates off/edges/gain/both. Enhancement = repeated minus sham; familiar preference = repeated minus novel.",
        "limits": "Designed update equations, fixed contact graph, descriptive contrasts; not a test of consciousness.",
    }
    report = {"protocol": protocol, **evaluate(run_seed, SEEDS),
              "replication": evaluate(factorial, REPLICATION)}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for block in (report, report["replication"]):
        for section, stats in block["summary"][STEPS[-1]].items():
            print(section, {k: round(v["median"], 6) for k, v in stats.items() if v["n"]})


if __name__ == "__main__":
    main()
