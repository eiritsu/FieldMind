"""Blind intervention lab for functional differentiation in FieldMind.

Reproduce with python -m fieldmind.specialization. The world sends continuous
vectors only. Pattern identity, groups and metrics are offline observations.
An experimental replicate is a graph, not a neuron, lesion, or pulse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from fieldmind.collective import Network, State, Vector
from fieldmind.heterogeneity import Traits, VariableNetwork


OUTPUT = Path(__file__).with_name("specialization_results.json")
COHORTS = {"first": tuple(range(53101, 53121)), "repeat": tuple(range(67201, 67221))}
FRESH = tuple(range(79301, 79341))
DT = 0.125
UNITS, PORTS, POOL = 32, 8, 16
HALF = 24
GROUP = 3
VIEWS = 4


@dataclass(frozen=True)
class World:
    ports: Vector
    candidates: Vector
    observers: Vector
    stream: Vector
    scrambled: Vector
    gaps: Vector
    discover: Vector
    test: Vector


def world(seed: int) -> World:
    """Two equipowered spatial patterns on identical ports, both polarities.
    Each four-pulse block has zero net drive per port. The control permutes
    sites anew per block but preserves timing, dose, and within-block order.
    A and B are never supplied as metadata to the dynamics.
    """
    rng = np.random.default_rng(seed + 100000)
    ports, candidates, observers = np.split(rng.permutation(UNITS), [PORTS, PORTS + POOL])
    a = np.arange(PORTS)
    basis = np.stack([1 - 2 * (a % 2), 1 - 2 * ((a // 2) % 2)]).astype(float)
    blocks = np.stack([rng.permutation(np.vstack((basis, -basis))) for _ in range(HALF // 2)])
    permuted = np.stack([block[:, rng.permutation(PORTS)] for block in blocks])
    gaps = rng.choice([0.5, 1.0, 1.5, 2.0], size=2 * HALF)

    def embed(rows):
        signal = np.zeros((len(rows), UNITS))
        signal[:, ports] = 1.2 * rows
        return signal

    def views():
        # Fresh variations orthogonal to the two prototypes, equal total energy.
        noise = rng.normal(size=(2 * VIEWS, PORTS))
        noise -= noise.mean(axis=1, keepdims=True)
        noise -= (noise @ basis.T) @ basis / PORTS
        noise *= np.sqrt(PORTS) / np.linalg.norm(noise, axis=1, keepdims=True)
        return embed((basis.repeat(VIEWS, axis=0) + 0.35 * noise) / np.sqrt(1 + 0.35**2))

    return World(ports, candidates, observers, embed(blocks.reshape(-1, PORTS)),
                 embed(permuted.reshape(-1, PORTS)), gaps, views(), views())


def continue_history(net: VariableNetwork, s: State, drives: Vector, gaps: Vector, dt: float,
                     *, edges=True, gain=True) -> State:
    options = dict(dt=dt, learn_edges=edges, learn_gain=gain)
    for drive, gap in zip(drives, gaps, strict=True):
        s, _ = net.advance(s, 1.0, drive=drive, **options)
        s, _ = net.advance(s, gap, **options)
    return s


def experience(net: VariableNetwork, s: State, drives: Vector, gaps: Vector, dt: float,
               *, plastic: bool = True) -> tuple[State, State]:
    """One uninterrupted history. Test pulses are never written back."""
    if len(drives) != 2 * HALF:
        raise ValueError("Expected two complete observation intervals")
    options = dict(dt=dt, edges=plastic, gain=plastic)
    mid = continue_history(net, s, drives[:HALF], gaps[:HALF], **options)
    return mid, continue_history(net, mid, drives[HALF:], gaps[HALF:], **options)


def uniform_probe(net: VariableNetwork, s: State, dt: float) -> Vector:
    """Same pulse to ALL units; scatter is not a measure of specialization."""
    response = net.probe(s, np.full((1, UNITS), 0.3), np.ones((1, UNITS)), dt)
    return np.sqrt(np.mean(response[0, :, 0] ** 2, axis=0))


def sources(nets: dict, start: State, learned: State, dt: float) -> dict:
    stats = {}
    for tag, net in nets.items():
        cut = replace(net, law=replace(net.law, coupling=0.0))
        stats[tag + "_isolated_sd"] = float(uniform_probe(cut, start, dt).std())
        stats[tag + "_connected_sd"] = float(uniform_probe(net, start, dt).std())
    net = nets["varied"]
    baseline = uniform_probe(net, start, dt)
    for label, s in (("both", learned), ("gain_only", replace(learned, w=start.w)),
                     ("edges_only", replace(learned, b=start.b))):
        y = uniform_probe(net, s, dt)
        stats[label + "_rms_change"] = float(np.sqrt(np.mean((y - baseline)**2)))
    return stats


def amplitudes(responses: Vector) -> Vector:
    """RMS by cut, pattern family and unit. Windows contain no driven samples."""
    n, steps, _, size = responses.shape
    post = responses[:, steps // 6:].reshape(n, -1, 2, VIEWS, size)
    return np.sqrt(np.mean(post**2, axis=(1, 3)))


def discover(net: VariableNetwork, checkpoint: State, w: World, dt: float, live=False):
    y = net.probe(checkpoint, w.discover, np.ones((1, UNITS)), dt, live=live)
    a, b = amplitudes(y)[0]
    contrast = a - b
    order = w.candidates[np.argsort(contrast[w.candidates])]
    groups = np.stack((order[-GROUP:], order[:GROUP]))
    return groups, contrast


def cuts(groups: Vector) -> tuple[Vector, Vector]:
    """All 20 possible 3-vs-3 assignments of the SAME six senders.
    Reverse order pairs a cut with its complement. First row is the sham.
    """
    ids = groups.ravel()
    if groups.shape != (2, GROUP) or len(np.unique(ids)) != len(ids):
        raise ValueError("Two disjoint groups required")
    choices = np.array(list(combinations(ids, GROUP)))
    emit = np.ones((1 + len(choices), UNITS))
    emit[np.arange(1, len(emit))[:, None], choices] = 0
    return emit, choices


def intervention(response: Vector, observers: Vector) -> tuple[dict, dict, Vector]:
    """Score signed attenuation *outside* the six units used for discovery.
    Positive values indicate weaker post-pulse response, not a task error.
    Each partition gets its own A and B cuts, never optimized on these data.
    """
    amplitude = np.sqrt(np.mean(response[:, :, observers]**2, axis=-1))
    intact, off = amplitude[0], amplitude[1:]
    loss = (intact - off) / (intact + off + 1e-12)
    a, b = loss, loss[::-1]  # all balanced divisions, then their complements
    # Positive target effects, preferences within cuts, and a crossed effect
    # across cuts. A globally destructive intervention cannot pass on its own.
    margins = np.stack((a[:, 0], b[:, 1], a[:, 0] - a[:, 1], b[:, 1] - b[:, 0],
                        a[:, 0] - b[:, 0], b[:, 1] - a[:, 1]), axis=1)
    minimum = margins.min(axis=1)
    selectivity = 0.5 * (margins[:, 2] + margins[:, 3])
    summary = {
        "specificity": float(selectivity[0]),
        "margin": float(minimum[0]),
        "crossed": int(minimum[0] > 0),
        "crossed_002": int(minimum[0] > 0.02),
        "random_crossed": float(np.mean(minimum > 0)),
        "random_crossed_002": float(np.mean(minimum > 0.02)),
        "rank_fraction": float(np.mean(selectivity >= selectivity[0] - 1e-12)),
    }
    detail = {"intact_A_B": intact.tolist(), "cut_A": off[0].tolist(),
              "cut_B": off[-1].tolist(), "loss_matrix": loss[[0, -1]].tolist()}
    return summary, detail, minimum


def assay(net: VariableNetwork, s: State, w: World, dt: float, groups: Vector,
          early: Vector, *, live=False) -> tuple[dict, dict]:
    emit, choices = cuts(groups)
    response = amplitudes(net.probe(s, w.test, emit, dt, live=live))
    result, detail, margins = intervention(response, w.observers)
    test = response[0, 0] - response[0, 1]
    # A forced ranking always returns two groups. Require opposite signed
    # preferences at both time points before calling them retained.
    a, b = groups
    pre, post = early[choices].mean(axis=1), test[choices].mean(axis=1)
    retained = (pre > 0) & (pre[::-1] < 0) & (post > 0) & (post[::-1] < 0)
    joint = retained & (margins > 0.02)
    result.update({
        "retained": int(retained[0]),
        "test_gap": float(test[a].mean() - test[b].mean()),
        "joint": int(joint[0]),
        "random_joint": float(joint.mean()),
    })
    detail.update({"groups": groups.tolist(), "early_contrasts": early[groups].tolist(),
                   "later_contrasts": test[groups].tolist()})
    return result, detail


def experiment(seed: int, dt: float) -> dict:
    graph, start = Network.random(seed, size=UNITS)
    w = world(seed)
    nets = {name: VariableNetwork(graph.base, graph.contacts, traits=Traits.draw(
                UNITS, seed + 200000, width)) for name, width in (("same", 0.0), ("varied", 0.4))}
    net = nets["varied"]
    mid, end = experience(net, start, w.stream, w.gaps, dt)
    result = {"sources": sources(nets, start, end, dt)}
    # Probe at rest with slow weights retained. With both learning rules off,
    # this is exactly the initial network even after a long drive sequence.
    def measure(key, model, checkpoint, final, *, live=False):
        ids, early = discover(model, checkpoint, w, dt, live=live)
        stats, detail = assay(model, final, w, dt, ids, early, live=live)
        result[key] = stats
        return ids, early, detail

    ids, early, detail = measure("learned", net, mid, end)
    measure("initial", net, start, start)
    measure("same_initial", nets["same"], start, start)
    measure("same_learned", nets["same"], *experience(nets["same"], start, w.stream, w.gaps, dt))
    measure("scrambled", net, *experience(net, start, w.scrambled, w.gaps, dt))
    measure("live", net, mid, end, live=True)
    # Retrospective controls: hold the exact same six units fixed, roll back
    # only the learned component under study. Reuse the test inputs, not labels.
    fixed = {}
    for key, snapshot in (("before", start), ("edges_only", replace(end, b=start.b)),
                          ("gain_only", replace(end, w=start.w))):
        stats, _ = assay(net, snapshot, w, dt, ids, early)
        fixed[key] = stats["specificity"]
    full = result["learned"]["specificity"]
    result["paired"] = {
        "vs_initial": full - result["initial"]["specificity"],
        "vs_same": full - result["same_learned"]["specificity"],
        "vs_scrambled": full - result["scrambled"]["specificity"],
        "vs_same_ids_before": full - fixed["before"],
        "remove_edges_effect": full - fixed["gain_only"],
        "remove_gain_effect": full - fixed["edges_only"],
    }
    return {"metrics": result, "learned_detail": detail}


def summarize(runs: dict) -> dict:
    rows = [v["metrics"] for v in runs.values()]
    result = {}
    for section, entries in rows[0].items():
        result[section] = {}
        for name in entries:
            values = np.array([r[section][name] for r in rows], dtype=float)
            result[section][name] = {
                "mean": float(values.mean()), "median": float(np.median(values)),
                "positive": int((values > 0).sum()), "n": len(values),
            }
    return result


def paired_checks(coarse: dict, fine: dict) -> dict:
    result = {}
    for key in ("learned", "initial", "same_learned", "scrambled", "live"):
        result[key] = {}
        for metric in ("specificity", "retained", "crossed_002", "joint"):
            changes = [abs(coarse[i]["metrics"][key][metric] - fine[i]["metrics"][key][metric])
                       for i in coarse]
            result[key][metric] = {"mean_absolute_delta": float(np.mean(changes)),
                                   "max_absolute_delta": float(max(changes))}
    return result


def fork(seed: int, dt: float) -> dict:
    """Post-hoc stability study. The two slow update switches are toggled
    AFTER selection, not rolled back as in the retrospective controls above.
    """
    graph, start = Network.random(seed, size=UNITS)
    net = VariableNetwork(graph.base, graph.contacts, traits=Traits.draw(UNITS, seed + 200000))
    w = world(seed)
    mid, end = experience(net, start, w.stream, w.gaps, dt)
    groups, early = discover(net, mid, w, dt)
    result = {"selection": {
        "opposite_at_mid": int(early[groups[0]].mean() > 0 > early[groups[1]].mean()),
    }}

    def check(key, snapshot, ids, reference):
        stats, _ = assay(net, snapshot, w, dt, ids, reference)
        result[key] = {k: stats[k] for k in ("retained", "test_gap", "joint", "specificity")}

    # In standardized probes only w and b survive, so freezing both through
    # the suffix is exactly equivalent to an immediate new probe at midpoint.
    check("frozen", mid, groups, early)
    for name, edges in (("edges", True), ("gain", False)):
        state = continue_history(net, mid, w.stream[HALF:], w.gaps[HALF:], dt,
                                 edges=edges, gain=not edges)
        check(name, state, groups, early)
    check("both", end, groups, early)
    # A separate question: are new groups detectable at that instant?
    # Never pool this with the evidence for long-term retention.
    final_groups, final_contrast = discover(net, end, w, dt)
    check("reselected", end, final_groups, final_contrast)
    result["change"] = {
        "edge_given_gain": result["both"]["test_gap"] - result["gain"]["test_gap"],
        "gain_given_edges": result["both"]["test_gap"] - result["edges"]["test_gap"],
        "lost_after_learning": int(result["frozen"]["retained"] > result["both"]["retained"]),
        "gained_after_learning": int(result["frozen"]["retained"] < result["both"]["retained"]),
    }
    return {"metrics": result}


def follow_up() -> dict:
    cohorts = {"original": COHORTS["first"] + COHORTS["repeat"], "fresh": FRESH}
    report = {"cohorts": cohorts, "runs": {}, "summary": {},
              "protocol": "Fork from pulse 24, vary only subsequent updates. Reselection is instantaneous.",
              "frozen": "Immediate new variants with both updates off = post-suffix rest probe with learning frozen."}
    for dt in (DT, DT / 2):
        batches, tables = {}, {}
        for name, seeds in cohorts.items():
            rows = {seed: fork(seed, dt) for seed in seeds}
            batches.update(rows)
            tables[name] = summarize(rows)
            print(f"fork {name} dt={dt}", {k: v["retained"]["positive"]
                  for k, v in tables[name].items() if "retained" in v}, flush=True)
        report["runs"][dt], report["summary"][dt] = batches, tables
    return report


def main():
    protocol = {
        "numpy": np.__version__, "cohorts": COHORTS, "n_units": UNITS,
        "unit_of_analysis": "Each graph once. Halved dt is a paired convergence check.",
        "traits": "Rate and duration multipliers in [0.6,1.4], mean 1 each. No group labels in the field.",
        "history": "48 pulses in 12 balanced blocks. Scrambled permutes ports anew within each block.",
        "selection": "After pulse 24, top/bottom 3 of 16 non-driven units by A-B post-pulse RMS.",
        "test": "After pulse 48, four fresh variants per family. Eight disjoint observer nodes.",
        "rest": "Reset x and a only in disposable probes; w and b are frozen. Initial = no slow learning.",
        "live": "Use actual x,a and subtract each intervention-specific no-stimulus twin.",
        "loss": "(intact - cut)/(intact + cut), comparing post-pulse observer RMS. Not a percent.",
        "specificity": "Mean of A-minus-B loss on A cut and B-minus-A loss on B cut.",
        "crossed": "Both intended losses positive and selective within and across cuts.",
        "joint": "Opposite group preferences at both times AND all six intervention margins >0.02.",
        "random": "Recompute preference and losses for all 20 balanced partitions of the same six units.",
        "limits": "Two families of synthetic probes; specificity is not evidence of semantic roles.",
    }
    report = {"protocol": protocol, "runs": {}, "summary": {}}
    prior = None
    for dt in (DT, DT / 2):
        rows, tables = {}, {}
        for name, seeds in COHORTS.items():
            cohort = {seed: experiment(seed, dt) for seed in seeds}
            rows.update(cohort)
            tables[name] = summarize(cohort)
            print(f"{name} dt={dt}: {len(seeds)} networks", flush=True)
        tables["all"] = summarize(rows)
        if prior is not None:
            report["step_refinement"] = paired_checks(prior, rows)
        report["runs"][dt] = prior = rows
        report["summary"][dt] = tables
        for key in ("learned", "initial", "same_initial", "same_learned", "scrambled", "live"):
            d = tables["all"][key]
            print(key, {k: round(d[k]["mean"], 5) for k in
                        ("retained", "specificity", "crossed_002", "joint", "random_joint")})
    report["follow_up"] = follow_up()
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
