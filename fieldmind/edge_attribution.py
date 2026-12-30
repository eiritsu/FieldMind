"""Paired edge-write/leak attribution, before any new synaptic mechanism.
Run with python -m fieldmind.edge_attribution. All probes are disposable.
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from fieldmind.collective import State
from fieldmind.heterogeneity import VariableNetwork
from fieldmind.specialization import (
    COHORTS, FRESH, HALF, UNITS, amplitudes, assay, continue_history, discover, world,
)

SEEDS = COHORTS["first"] + COHORTS["repeat"] + FRESH
STEPS = (0.125, 0.0625)
OUTPUT = Path(__file__).with_name("edge_attribution_results.json")


@dataclass(frozen=True, kw_only=True)
class SplitNetwork(VariableNetwork):
    write: bool = True
    leak: bool = True
    center: str = "raw"

    def rate(self, s, drive, learn_edges=True, learn_gain=True):
        d = super().rate(s, drive, learn_edges, learn_gain)
        if not learn_edges or (self.write and self.leak and self.center == "raw"):
            return d
        target = self.contacts * np.outer(s.x, s.x)
        if self.center != "raw":
            # Nonlocal norm matching and spatial centering are diagnostic controls
            # only; they are not used by the candidate synapse.
            if self.center == "temporal":
                z = s.x - s.a
            elif self.center == "spatial":
                z = s.x - s.x.mean()
            else:
                raise ValueError(self.center)
            centered = self.contacts * np.outer(z, z)
            target = centered * (np.linalg.norm(target) / max(np.linalg.norm(centered), 1e-12))
        dw = (self.write * target - self.leak * s.w) / self.law.tau_edge
        return replace(d, w=dw * self.traits.plasticity[:, None])


def checkpoint(seed, dt):
    net, start = SplitNetwork.random(seed)
    w = world(seed)
    mid = continue_history(net, start, w.stream[:HALF], w.gaps[:HALF], dt)
    ids, pref = discover(net, mid, w, dt)
    return net, w, mid, ids, pref


def common(net, s: State, w, dt):
    """Uniform spatial mode is not the same statistic as principal energy."""
    y = net.probe(s, w.test, np.ones((1, UNITS)), dt)
    r = y[0, round(1 / dt):, :, :][:, :, w.candidates].reshape(-1, len(w.candidates))
    gram = r.T @ r
    energy = float(np.trace(gram)) + 1e-15
    a, b = amplitudes(y)[0][:, w.candidates]
    return {"uniform": float(gram.mean() * len(gram) / energy),
            "top": float(np.linalg.eigvalsh(gram)[-1] / energy),
            "ab_cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15)),
            "plastic_norm": float(np.linalg.norm(s.w))}


def decompose(cells, name):
    z, h, d, b = (cells[key][name] for key in ("off", "write", "leak", "both"))
    # Positive shares = loss relative to the updates-off condition. No clipping.
    return {"write_loss": 0.5 * (z - h + d - b), "leak_loss": 0.5 * (z - d + h - b),
            "loss": z - b, "interaction_on_outcome": b - h - d + z}


def attribute(seed, dt):
    net, w, mid, ids, pref = checkpoint(seed, dt)
    rows = {}
    for label, model in (("off", replace(net, write=False, leak=False)),
                         ("write", replace(net, leak=False)), ("leak", replace(net, write=False)),
                         ("both", net), ("temporal", replace(net, center="temporal")),
                         ("spatial", replace(net, center="spatial"))):
        end = continue_history(model, mid, w.stream[HALF:], w.gaps[HALF:], dt)
        r, _ = assay(net, end, w, dt, ids, pref)
        rows[label] = {k: r[k] for k in ("retained", "test_gap", "joint", "specificity")}
        rows[label].update(common(net, end, w, dt))
    rows["retention_loss"] = decompose(rows, "retained")
    rows["gap_loss"] = decompose(rows, "test_gap")
    return rows


def interval(x):
    """Percentile CI for the graph mean. Resample already-paired contrasts."""
    a = np.asarray(x, dtype=float)
    draws = np.random.default_rng(81720).choice(a, (10000, len(a)), replace=True)
    return [float(a.mean()), *np.quantile(draws.mean(axis=1), [.025, .975]).tolist()]


def main():
    output = {"runs": {}, "summary": {}, "numpy": np.__version__,
              "protocol": "Pulse 24 fork; gain always on. Centered targets match raw instantaneous masked norm."}
    for dt in STEPS:
        rows = {seed: attribute(seed, dt) for seed in SEEDS}
        output["runs"][dt] = rows
        table = {name: {k: float(np.mean([r[name][k] for r in rows.values()])) for k in vals}
                 for name, vals in rows[SEEDS[0]].items()}
        intervals = {name: {k: interval([r[name][k] for r in rows.values()]) for k in table[name]}
                     for name in ("retention_loss", "gap_loss")}
        for name in ("temporal", "spatial"):
            intervals[name + "_minus_both"] = {
                k: interval([r[name][k] - r["both"][k] for r in rows.values()])
                for k in ("test_gap", "retained", "top", "uniform", "ab_cosine")}
        output["summary"][dt] = {"means": table, "mean_lo_hi": intervals}
        print(dt, {k: round(v["retained"] * len(rows)) for k, v in table.items() if "retained" in v},
              table["retention_loss"], flush=True)
    OUTPUT.write_text(json.dumps(output, allow_nan=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
