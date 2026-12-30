"""Second-stage ODE interventions. python -m fieldmind.synapse_lab"""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from fieldmind.edge_attribution import SEEDS, STEPS, interval
from fieldmind.heterogeneity import VariableNetwork
from fieldmind.specialization import (
    HALF, UNITS, VIEWS, amplitudes, discover, intervention, world,
)
from fieldmind.synapse import ARMS, Field, mobility, prefix, tile

OUTPUT = Path(__file__).with_name("synapse_results.json")
DEEP = ("full", "original", "yoked", "gain", "frozen", "no_mobility")


def lesions(*groups):
    masks = np.ones((len(groups) + 1, UNITS))
    for i, ids in enumerate(groups, 1):
        masks[i, ids] = 0
    return masks


def score(net, state, w, dt, ids, pref):
    y = amplitudes(net.probe(state, w.test, lesions(*ids), dt))
    a, b = ids
    dif = y[0, 0] - y[0, 1]
    retained = pref[a].mean() > 0 > pref[b].mean() and dif[a].mean() > 0 > dif[b].mean()
    stats, _, _ = intervention(y, w.observers)
    return {"retained": int(retained), "test_gap": float(dif[a].mean() - dif[b].mean()),
            "joint": int(retained and stats["crossed_002"]), "specificity": stats["specificity"]}


def new_patterns(w, seed):
    """Two orthogonal novel prototypes; A, B, C and D use identical ports."""
    rng = np.random.default_rng(seed + 360000)
    i = np.arange(8)
    basis = np.stack([1 - 2 * ((i >> k) & 1) for k in range(3)]).astype(float)
    basis = np.vstack((basis, basis[0] * basis[1] * basis[2]))
    proto = np.zeros((2, UNITS))
    proto[:, w.ports] = 1.2 * basis[2:]
    signs = np.concatenate([rng.permutation([1., -1.]) for _ in range(6)])
    history = proto[:, None, :] * signs[None, :, None]
    # Two independent sets of C and D probe variants. Same energy, no A/B component.
    noise = rng.normal(size=(2, VIEWS * 2, 8))
    noise -= noise.mean(axis=-1, keepdims=True)
    noise -= (noise @ basis.T) @ basis / 8
    noise *= np.sqrt(8) / np.linalg.norm(noise, axis=-1, keepdims=True)
    test = np.zeros((2, VIEWS * 2, UNITS))
    test[:, :, w.ports] = 1.2 * (basis[2:].repeat(VIEWS, axis=0) + 0.35 * noise) / np.sqrt(1.1225)
    return history, test


def novel_preference(net, s, w, probes, dt):
    y = net.probe(s, probes.reshape(-1, UNITS), lesions(), dt)
    post = y[0, round(1 / dt):, :, :][:, :, w.observers]
    rms = np.sqrt(np.mean(post.reshape(len(post), 2, 2, VIEWS, -1)**2, axis=(0, 3, 4)))
    return (rms[:, 0] - rms[:, 1]) / (rms.sum(axis=1) + 1e-12)


def swap_back(left, right, mask):
    """Delete just the between-history difference on these edges; b unchanged."""
    w = (left.w + right.w) * 0.5
    return [replace(s, w=np.where(mask, w, s.w)) for s in (left, right)]


def novel(net, field, start, w, seed, dt, ids, pref):
    history, probes = new_patterns(w, seed)
    stops = []
    for pattern in history:
        s = field.advance(start, pattern, w.gaps[-len(pattern):], dt)
        # A real unforced interval with learning still active.
        s = field.advance(s, np.zeros((1, UNITS)), [15.], dt)
        stops.append(s)
    data = {}
    for name in DEEP:
        states = [s.state(name) for s in stops]
        def contrast(pair):
            c, d = (novel_preference(net, s, w, probes, dt) for s in pair)
            return (c - d) * 0.5
        signal = contrast(states)
        old = [score(net, s, w, dt, ids, pref) for s in states]
        data[name] = {"trace": float(signal.mean()), "split_product": float(np.prod(signal)),
                      "trace_split": signal.tolist(),
                      "ab_after_both": int(all(r["retained"] for r in old)),
                      "ab_joint_after_both": int(all(r["joint"] for r in old)),
                      "edge_change": float(np.linalg.norm(states[0].w - states[1].w))}
        if name in ("full", "yoked"):
            # Within each receiver, same number of more/less mobile contacts.
            # Ranking measured BEFORE new experience; no post-treatment selection.
            m = mobility(start.consistency[ARMS.index(name)])
            low, high = np.zeros_like(m, dtype=bool), np.zeros_like(m, dtype=bool)
            for i, row in enumerate(field.mask):
                j = np.flatnonzero(row)
                j = j[np.argsort(m[i, j])]
                k = len(j) // 2
                if k:
                    low[i, j[:k]], high[i, j[-k:]] = True, True
            for label, mask in (("high", high), ("low", low)):
                after = contrast(swap_back(*states, mask))
                data[name]["lost_" + label] = float(signal.mean() - after.mean())
            data[name]["high_minus_low"] = data[name]["lost_high"] - data[name]["lost_low"]
    return data


def geometry(y):
    """Eight items, not just two centroids; return all 28 inter-item distances."""
    r = y.reshape(len(y), -1)
    i, j = np.triu_indices(len(r), 1)
    return np.sqrt(np.mean((r[i] - r[j])**2, axis=1))


def corr(x, y):
    a, b = x - x.mean(), y - y.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-15))


def transfer(net, states, w, dt, old, pref, seed):
    """Discovery uses w.discover only; losses below use disjoint w.test variants.
    Compare unique leavers with unique arrivals; shared units never get credit.
    """
    new, last_pref = discover(net, states[-1], w, dt)
    rng = np.random.default_rng(seed + 440000)
    groups = [new] + [rng.permutation(w.candidates)[:6].reshape(2, 3) for _ in range(8)]
    masks = [*old]
    valid = []
    for fresh in groups:
        # Only same-role overlap allowed: opposing switches are ambiguous.
        ok = all(not set(old[k]) & set(fresh[1 - k]) for k in range(2))
        leaves = [np.setdiff1d(a, fresh) for a in old]
        arrivals = [np.setdiff1d(a, old) for a in fresh]
        valid.append(ok and all(len(g) > 0 for g in leaves + arrivals))
        masks.extend([*fresh, *leaves, *arrivals])
    series, distances, ab, delta = [], [], [], []
    for state in states:
        y = net.probe(state, w.test, lesions(*masks), dt)
        p = y[0, round(1 / dt):].transpose(1, 0, 2)[:, :, w.observers]
        distances.append(geometry(p))
        amps = amplitudes(y)
        delta.append(amps[0, 0] - amps[0, 1])
        base = np.sqrt(np.mean(amps[:, :, w.observers]**2, axis=-1))
        series.append((base[0] - base[1:]) / (base[0] + base[1:] + 1e-12))
        u = p[:VIEWS].mean(0) - p[VIEWS:].mean(0)
        ab.append(float(np.sqrt(np.mean(u**2))))
    loss = np.array(series)
    rho = [corr(distances[0], d) for d in distances[1:]]
    ratio = min(ab) / max(ab[0], 1e-12)
    continuous = min(rho) >= 0.8 and ratio >= 0.5 and ab[0] > 1e-8
    def selective(m):
        return bool(np.all(np.diag(m) > 0.02) and min(m[0, 0], m[1, 1]) > max(m[0, 1], m[1, 0]) + 0.02)
    def opposite(d, ids):
        return bool(d[ids[0]].mean() > 0 > d[ids[1]].mean())
    before = opposite(pref, old) and opposite(delta[0], old) and selective(loss[0, :2])
    dropped = before and not opposite(delta[-1], old)
    hits = []
    for j, fresh in enumerate(groups):
        k = 2 + 6 * j
        end_ok = opposite(last_pref, fresh) and opposite(delta[-1], fresh) and selective(loss[-1, k:k + 2])
        leaving = loss[:, k+2:k+4]
        arriving = loss[:, k+4:k+6]
        advantage = (leaving - arriving).diagonal(axis1=1, axis2=2)
        crossover = (valid[j] and selective(leaving[0]) and selective(arriving[-1])
                     and np.all(advantage[0] > 0.02) and np.all(advantage[-1] < -0.02))
        if j == 0:
            detail = {"old_ids": old.tolist(), "new_ids": new.tolist(),
                      "old_causal": int(before), "old_dropped": int(dropped),
                      "reselected_causal": int(dropped and end_ok), "geometry": rho,
                      "separation_ratio": ratio, "continuous": int(continuous),
                      "crossover": int(dropped and end_ok and crossover),
                      "leaving_loss": leaving.tolist(), "arriving_loss": arriving.tolist()}
        hits.append(int(dropped and end_ok and crossover and continuous))
    return {**detail, "transfer": hits[0], "random_transfer": float(np.mean(hits[1:]))}


def run(seed, dt):
    net, start = VariableNetwork.random(seed)
    w = world(seed)
    mid, aux = prefix(net, start, w.stream[:HALF], w.gaps[:HALF], dt)
    ids, pref = discover(net, mid, w, dt)
    field = Field(net)
    batch = tile(mid, aux, len(ARMS))
    points = [batch]
    for i in (HALF, HALF + 12):
        batch = field.advance(batch, w.stream[i:i+12], w.gaps[i:i+12], dt)
        points.append(batch)
    results = {}
    for name in ARMS:
        end = batch.state(name)
        r = score(net, end, w, dt, ids, pref)
        r["displacement"] = float(np.linalg.norm(end.w - mid.w))
        results[name] = r
    drift = {k: transfer(net, [p.state(k) for p in points], w, dt, ids, pref, seed)
             for k in ("original", "full")}
    new = novel(net, field, batch, w, seed, dt, ids, pref)
    for k, row in new.items():
        row["retained_all"] = row["ab_after_both"] * results[k]["retained"]
        row["joint_all"] = row["ab_joint_after_both"] * results[k]["joint"]
    return {"ab": results, "novel": new, "transfer": drift}


def summarize(rows):
    report = {}
    for section, entries in rows[0].items():
        table = {}
        for arm, values in entries.items():
            table[arm] = {key: float(np.mean([r[section][arm][key] for r in rows]))
                          for key, x in values.items() if not isinstance(x, list)}
        report[section] = table
    report["paired_ci"] = {}
    for section, keys in (("ab", ("retained", "test_gap", "joint")),
                          ("novel", ("trace", "split_product", "retained_all", "joint_all"))):
        for k in report[section]:
            if k != "full":
                report["paired_ci"][section + "_full_minus_" + k] = {
                    key: interval([r[section]["full"][key] - r[section][k][key] for r in rows])
                    for key in keys}
    report["path_ci"] = {k: interval([r["novel"][k]["high_minus_low"] for r in rows])
                         for k in ("full", "yoked")}
    return report


def main():
    report = {"protocol": {"seeds": SEEDS, "dt": STEPS, "numpy": np.__version__,
              "arms": ARMS, "main": "Same 24-pulse prefix. Continue AB to 48; follow with C vs D twins.",
              "novel": "12 pulses, then last gap and 15 more time units; probe only portable parameters.",
              "transfer": "Pulses 24/36/48. Crossed lesions exclude shared members; 8 random new groups.",
              "ci": "Graph-paired mean, 2.5th and 97.5th percentiles, 10000 bootstrap samples."},
              "runs": {}, "summary": {}}
    for dt in STEPS:
        rows = {}
        for i, seed in enumerate(SEEDS, 1):
            rows[seed] = run(seed, dt)
            if i % 20 == 0:
                print(f"dt={dt} {i} graphs complete", flush=True)
        report["runs"][dt] = rows
        summary = summarize(list(rows.values()))
        report["summary"][dt] = summary
        print({k: round(v["retained"] * len(rows)) for k, v in summary["ab"].items()}, flush=True)
    OUTPUT.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
