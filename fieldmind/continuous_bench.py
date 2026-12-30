"""Six paired checks on the continuous FieldMind prototype.

Run: python -m fieldmind.continuous_bench. CPU, no training or model file writes.
All event times and exact matches are post-hoc measurements, never feedback.
Replay controls reuse the full run off-line: they isolate timing/direction,
not the cost of a deployable solver. Legacy has a different gradient and noise.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from pathlib import Path
from statistics import fmean

import torch
from torch import Tensor
from torch.nn.functional import normalize

from fieldmind.continuous import ContinuousField, FlowConfig, FlowTrace
from fieldmind.multibody import ALL_EDGES, TRIADS, MultiBodyBatch, generate_multibody_batch
from fieldmind.unified_kernel import FieldMindKernel


SEEDS = (7301, 7302, 7303, 7304, 7305)
SIZE, STEPS, DT = 60, 96, 0.125
OUTPUT = Path(__file__).with_name("continuous_results.json")


def mean(x: Tensor) -> float:
    return x.double().mean().item()


def exact(pred: Tensor, batch: MultiBodyBatch) -> float:
    return mean((pred == batch.y_star).all(-1))


def first_turn(probs: Tensor) -> Tensor:
    """First change of any slot winner from the initial assignment, capped at horizon."""
    ids = probs.argmax(-1)
    changed = (ids != ids[0]).any(-1)
    return torch.where(changed.any(0), changed.long().argmax(0), len(ids) - 1)


def local_minima(b: MultiBodyBatch) -> Tensor:
    """One-shot sanity baseline: minimize each incident factor over other slots.
    If minima already reveal the planted answer, the task is not a proof of reasoning.
    """
    cost = torch.zeros_like(b.h)
    for factors, indices in ((b.W, ALL_EDGES), (b.T, TRIADS)):
        for factor, slots in zip(factors.unbind(1), indices):
            for axis, slot in enumerate(slots, start=1):
                cost[:, slot] += factor.movedim(axis, 1).flatten(2).amin(-1)
    return cost.argmin(-1)


def balanced_batch(size: int, seed: int) -> MultiBodyBatch:
    """CPU control: every candidate ties in every single factor.

    Each slot independently permutes four colors. Edges require equal colors;
    each triple has exactly one compatible completion per pair of colors.
    The connected graph enforces one color throughout, and only color zero
    satisfies the triples on the diagonal. The unary cues are independent.
    """
    rng = torch.Generator().manual_seed(seed)
    colors = torch.rand((size, 6, 4), generator=rng).argsort(-1)
    h = 0.8 * torch.rand(colors.shape, generator=rng) - 0.4
    pairs = torch.stack([colors[:, i, :, None] == colors[:, j, None, :]
                         for i, j in ALL_EDGES], dim=1)
    triples = torch.stack([
        (colors[:, i, :, None, None] + colors[:, j, None, :, None]
         + colors[:, k, None, None, :]) % 4 == 0 for i, j, k in TRIADS
    ], dim=1)
    w = torch.where(pairs, -1.5, 1.1)
    t = torch.where(triples, -1.5, 1.1)
    return MultiBodyBatch(h=h, W=w, T=t, y_star=colors.argmin(-1), d_trap=h.argmax(-1),
                          W_min=w.amin((-1, -2)), T_min=t.amin((-1, -2, -3)), device=h.device)


def replay_controls(force: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Permute whole vectors in time within each case; separately randomize
    direction at fixed per-time, per-slot norm in the zero-mean subspace.
    """
    rng = torch.Generator().manual_seed(seed)
    order = torch.rand(force.shape[:2], generator=rng).argsort(dim=0)
    shuffled = force.gather(0, order[..., None, None].expand_as(force))
    z = torch.randn(force.shape, generator=rng)
    direction = normalize(z - z.mean(-1, keepdim=True), dim=-1)
    return shuffled, direction * force.norm(dim=-1, keepdim=True)


def compare(batch: MultiBodyBatch, seed: int, kernel: FieldMindKernel) -> tuple[dict, FlowTrace]:
    """1. Equal update count, same unary start and terminal scoring, no learned priors."""
    ref = kernel.deliberate_continuous(batch, STEPS, dt=DT, record=True)
    trace = ref["trace"]
    old = kernel.deliberate(batch, STEPS, seed=seed, use_cortex=False, use_hopfield=False)
    scores = {
        "initial": exact(trace.probabilities[0].argmax(-1), batch),
        "legacy": exact(old["pred"], batch),
        "continuous": exact(ref["pred"], batch),
        "one_pass_factor_minima": exact(local_minima(batch), batch),
    }
    for label, cfg in (("no_feedback", FlowConfig(gain=0)),
                       ("no_trend", FlowConfig(trend_weight=0)),
                       ("no_slow_load", FlowConfig(load_weight=0)),
                       ("no_trend_or_load", FlowConfig(trend_weight=0, load_weight=0))):
        state, _ = ContinuousField(batch, cfg).run(STEPS, DT)
        scores[label] = exact(state.logits.argmax(-1), batch)
    field = ContinuousField(batch)
    shuffled, random = replay_controls(trace.force, seed)
    for label, force in (("shuffled_time", shuffled), ("random_direction", random)):
        state, _ = field.run(STEPS, DT, replay=force)
        scores[label] = exact(state.logits.argmax(-1), batch)
    return scores, trace


def progress(field: ContinuousField, trace: FlowTrace) -> dict:
    """2. At t=1 fork the same state; remove only the recent tension trend.
    This tests the designed coupling, not spontaneous acquisition of a strategy.
    """
    snap = 8
    state, _ = field.run(snap, DT)
    flat = replace(state, reference=trace.tension[snap])
    _, control = field.run(32, DT, state=flat, record=True)
    real = trace.probabilities[snap:snap + 33]
    same = (real[0].argmax(-1) == trace.probabilities[0].argmax(-1)).all(-1)
    improved = trace.tension[snap].mean(-1) < trace.tension[0].mean(-1)
    return {
        "unchanged_winners_and_lower_tension": mean(same & improved),
        "mean_force_observed": mean(trace.force[snap].norm(dim=-1)),
        "mean_force_flat_reference": mean(control.force[0].norm(dim=-1)),
        "turn_delay_observed": DT * mean(first_turn(real)),
        "turn_delay_flat_reference": DT * mean(first_turn(control.probabilities)),
    }


def fluctuation(trace: FlowTrace) -> dict:
    """3. Measure non-monotonicity via excess variation, not a period detector."""
    x = trace.tension.mean(dim=-1)
    excess = x.diff(dim=0).abs().sum(0) - (x[-1] - x[0]).abs()
    return {
        "mean_excess_tension_variation": mean(excess),
        "nonmonotone_rate_at_0.01": mean(excess > 0.01),
        "mean_peak_force": mean(trace.force.norm(dim=-1).mean(-1).amax(0)),
        "mean_final_force": mean(trace.force[-1].norm(dim=-1)),
    }


def switch(field: ContinuousField, other: ContinuousField, trace: FlowTrace) -> dict:
    """4. A12 -> B12 -> A12. Freeze the A workspace and let its occupancy
    decay off-task. Only the scalar load moves between unrelated workspaces.
    Compare A24 (same A work), A36 (same total work), and a passive pause.
    """
    n = 12
    a, _ = field.run(n, DT)
    b, _ = other.run(n, DT, state=other.start(load=a.load))
    inactive = a.activity * math.exp(-n * DT / field.config.tau_activity)
    passive = a.load * math.exp(-n * DT / field.config.tau_load)
    results = {}
    for label, load in (("switch_B", b.load), ("rest", passive)):
        returning = replace(a, activity=inactive, load=load)
        final, _ = field.run(n, DT, state=returning)
        results[label] = exact(final.logits.argmax(-1), field.batch)
    for length in (2*n, 3*n):
        results[f"uninterrupted_A{length}"] = exact(trace.probabilities[length].argmax(-1), field.batch)
    return results


def history(field: ContinuousField, other: ContinuousField, trace: FlowTrace) -> dict:
    """5. Same fresh target, with vs without a scalar left by another task."""
    prior, _ = other.run(12, DT)
    _, warm = field.run(STEPS, DT, state=field.start(load=prior.load), record=True)
    p, q = trace.probabilities, warm.probabilities
    return {
        "initial_probability_gap": mean((q[0] - p[0]).abs()),
        "mean_context": mean(prior.load),
        "mean_path_gap": mean((q - p).abs()),
        "different_turn_time_rate": mean(first_turn(p) != first_turn(q)),
        "cold_at_24": exact(p[24].argmax(-1), field.batch),
        "warm_at_24": exact(q[24].argmax(-1), field.batch),
        "warm_final": exact(q[-1].argmax(-1), field.batch),
    }


def hit_diagnostics(probs: Tensor, batch: MultiBodyBatch) -> dict:
    """Offline: all slots match simultaneously, not just individual winners."""
    hit = (probs.argmax(-1) == batch.y_star).all(-1)
    ever = hit.any(0)
    return {
        "ever_correct": mean(ever),
        "never_correct": mean(~ever),
        "correct_then_lost": mean(ever & ~hit[-1]),
        "ever_left_correct": mean((hit[:-1] & ~hit[1:]).any(0)),
    }


def resolution(field: ContinuousField, trace: FlowTrace, *, refine: bool = False) -> dict:
    """6. Compare both trajectories on the same simulated time grid."""
    _, fine = field.run(2 * STEPS, DT / 2, record=True)
    p, q = trace.probabilities, fine.probabilities
    coarse_idx, fine_idx = first_turn(p), first_turn(q)
    result = {
        **hit_diagnostics(p, field.batch),
        "coarse_turn_step": mean(coarse_idx), "fine_turn_step": mean(fine_idx),
        "coarse_turn_time": DT * mean(coarse_idx), "fine_turn_time": DT / 2 * mean(fine_idx),
        "mean_abs_turn_time_gap": DT * mean((coarse_idx - fine_idx / 2).abs()),
        "mean_path_gap": mean((p - q[::2]).abs()),
        "fine_exact": exact(q[-1].argmax(-1), field.batch),
        "terminal_agreement": mean((p[-1].argmax(-1) == q[-1].argmax(-1)).all(-1)),
    }
    if refine:
        _, finer = field.run(4 * STEPS, DT / 4, record=True)
        r = finer.probabilities
        result.update({
            "quarter_dt_exact": exact(r[-1].argmax(-1), field.batch),
            "half_vs_quarter_path_gap": mean((q - r[::2]).abs()),
            "half_vs_quarter_agreement": mean((q[-1].argmax(-1) == r[-1].argmax(-1)).all(-1)),
        })
    return result


def run_seed(seed: int) -> dict:
    cpu = torch.device("cpu")
    kernel = FieldMindKernel(cpu)
    batch = generate_multibody_batch(SIZE, seed, cpu)
    other = ContinuousField(generate_multibody_batch(SIZE, seed + 10000, cpu))
    field = ContinuousField(batch)
    scores, trace = compare(batch, seed, kernel)
    stronger, _ = compare(replace(batch, h=batch.h * 1.5), seed, kernel)
    tied = balanced_batch(SIZE, seed + 20000)
    tied_scores, tied_trace = compare(tied, seed, kernel)
    return {
        "terminal_exact": scores,
        "stronger_cues_exact": stronger,
        "balanced_exact": tied_scores,
        "balanced_resolution": resolution(ContinuousField(tied), tied_trace, refine=True),
        "progress": progress(field, trace),
        "fluctuation": fluctuation(trace),
        "switch": switch(field, other, trace),
        "history": history(field, other, trace),
        "resolution": resolution(field, trace),
    }


def main():
    torch.set_num_threads(1)
    runs = {}
    for seed in SEEDS:
        runs[seed] = run_seed(seed)
        print(f"seed={seed}", runs[seed]["terminal_exact"], flush=True)
    summary = {section: {k: round(fmean(run[section][k] for run in runs.values()), 6)
                         for k in metrics} for section, metrics in runs[SEEDS[0]].items()}
    report = {
        "protocol": {
            "torch": torch.__version__, "device": "cpu", "seeds": SEEDS,
            "per_seed": SIZE, "steps": STEPS, "dt": DT, "config": asdict(FlowConfig()),
            "score": "All slots correct at horizon, no best-of-path or learned priors.",
            "budget": "Same gradient call count, not wall time. Offline replays reuse the intact trace.",
            "controls": "Legacy also differs in gradient and noise; one_pass_factor_minima uses no updates.",
            "stronger_cues": "Paired perturbation, h multiplied by 1.5, not additional independent tasks.",
            "balanced": "Extra task after observing local shortcut. Seed + 20000, all conditional minima tied, same config.",
            "switch": "A12, B12 or passive rest, A12. Off-task activity decays; only load transfers.",
            "history": "B12 then fresh A with scalar load vs fresh A with zero load.",
            "resolution": "96 vs 192 updates, simulation horizon 12. Turn = first changed winner, capped at horizon.",
            "diagnostics": "Hits scored after simulation on the 96-step grid only; balanced also compared with 384 updates.",
        },
        "mean": summary, "by_seed": runs,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
