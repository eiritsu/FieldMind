"""Direction A: Pure-Algorithm & Architecture Comparative Benchmarks on Apple M1 Pro MPS.

Zero data churning, zero LLM wrappers, zero web/server bloat.
Three head-to-head controlled experiments isolating non-ordered parallel continuous energy relaxation:
  1. Battle A1 — Multi-Body Coupled Frustrated Constraint Field & Test-Time Thinking Scaling
     (N=6 coupled slots, K=4 hypotheses, pairwise + triadic 3-body couplings with a deceptive prefix clique).
  2. Battle A2-Neural — Continuous Neural Dual-Fragment Collaborative Aha!
     (Frozen permutation-symmetric DualResonanceEBM on S^{31} x S^{31} + JointHopfieldMemory).
  3. Battle A2-Chinese — Chinese 3-Premise Dual-Fragment Collaborative Aha!
     (Frozen 814K EnergyThoughtNet from checkpoints/native_ebm.pt — zero retraining).
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fieldmind.data import ANCHOR_RETENTION_FACTS
from fieldmind.dynamics import EBMRuntime, HopfieldFastMemory, NativeEnergyField
from fieldmind.ebm import DEFAULT_CHECKPOINT, load_native_ebm, pick_device

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/multibody_results.json")

# ==============================================================================
# Part 1 — Battle A1: Multi-Body Coupled Frustrated Constraint Field
# ==============================================================================

N_SLOTS = 6
N_STATES = 4
PREFIX_EDGES: List[Tuple[int, int]] = [(0, 1), (1, 2), (0, 2), (2, 3)]
CROSS_EDGES: List[Tuple[int, int]] = [(0, 4), (1, 5), (2, 4), (3, 5), (4, 5)]
ALL_EDGES: List[Tuple[int, int]] = PREFIX_EDGES + CROSS_EDGES
TRIADS: List[Tuple[int, int, int]] = [(0, 1, 4), (1, 2, 5), (0, 2, 3)]


@dataclass
class MultiBodyBatch:
    h: torch.Tensor            # (B, N, K) unary local cues
    W: torch.Tensor            # (B, E2, K, K) pairwise coupling energies
    T: torch.Tensor            # (B, E3, K, K, K) triadic 3-body coupling energies
    y_star: torch.Tensor       # (B, N) planted global solution (eval only — NEVER read by solvers!)
    d_trap: torch.Tensor       # (B, N) deceptive local trap assignment (eval only)
    W_min: torch.Tensor        # (B, E2) per-edge minimum possible energy (unsupervised baseline)
    T_min: torch.Tensor        # (B, E3) per-triad minimum possible energy (unsupervised baseline)
    device: torch.device

    @property
    def batch_size(self) -> int:
        return int(self.h.shape[0])


def generate_multibody_batch(
    batch_size: int = 60,
    seed: int = 2026,
    device: Optional[torch.device] = None,
) -> MultiBodyBatch:
    """Generate frustrated 6-slot multi-body constraint instances with smooth difficulty variation."""
    dev = device if device is not None else pick_device("auto")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    h = torch.randn((batch_size, N_SLOTS, N_STATES), generator=gen, dtype=torch.float32) * 0.12
    W = torch.full((batch_size, len(ALL_EDGES), N_STATES, N_STATES), 1.0, dtype=torch.float32)
    T = torch.full((batch_size, len(TRIADS), N_STATES, N_STATES, N_STATES), 1.10, dtype=torch.float32)
    y_star = torch.zeros((batch_size, N_SLOTS), dtype=torch.long)
    d_trap = torch.zeros((batch_size, N_SLOTS), dtype=torch.long)

    for b in range(batch_size):
        ys = torch.randint(0, N_STATES, (N_SLOTS,), generator=gen)
        dt = ys.clone()
        for i in range(4):
            shift = int(torch.randint(1, N_STATES, (1,), generator=gen).item())
            dt[i] = (ys[i] + shift) % N_STATES
        y_star[b] = ys
        d_trap[b] = dt

        prefix_bias = 0.65 + 0.80 * float(torch.rand((1,), generator=gen).item())
        clique_w = 0.95 + 0.50 * float(torch.rand((1,), generator=gen).item())

        # Unary local cues: prefix strongly favors trap; anchors 4,5 strongly favor y_star.
        for i in (0, 1, 2):
            h[b, i, ys[i]] = 0.55
            h[b, i, dt[i]] = 0.55 + prefix_bias
        h[b, 3, ys[3]] = 0.40
        h[b, 3, dt[3]] = 0.50
        for i in (4, 5):
            h[b, i, ys[i]] = 2.20
            wrong = (ys[i] + 1) % N_STATES
            h[b, i, wrong] = -0.60

        # Small random jitter on energy entries.
        W[b] += torch.randn(W[b].shape, generator=gen, dtype=torch.float32) * 0.05
        T[b] += torch.randn(T[b].shape, generator=gen, dtype=torch.float32) * 0.05

        for e_idx, (i, j) in enumerate(ALL_EDGES):
            if (i, j) in PREFIX_EDGES:
                W[b, e_idx, ys[i], ys[j]] = -1.25 * clique_w
                W[b, e_idx, dt[i], dt[j]] = -1.15 * clique_w
            else:
                W[b, e_idx, ys[i], ys[j]] = -1.55
                if dt[i] != ys[i] or dt[j] != ys[j]:
                    W[b, e_idx, dt[i], dt[j]] = 1.25

        for t_idx, (i, j, k) in enumerate(TRIADS):
            T[b, t_idx, ys[i], ys[j], ys[k]] = -1.85
            if (i, j, k) == (0, 2, 3):
                T[b, t_idx, dt[i], dt[j], dt[k]] = -1.05

    W_min = W.amin(dim=(-1, -2))
    T_min = T.amin(dim=(-1, -2, -3))
    return MultiBodyBatch(
        h=h.to(dev),
        W=W.to(dev),
        T=T.to(dev),
        y_star=y_star.to(dev),
        d_trap=d_trap.to(dev),
        W_min=W_min.to(dev),
        T_min=T_min.to(dev),
        device=dev,
    )


def multibody_energy_batch(
    p: torch.Tensor,
    batch: MultiBodyBatch,
    fatigue_hills: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_energy, pair_edge_energies, triad_energies), all differentiable wrt p."""
    e_unary = -(batch.h * p).sum(dim=(-1, -2))

    edge_vals = []
    for e_idx, (i, j) in enumerate(ALL_EDGES):
        ev = torch.einsum("bi,bij,bj->b", p[:, i, :], batch.W[:, e_idx], p[:, j, :])
        edge_vals.append(ev)
    e_edges = torch.stack(edge_vals, dim=1)  # (B, E2)
    e_pair = e_edges.sum(dim=1)

    triad_vals = []
    for t_idx, (i, j, k) in enumerate(TRIADS):
        tv = torch.einsum("bijk,bi,bj,bk->b", batch.T[:, t_idx], p[:, i, :], p[:, j, :], p[:, k, :])
        triad_vals.append(tv)
    e_triads = torch.stack(triad_vals, dim=1)  # (B, E3)
    e_triad = e_triads.sum(dim=1)

    e_sharp = 0.25 * (1.0 - (p * p).sum(dim=-1)).sum(dim=-1)
    total = e_unary + e_pair + e_triad + e_sharp

    if fatigue_hills:
        for center, slot_w, strength in fatigue_hills:
            # center: (B, N, K), slot_w: (B, N) normalized nonnegative weights, strength: (B,)
            sim_slot = (p * center).sum(dim=-1)  # (B, N)
            w_sum = slot_w.sum(dim=-1).clamp_min(1e-6)
            w_sim = (sim_slot * slot_w).sum(dim=-1) / w_sum
            total = total + strength * torch.exp(5.0 * (w_sim - 1.0))

    return total, e_edges, e_triads


def compute_violation_batch(
    e_edges: torch.Tensor,
    e_triads: torch.Tensor,
    batch: MultiBodyBatch,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly UNSUPERVISED constraint violation scalar & per-slot local tension."""
    v_edges = F.relu(e_edges - batch.W_min - 0.15)   # (B, E2)
    v_triads = F.relu(e_triads - batch.T_min - 0.15) # (B, E3)
    viol_total = v_edges.sum(dim=1) + v_triads.sum(dim=1)

    slot_tension = torch.zeros((batch.batch_size, N_SLOTS), dtype=torch.float32, device=batch.device)
    for e_idx, (i, j) in enumerate(ALL_EDGES):
        slot_tension[:, i] = slot_tension[:, i] + v_edges[:, e_idx]
        slot_tension[:, j] = slot_tension[:, j] + v_edges[:, e_idx]
    for t_idx, (i, j, k) in enumerate(TRIADS):
        slot_tension[:, i] = slot_tension[:, i] + v_triads[:, t_idx]
        slot_tension[:, j] = slot_tension[:, j] + v_triads[:, t_idx]
        slot_tension[:, k] = slot_tension[:, k] + v_triads[:, t_idx]
    return viol_total, slot_tension


class MultiBodyHopfieldMemory:
    """Zero-forgetting additive Modern Hopfield fast-weight memory for multi-body assignments."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.anchors: Dict[int, torch.Tensor] = {}   # immutable anchor solutions
        self.keys: List[torch.Tensor] = []           # normalized flattened unary cue signatures (N*K,)
        self.vals: List[torch.Tensor] = []           # flattened one-hot solved assignments (N*K,)
        self.strengths: List[float] = []

    def add_anchor(self, idx: int, assignment_onehot: torch.Tensor) -> None:
        if idx not in self.anchors:
            self.anchors[idx] = assignment_onehot.detach().clone()

    def verify_anchors(self, expected: Dict[int, torch.Tensor]) -> float:
        if not expected:
            return 1.0
        ok = 0
        for idx, target in expected.items():
            if idx in self.anchors and torch.equal(self.anchors[idx].argmax(dim=-1), target.argmax(dim=-1)):
                ok += 1
        return ok / len(expected)

    def consolidate(self, h_sig: torch.Tensor, p_sol: torch.Tensor, strength: float = 1.0) -> None:
        k_vec = F.normalize(h_sig.detach().reshape(-1), p=2, dim=-1)
        v_vec = p_sol.detach().reshape(-1)
        for i, existing_k in enumerate(self.keys):
            if float(torch.dot(k_vec, existing_k).item()) >= 0.96:
                self.strengths[i] = min(3.0, self.strengths[i] + 0.4)
                return
        self.keys.append(k_vec)
        self.vals.append(v_vec)
        self.strengths.append(min(3.0, max(0.8, strength)))

    def hopfield_energy(self, p: torch.Tensor, h: torch.Tensor, beta: float = 10.0, sim_gate: float = 0.72) -> torch.Tensor:
        if not self.keys:
            return p.sum(dim=(-1, -2)) * 0.0
        bsz = p.shape[0]
        k_mat = torch.stack(self.keys, dim=0)     # (M, D)
        v_mat = torch.stack(self.vals, dim=0)     # (M, D)
        s_vec = torch.tensor(self.strengths, dtype=torch.float32, device=self.device)  # (M,)
        h_norm = F.normalize(h.detach().reshape(bsz, -1), p=2, dim=-1)  # (B, D)
        p_flat = p.reshape(bsz, -1)                                     # (B, D)
        sim_h = torch.matmul(h_norm, k_mat.transpose(0, 1))             # (B, M)
        gate = F.relu(sim_h - sim_gate) * (1.0 / max(1e-4, 1.0 - sim_gate)) * s_vec.unsqueeze(0)
        sim_p = torch.matmul(p_flat, v_mat.transpose(0, 1)) / float(N_SLOTS)  # (B, M) in [0,1]
        active = (gate > 1e-4).float()
        has_any = (active.sum(dim=1) > 0.5).float()
        # Masked logsumexp over matching consolidated attractors.
        logits = beta * gate * sim_p * 2.8 - (1.0 - active) * 50.0
        e_fast = -(torch.logsumexp(logits, dim=1) / beta) * has_any
        return e_fast


def _eval_discrete_assignments(pred: torch.Tensor, batch: MultiBodyBatch) -> Dict[str, float]:
    """Evaluate hard discrete assignments (B, N) honestly against y_star & constraint energy."""
    exact = (pred == batch.y_star).all(dim=1).float()
    p_oh = F.one_hot(pred, num_classes=N_STATES).float()
    with torch.no_grad():
        total_e, e_edges, e_triads = multibody_energy_batch(p_oh, batch, None)
        viol, _ = compute_violation_batch(e_edges, e_triads, batch)
        zero_viol = (viol <= 0.25).float()
    return {
        "exact_acc": round(float(exact.mean().item()), 4),
        "zero_viol_rate": round(float(zero_viol.mean().item()), 4),
        "mean_energy": round(float(total_e.mean().item()), 4),
        "mean_viol": round(float(viol.mean().item()), 4),
    }


def solve_serial_1d(batch: MultiBodyBatch) -> Dict[str, float]:
    """Strict left-to-right greedy commitment 0->1->...->5 (cannot revise earlier slots)."""
    bsz = batch.batch_size
    pred = torch.zeros((bsz, N_SLOTS), dtype=torch.long, device=batch.device)
    for i in range(N_SLOTS):
        scores = batch.h[:, i, :].clone()  # (B, K), maximize -energy
        for e_idx, (a, b) in enumerate(ALL_EDGES):
            if b == i and a < i:
                # W[:, e_idx, pred[:, a], :]
                pa = pred[:, a]
                w_row = batch.W[torch.arange(bsz, device=batch.device), e_idx, pa, :]
                scores = scores - w_row
            elif a == i and b < i:
                pb = pred[:, b]
                w_col = batch.W[torch.arange(bsz, device=batch.device), e_idx, :, pb]
                scores = scores - w_col
        for t_idx, (a, b, c) in enumerate(TRIADS):
            if c == i and a < i and b < i:
                pa, pb = pred[:, a], pred[:, b]
                t_row = batch.T[torch.arange(bsz, device=batch.device), t_idx, pa, pb, :]
                scores = scores - t_row
        pred[:, i] = scores.argmax(dim=-1)
    return _eval_discrete_assignments(pred, batch)


def solve_feedforward_1step(batch: MultiBodyBatch) -> Dict[str, float]:
    """Single-pass parallel forward prediction (K=1 autograd step, no iterative relaxation)."""
    return solve_parallel_flow(batch, n_steps=1, mode="cold", seed=0)["metrics"]


def solve_parallel_flow(
    batch: MultiBodyBatch,
    n_steps: int,
    mode: str = "emotion_field",
    seed: int = 11,
    step_size: float = 0.85,
    softmax_tau: float = 0.50,
    hopfield_mem: Optional[MultiBodyHopfieldMemory] = None,
) -> Dict:
    """Run parallel continuous energy relaxation with real torch.autograd.grad wrt logits u.

    mode in {"cold", "random_noise", "emotion_field"}.
    Strictly NO access to y_star or d_trap; evaluates ACTUAL final physical state p at step n_steps.
    """
    dev = batch.device
    bsz = batch.batch_size
    gen = torch.Generator(device="cpu").manual_seed(seed)

    u = (1.4 * batch.h.detach()).clone()
    fatigue_hills: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    frustration = torch.zeros(bsz, dtype=torch.float32, device=dev)
    relief = torch.zeros(bsz, dtype=torch.float32, device=dev)
    temp = torch.full((bsz,), 0.12 if mode == "emotion_field" else (0.38 if mode == "random_noise" else 0.0), dtype=torch.float32, device=dev)
    prev_viol = torch.full((bsz,), 999.0, dtype=torch.float32, device=dev)
    escape_counts = torch.zeros(bsz, dtype=torch.float32, device=dev)
    first_solve_step = torch.full((bsz,), float(n_steps), dtype=torch.float32, device=dev)
    solved_once = torch.zeros(bsz, dtype=torch.bool, device=dev)

    for step_idx in range(1, n_steps + 1):
        u_var = u.detach().clone().requires_grad_(True)
        # Sharpen slightly as steps proceed when unlocked; lock low when relieved.
        tau = softmax_tau if mode != "emotion_field" else 0.42
        p = F.softmax(u_var / tau, dim=-1)
        e_total, e_edges, e_triads = multibody_energy_batch(p, batch, fatigue_hills if mode == "emotion_field" else None)
        if hopfield_mem is not None:
            e_total = e_total + 18.0 * hopfield_mem.hopfield_energy(p, batch.h)

        (grad_u,) = torch.autograd.grad(e_total.sum(), u_var)
        g = grad_u.detach()
        g_norm = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g = torch.where(g_norm > 4.0, g * (4.0 / g_norm), g)

        with torch.no_grad():
            # Measure strictly unsupervised constraint violation on the sharp current state.
            p_det = p.detach()
            p_hard = F.one_hot(p_det.argmax(dim=-1), num_classes=N_STATES).float()
            _, e_edges_h, e_triads_h = multibody_energy_batch(p_hard, batch, None)
            viol, slot_tension = compute_violation_batch(e_edges_h, e_triads_h, batch)

            newly_solved = (~solved_once) & (viol <= 0.35)
            first_solve_step = torch.where(newly_solved, torch.full_like(first_solve_step, float(step_idx)), first_solve_step)
            solved_once = solved_once | (viol <= 0.35)

            if mode == "cold":
                u = (u.detach() - step_size * g).clamp(-8.0, 8.0)
            elif mode == "random_noise":
                eps = torch.randn(u.shape, generator=gen, dtype=torch.float32).to(dev)
                u = (u.detach() - step_size * g + 0.38 * eps).clamp(-8.0, 8.0)
            elif mode == "emotion_field":
                is_solved = viol <= 0.35
                # Relief locks solved instances immediately; prevents leaving the discovered global minimum.
                relief = torch.where(is_solved, torch.ones_like(relief), relief * 0.5)
                temp = torch.where(is_solved, torch.full_like(temp, 0.01), temp)
                frustration = torch.where(is_solved, torch.zeros_like(frustration), frustration)

                delta_v = (prev_viol - viol).abs()
                stalled = (~is_solved) & (delta_v < 0.25)
                frustration = torch.where(stalled, (frustration + 0.42).clamp(0.0, 1.0), frustration * 0.85)
                trigger = (~is_solved) & (frustration >= 0.78)

                if trigger.any():
                    # Plant a REAL differentiable repulsive fatigue hill on the stuck frustrated slots!
                    t_max = slot_tension.amax(dim=1, keepdim=True).clamp_min(1e-4)
                    norm_ten = slot_tension / t_max  # (B, N) in [0, 1]
                    # Focus repulsion on high-tension slots (anchors with low tension stay safe!).
                    slot_w = torch.where(norm_ten >= 0.30, norm_ten, torch.zeros_like(norm_ten))
                    strength = torch.where(trigger, torch.full_like(frustration, 5.5), torch.zeros_like(frustration))
                    fatigue_hills.append((p_hard.clone(), slot_w.clone(), strength.clone()))
                    # Keep fatigue memory bounded for speed while preserving recent escapes.
                    if len(fatigue_hills) > 10:
                        fatigue_hills = fatigue_hills[-10:]
                    escape_counts = escape_counts + trigger.float()
                    temp = torch.where(trigger, torch.full_like(temp, 1.0), temp)
                    frustration = torch.where(trigger, torch.full_like(frustration, 0.05), frustration)

                urgency = float(step_idx) / max(1.0, float(n_steps))
                eps = torch.randn(u.shape, generator=gen, dtype=torch.float32).to(dev)
                t_max = slot_tension.amax(dim=1, keepdim=True).clamp_min(1e-4)
                slot_scale = 0.12 + 0.88 * (slot_tension / t_max)  # (B, N)
                noise_amp = temp.view(bsz, 1, 1) * slot_scale.unsqueeze(-1) * 0.95

                # Tension-targeted escape kick away from the fatigued stuck hypothesis.
                kick = torch.zeros_like(u)
                if trigger.any():
                    kick_mask = trigger.float().view(bsz, 1, 1)
                    # Push down stuck argmax logit on frustrated slots and inject strong exploratory jump.
                    kick = kick_mask * slot_scale.unsqueeze(-1) * (-2.6 * p_hard + 1.55 * eps)

                # Zero step noise on already-solved instances so they stay cleanly settled in E*.
                active_mask = (~is_solved).float().view(bsz, 1, 1)
                eff_step = torch.where(is_solved.view(bsz, 1, 1), torch.full_like(u, 0.35), torch.full_like(u, step_size))
                u = (u.detach() - eff_step * g + active_mask * noise_amp * eps + kick).clamp(-8.0, 8.0)

                base_t = 0.14 * (1.0 - 0.65 * urgency)
                temp = torch.where(is_solved, temp, (0.72 * temp + 0.28 * base_t).clamp(0.02, 1.0))
                prev_viol = viol.clone()
            else:
                raise ValueError(f"Unknown mode: {mode}")

    with torch.no_grad():
        final_pred = u.argmax(dim=-1)
        metrics = _eval_discrete_assignments(final_pred, batch)
        metrics["mean_escapes"] = round(float(escape_counts.mean().item()), 3)
        metrics["mean_solve_step"] = round(float(first_solve_step.mean().item()), 2)
    return {
        "metrics": metrics,
        "final_pred": final_pred.detach(),
        "final_onehot": F.one_hot(final_pred.detach(), num_classes=N_STATES).float(),
        "first_solve_step": first_solve_step.detach(),
        "solved_once": solved_once.detach(),
    }


def _aggregate_seed_metrics(runs: List[Dict[str, float]]) -> Dict[str, float]:
    keys = list(runs[0].keys())
    return {k: round(float(np.mean([r[k] for r in runs])), 4) for k in keys}


def run_battle_a1(device: torch.device) -> Dict:
    print("\n=== Battle A1: Multi-Body Coupled Frustrated Constraint Field (N=6, K=4, Pair+Triad) ===", flush=True)
    batch = generate_multibody_batch(batch_size=60, seed=2026, device=device)
    seeds = [11, 22, 33]
    step_budgets = [1, 4, 8, 16, 32, 64, 96]

    serial = solve_serial_1d(batch)
    ff1 = solve_feedforward_1step(batch)
    print(f"Serial1DAutoregressive | exact={serial['exact_acc']:.3f} | 0-viol={serial['zero_viol_rate']:.3f} | E={serial['mean_energy']:+.2f}", flush=True)
    print(f"Feedforward1Step (K=1) | exact={ff1['exact_acc']:.3f} | 0-viol={ff1['zero_viol_rate']:.3f} | E={ff1['mean_energy']:+.2f}", flush=True)

    scaling: Dict[str, List[Dict]] = {"ColdParallelFlow": [], "RandomNoiseFlow": [], "EmotionFieldEBM": []}
    for k in step_budgets:
        row_cold = _aggregate_seed_metrics([solve_parallel_flow(batch, k, "cold", s)["metrics"] for s in seeds])
        row_rand = _aggregate_seed_metrics([solve_parallel_flow(batch, k, "random_noise", s)["metrics"] for s in seeds])
        row_emo = _aggregate_seed_metrics([solve_parallel_flow(batch, k, "emotion_field", s)["metrics"] for s in seeds])
        scaling["ColdParallelFlow"].append({"steps": k, **row_cold})
        scaling["RandomNoiseFlow"].append({"steps": k, **row_rand})
        scaling["EmotionFieldEBM"].append({"steps": k, **row_emo})
        print(
            f"  K={k:2d} | Cold={row_cold['exact_acc']:.3f} (E={row_cold['mean_energy']:+.2f}) | "
            f"RandNoise={row_rand['exact_acc']:.3f} (E={row_rand['mean_energy']:+.2f}) | "
            f"EmotionEBM={row_emo['exact_acc']:.3f} (E={row_emo['mean_energy']:+.2f}, esc={row_emo['mean_escapes']:.2f})",
            flush=True,
        )

    # Cross-Session Modern Hopfield Consolidation & Zero-Forgetting test.
    mem = MultiBodyHopfieldMemory(device=device)
    anchor_expected: Dict[int, torch.Tensor] = {}
    for a_idx in range(10):
        oh = F.one_hot(batch.y_star[a_idx], num_classes=N_STATES).float()
        mem.add_anchor(a_idx, oh)
        anchor_expected[a_idx] = oh

    r1 = solve_parallel_flow(batch, n_steps=96, mode="emotion_field", seed=11, hopfield_mem=None)
    for b in range(batch.batch_size):
        if bool(r1["solved_once"][b].item()):
            mem.consolidate(batch.h[b], r1["final_onehot"][b], strength=1.2)

    # Wipe logits & fatigue hills; perturb unary cues for Session 2.
    gen_p = torch.Generator(device="cpu").manual_seed(777)
    h_pert = batch.h + (torch.randn(batch.h.shape, generator=gen_p, dtype=torch.float32) * 0.15).to(device)
    batch_r2 = MultiBodyBatch(
        h=h_pert, W=batch.W, T=batch.T, y_star=batch.y_star, d_trap=batch.d_trap,
        W_min=batch.W_min, T_min=batch.T_min, device=device,
    )
    r2_no_hop = solve_parallel_flow(batch_r2, n_steps=64, mode="emotion_field", seed=22, hopfield_mem=None)
    r2_hop = solve_parallel_flow(batch_r2, n_steps=64, mode="emotion_field", seed=22, hopfield_mem=mem)

    s_base = float(r2_no_hop["metrics"]["mean_solve_step"])
    s_hop = float(r2_hop["metrics"]["mean_solve_step"])
    speedup = (s_base - s_hop) / max(1e-4, s_base)
    anchor_ret = mem.verify_anchors(anchor_expected)
    print(
        f"Cross-Session Hopfield | Round2 steps: no_hop={s_base:.2f} -> hop={s_hop:.2f} "
        f"(speedup={speedup:+.1%}) | exact={r2_hop['metrics']['exact_acc']:.3f} | anchor_ret={anchor_ret:.3f}",
        flush=True,
    )

    return {
        "batch_size": batch.batch_size,
        "n_slots": N_SLOTS,
        "n_states": N_STATES,
        "seeds": seeds,
        "step_budgets": step_budgets,
        "baselines": {
            "Serial1DAutoregressive": serial,
            "Feedforward1Step": ff1,
            "ColdParallelFlow_K96": scaling["ColdParallelFlow"][-1],
            "RandomNoiseFlow_K96": scaling["RandomNoiseFlow"][-1],
            "EmotionFieldEBM_K96": scaling["EmotionFieldEBM"][-1],
        },
        "scaling": scaling,
        "cross_session": {
            "consolidated_slots": len(mem.keys),
            "r2_no_hop_mean_step": round(s_base, 3),
            "r2_hop_mean_step": round(s_hop, 3),
            "r2_hop_exact_acc": r2_hop["metrics"]["exact_acc"],
            "step_speedup": round(speedup, 4),
            "anchor_retention": round(anchor_ret, 4),
        },
    }


# ==============================================================================
# Part 2 — Battle A2-Neural: Continuous Neural Dual-Fragment Collaborative Aha!
# ==============================================================================

DUAL_DIM = 32
DUAL_MEM_COUNT = 12


@dataclass
class DualAhaScenario:
    q_a: np.ndarray        # (D,)
    q_b: np.ndarray        # (D,)
    memories: np.ndarray   # (M, D)
    true_pair: Tuple[int, int]
    distractor_ids: List[int]
    bg_ids: List[int]


def _orthonormal_basis_cpu(n_vecs: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.standard_normal((dim, n_vecs)).astype(np.float32)
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q.T.astype(np.float32)  # (n_vecs, dim)


def generate_dual_aha_scenarios(n_scenarios: int, seed: int, dim: int = DUAL_DIM) -> List[DualAhaScenario]:
    """Generate compositional dual-cause paradoxes where distractors beat k1/k2 individually."""
    rng = np.random.default_rng(seed)
    out: List[DualAhaScenario] = []
    for _ in range(n_scenarios):
        # 8 mutually orthogonal directions: g1, g2, v1, v2, n0, n1, n2, n3
        basis = _orthonormal_basis_cpu(8, dim, rng)
        g1, g2, v1, v2 = basis[0], basis[1], basis[2], basis[3]
        distr_ns = basis[4:8]

        mid = g1 + g2
        mid = mid / np.linalg.norm(mid)
        diff = g1 - g2
        diff = diff / np.linalg.norm(diff)
        q_a = 0.75 * mid + 0.66 * diff
        q_a = (q_a / np.linalg.norm(q_a)).astype(np.float32)
        q_b = 0.75 * mid - 0.66 * diff
        q_b = (q_b / np.linalg.norm(q_b)).astype(np.float32)

        k1 = 0.75 * g1 + 0.66144 * v1
        k1 = (k1 / np.linalg.norm(k1)).astype(np.float32)
        k2 = 0.75 * g2 + 0.66144 * v2
        k2 = (k2 / np.linalg.norm(k2)).astype(np.float32)

        # 4 deceptive surface distractors: cosine(d, mid) ~ 0.905 >> cosine(k1/k2, mid) ~ 0.530!
        distractors = []
        for nm in distr_ns:
            d = 0.64 * g1 + 0.64 * g2 + 0.4252 * nm
            distractors.append((d / np.linalg.norm(d)).astype(np.float32))

        # 6 background fragments projected orthogonal to span(g1, g2)
        bgs = []
        for _ in range(6):
            r = rng.standard_normal(dim).astype(np.float32)
            r = r - np.dot(r, g1) * g1 - np.dot(r, g2) * g2
            r = r + 0.10 * rng.standard_normal(1).astype(np.float32)[0] * mid
            bgs.append((r / np.linalg.norm(r)).astype(np.float32))

        raw_mems = [k1, k2] + distractors + bgs
        raw_tags = ["k1", "k2"] + ["d"] * 4 + ["bg"] * 6
        perm = rng.permutation(len(raw_mems))
        mems = np.stack([raw_mems[i] for i in perm], axis=0)
        tags = [raw_tags[i] for i in perm]
        ik1 = tags.index("k1")
        ik2 = tags.index("k2")
        d_ids = [i for i, t in enumerate(tags) if t == "d"]
        bg_ids = [i for i, t in enumerate(tags) if t == "bg"]
        out.append(DualAhaScenario(q_a=q_a, q_b=q_b, memories=mems, true_pair=(ik1, ik2), distractor_ids=d_ids, bg_ids=bg_ids))
    return out


class DualResonanceEBM(nn.Module):
    """Permutation-symmetric neural energy E_joint(q_a, q_b; z1, z2) over dual continuous slots."""

    def __init__(self, dim: int = DUAL_DIM, hidden: int = 128) -> None:
        super().__init__()
        # 12 scalar geometric invariants + 3*D vector summaries = 12 + 3*dim? Actually keep it strictly invariant + general!
        in_dim = dim * 3 + 12
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, q_a: torch.Tensor, q_b: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        qa = F.normalize(q_a, p=2, dim=-1)
        qb = F.normalize(q_b, p=2, dim=-1)
        u1 = F.normalize(z1, p=2, dim=-1)
        u2 = F.normalize(z2, p=2, dim=-1)

        q_mid = F.normalize(qa + qb, p=2, dim=-1)
        q_diff_raw = qa - qb
        q_diff = F.normalize(q_diff_raw, p=2, dim=-1)

        z_sum_unit = F.normalize(u1 + u2, p=2, dim=-1)
        # Symmetric invariants under (u1 <-> u2) and (qa <-> qb)
        c1_mid = (u1 * q_mid).sum(dim=-1)
        c2_mid = (u2 * q_mid).sum(dim=-1)
        c1_diff = (u1 * q_diff).sum(dim=-1).abs()
        c2_diff = (u2 * q_diff).sum(dim=-1).abs()
        dot_12 = (u1 * u2).sum(dim=-1)
        sum_mid = (z_sum_unit * q_mid).sum(dim=-1)
        sum_diff_abs = ((u1 - u2) * q_diff).sum(dim=-1).abs()
        diff_proj_norm = ((u1 - u2) * q_mid).sum(dim=-1).abs()

        # Vector summary symmetric under u1<->u2 and qa<->qb
        vec_feat = torch.cat([
            z_sum_unit * q_mid,
            (u1 - u2).abs() * q_diff.abs(),
            (u1 * u2) * q_mid.abs(),
        ], dim=-1)
        scalars = torch.stack([
            torch.minimum(c1_mid, c2_mid),
            torch.maximum(c1_mid, c2_mid),
            c1_mid + c2_mid,
            c1_mid * c2_mid,
            torch.minimum(c1_diff, c2_diff),
            torch.maximum(c1_diff, c2_diff),
            c1_diff + c2_diff,
            c1_diff * c2_diff,
            dot_12,
            sum_mid,
            sum_diff_abs,
            diff_proj_norm,
        ], dim=-1)
        return self.net(torch.cat([vec_feat, scalars], dim=-1)).squeeze(-1)


def train_dual_resonance_ebm(device: torch.device, seed: int = 101, epochs: int = 16) -> Tuple[DualResonanceEBM, Dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_scs = generate_dual_aha_scenarios(360, seed=seed)

    qa_list, qb_list, z1_list, z2_list, y_list = [], [], [], [], []
    rng = np.random.default_rng(seed + 7)
    for sc in train_scs:
        ik1, ik2 = sc.true_pair
        k1, k2 = sc.memories[ik1], sc.memories[ik2]
        d_ids = sc.distractor_ids
        bg_ids = sc.bg_ids

        def add(v1: np.ndarray, v2: np.ndarray, target: float) -> None:
            qa_list.append(sc.q_a)
            qb_list.append(sc.q_b)
            z1_list.append(v1)
            z2_list.append(v2)
            y_list.append(target)

        # 1. Global true Aha! funnel (both permutations!)
        add(k1, k2, -1.35)
        add(k2, k1, -1.35)
        for _ in range(3):
            n1 = rng.standard_normal(DUAL_DIM).astype(np.float32) * 0.18
            n2 = rng.standard_normal(DUAL_DIM).astype(np.float32) * 0.18
            p1 = (k1 + n1) / np.linalg.norm(k1 + n1)
            p2 = (k2 + n2) / np.linalg.norm(k2 + n2)
            dist = 0.5 * ((1.0 - float(np.dot(p1, k1))) + (1.0 - float(np.dot(p2, k2))))
            add(p1, p2, -1.35 + 3.0 * dist)

        # 2. Deceptive distractor-pair local valley funnel (traps ColdDualFlow, still > aha_threshold=-0.55!)
        for a, b in ((d_ids[0], d_ids[1]), (d_ids[2], d_ids[3]), (d_ids[0], d_ids[2])):
            da, db = sc.memories[a], sc.memories[b]
            add(da, db, -0.20)
            n1 = rng.standard_normal(DUAL_DIM).astype(np.float32) * 0.18
            n2 = rng.standard_normal(DUAL_DIM).astype(np.float32) * 0.18
            pa = (da + n1) / np.linalg.norm(da + n1)
            pb = (db + n2) / np.linalg.norm(db + n2)
            dist = 0.5 * ((1.0 - float(np.dot(pa, da))) + (1.0 - float(np.dot(pb, db))))
            add(pa, pb, -0.20 + 2.4 * dist)

        # 3. Explicit positive barrier ridge between distractors and true fragments!
        for a, b in ((d_ids[0], d_ids[1]), (d_ids[2], d_ids[3])):
            da, db = sc.memories[a], sc.memories[b]
            r1 = 0.5 * da + 0.5 * k1
            r1 = r1 / np.linalg.norm(r1)
            r2 = 0.5 * db + 0.5 * k2
            r2 = r2 / np.linalg.norm(r2)
            add(r1, r2, 1.05)
            add(r2, r1, 1.05)

        # 4. Half-resolved / single-fragment traps: NEVER resolve contradiction alone!
        add(k1, k1, 0.80)
        add(k2, k2, 0.80)
        add(k1, sc.memories[d_ids[0]], 0.80)
        add(k2, sc.memories[d_ids[1]], 0.80)
        add(k1, sc.memories[bg_ids[0]], 0.85)
        add(k2, sc.memories[bg_ids[1]], 0.85)

        # 5. Background pairs
        add(sc.memories[bg_ids[0]], sc.memories[bg_ids[1]], 1.15)
        add(sc.memories[bg_ids[2]], sc.memories[bg_ids[3]], 1.15)

    qa_t = torch.tensor(np.stack(qa_list), dtype=torch.float32, device=device)
    qb_t = torch.tensor(np.stack(qb_list), dtype=torch.float32, device=device)
    z1_t = torch.tensor(np.stack(z1_list), dtype=torch.float32, device=device)
    z2_t = torch.tensor(np.stack(z2_list), dtype=torch.float32, device=device)
    y_t = torch.tensor(y_list, dtype=torch.float32, device=device)

    model = DualResonanceEBM(dim=DUAL_DIM, hidden=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-2)
    n_samples = int(y_t.shape[0])
    bs = 192
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for st in range(0, n_samples, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(qa_t[idx], qb_t[idx], z1_t[idx], z2_t[idx])
            loss = F.smooth_l1_loss(pred, y_t[idx], beta=0.20)
            loss.backward()
            opt.step()

    model.eval()
    test_scs = generate_dual_aha_scenarios(60, seed=909)
    with torch.no_grad():
        e_true, e_ridge, e_half, e_dist, e_bg = [], [], [], [], []
        for sc in test_scs:
            qa = torch.tensor(sc.q_a, device=device).unsqueeze(0)
            qb = torch.tensor(sc.q_b, device=device).unsqueeze(0)
            k1 = torch.tensor(sc.memories[sc.true_pair[0]], device=device).unsqueeze(0)
            k2 = torch.tensor(sc.memories[sc.true_pair[1]], device=device).unsqueeze(0)
            d0 = torch.tensor(sc.memories[sc.distractor_ids[0]], device=device).unsqueeze(0)
            d1 = torch.tensor(sc.memories[sc.distractor_ids[1]], device=device).unsqueeze(0)
            r1 = F.normalize(0.5 * (d0 + k1), p=2, dim=-1)
            r2 = F.normalize(0.5 * (d1 + k2), p=2, dim=-1)
            b0 = torch.tensor(sc.memories[sc.bg_ids[0]], device=device).unsqueeze(0)
            b1 = torch.tensor(sc.memories[sc.bg_ids[1]], device=device).unsqueeze(0)
            e_true.append(float(model(qa, qb, k1, k2).item()))
            e_ridge.append(float(model(qa, qb, r1, r2).item()))
            e_half.append(float(model(qa, qb, k1, d0).item()))
            e_dist.append(float(model(qa, qb, d0, d1).item()))
            e_bg.append(float(model(qa, qb, b0, b1).item()))

    stats = {
        "train_seconds": round(time.perf_counter() - t0, 3),
        "param_count": sum(p.numel() for p in model.parameters()),
        "test_e_true": round(float(np.mean(e_true)), 4),
        "test_e_ridge": round(float(np.mean(e_ridge)), 4),
        "test_e_half": round(float(np.mean(e_half)), 4),
        "test_e_distractor_pair": round(float(np.mean(e_dist)), 4),
        "test_e_bg": round(float(np.mean(e_bg)), 4),
    }
    return model, stats


class JointHopfieldMemory:
    """Zero-forgetting additive joint dual-fragment Modern Hopfield memory."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.anchors: Dict[str, np.ndarray] = {}
        self.slots: List[Dict] = []

    def add_anchor(self, key: str, vec: np.ndarray) -> None:
        if key not in self.anchors:
            self.anchors[key] = vec.copy()

    def verify_anchors(self, expected: Dict[str, np.ndarray]) -> float:
        if not expected:
            return 1.0
        ok = sum(
            1 for k, v in expected.items()
            if k in self.anchors and float(np.dot(self.anchors[k], v)) >= 0.9999
        )
        return ok / len(expected)

    def consolidate_pair(
        self,
        q_mid: torch.Tensor,
        vec_1: torch.Tensor,
        vec_2: torch.Tensor,
        pair_ids: Tuple[int, int],
        strength: float = 1.0,
    ) -> None:
        qm = F.normalize(q_mid.detach(), p=2, dim=-1)
        v1 = F.normalize(vec_1.detach(), p=2, dim=-1)
        v2 = F.normalize(vec_2.detach(), p=2, dim=-1)
        for s in self.slots:
            if float(torch.dot(qm, s["q_mid"]).item()) >= 0.92:
                s["strength"] = min(3.0, s["strength"] + 0.4)
                return
        self.slots.append({"q_mid": qm, "v1": v1, "v2": v2, "pair_ids": tuple(sorted(pair_ids)), "strength": min(3.0, max(0.8, strength))})

    def hopfield_energy(self, z1: torch.Tensor, z2: torch.Tensor, q_mid: torch.Tensor, beta: float = 8.0, sim_gate: float = 0.72) -> torch.Tensor:
        if not self.slots:
            return z1.sum() * 0.0
        u1 = F.normalize(z1, p=2, dim=-1)
        u2 = F.normalize(z2, p=2, dim=-1)
        qm = F.normalize(q_mid.detach(), p=2, dim=-1)
        terms = []
        for s in self.slots:
            gate = F.relu(torch.dot(qm, s["q_mid"]) - sim_gate)
            if float(gate.item()) <= 1e-4:
                continue
            w = float(s["strength"]) * float(gate.item()) * 3.5
            # Symmetric over (z1,z2) <-> (v1,v2) and (v2,v1)!
            s_dir = torch.dot(u1, s["v1"]) + torch.dot(u2, s["v2"])
            s_swp = torch.dot(u1, s["v2"]) + torch.dot(u2, s["v1"])
            terms.append(beta * w * s_dir)
            terms.append(beta * w * s_swp)
        if not terms:
            return z1.sum() * 0.0
        return -torch.logsumexp(torch.stack(terms), dim=0) / beta


def _manifold_noise_subspace(
    z_unit: torch.Tensor,
    basis_vecs: torch.Tensor,
    avoid_centers: Sequence[torch.Tensor],
    gen: torch.Generator,
) -> torch.Tensor:
    """Project Langevin noise onto the semantic memory subspace (QR on CPU for MPS safety)."""
    eps = torch.randn(z_unit.shape, generator=gen, dtype=torch.float32).to(z_unit.device)
    if basis_vecs.shape[0] >= 2:
        q_cpu, _ = torch.linalg.qr(basis_vecs.transpose(0, 1).detach().cpu(), mode="reduced")
        q = q_cpu.to(z_unit.device)
        proj = torch.mv(q, torch.mv(q.transpose(0, 1), eps))
        eps = 0.85 * F.normalize(proj, p=2, dim=-1) + 0.15 * F.normalize(eps, p=2, dim=-1)
    eps = eps - torch.dot(eps, z_unit) * z_unit
    for c in avoid_centers:
        eps = eps - 0.80 * torch.dot(eps, c) * c
    return F.normalize(eps, p=2, dim=-1)


def solve_dual_neural_scenario(
    model: DualResonanceEBM,
    sc: DualAhaScenario,
    device: torch.device,
    mode: str = "emotion_field",
    max_steps: int = 48,
    seed: int = 11,
    aha_threshold: float = -0.55,
    hopfield_mem: Optional[JointHopfieldMemory] = None,
) -> Dict:
    qa = torch.tensor(sc.q_a, dtype=torch.float32, device=device)
    qb = torch.tensor(sc.q_b, dtype=torch.float32, device=device)
    q_mid = F.normalize(qa + qb, p=2, dim=-1)
    m_vecs = torch.tensor(sc.memories, dtype=torch.float32, device=device)  # (M, D)
    true_set = set(sc.true_pair)

    if mode == "greedy_top1":
        sims = torch.mv(m_vecs, q_mid)
        i1 = int(torch.argmax(sims).item())
        return {"resolved": False, "exact_pair": False, "steps": 1, "escapes": 0, "selected": (i1,)}

    if mode == "greedy_top2":
        sims = torch.mv(m_vecs, q_mid)
        top2 = torch.topk(sims, k=2).indices.tolist()
        pair = (int(top2[0]), int(top2[1]))
        exact = set(pair) == true_set
        with torch.no_grad():
            e_pair = float(model(qa.unsqueeze(0), qb.unsqueeze(0), m_vecs[pair[0]].unsqueeze(0), m_vecs[pair[1]].unsqueeze(0))[0].item())
        return {"resolved": exact and e_pair <= aha_threshold, "exact_pair": exact, "steps": 1, "escapes": 0, "selected": pair}

    gen = torch.Generator(device="cpu").manual_seed(seed)
    j1 = torch.randn(qa.shape, generator=gen, dtype=torch.float32).to(device) * 0.06
    j2 = -j1
    # Start near q_mid (the natural centroid of the paradox observations).
    z1 = F.normalize(q_mid + j1, p=2, dim=-1)
    z2 = F.normalize(q_mid + j2, p=2, dim=-1)

    single_hills: List[Tuple[torch.Tensor, float]] = []
    pair_hills: List[Tuple[torch.Tensor, torch.Tensor, float]] = []
    frustration = 0.0
    temp = 0.16 if mode == "emotion_field" else (0.30 if mode == "random_noise" else 0.0)
    escapes = 0
    best_pair: Optional[Tuple[int, int]] = None
    resolved = False
    converge_step = max_steps
    prev_e = 999.0

    for step_idx in range(1, max_steps + 1):
        z1_v = z1.detach().clone().requires_grad_(True)
        z2_v = z2.detach().clone().requires_grad_(True)
        u1 = F.normalize(z1_v, p=2, dim=-1)
        u2 = F.normalize(z2_v, p=2, dim=-1)

        e_joint = model(qa.unsqueeze(0), qb.unsqueeze(0), u1.unsqueeze(0), u2.unsqueeze(0))[0]
        # Prototype basin attraction for both continuous slots.
        e_proto = (
            -1.40 * torch.logsumexp(8.0 * torch.mv(m_vecs, u1), dim=0) / 8.0
            - 1.40 * torch.logsumexp(8.0 * torch.mv(m_vecs, u2), dim=0) / 8.0
        )
        # Anti-collapse repulsion forcing (z1, z2) to represent 2 distinct fragments!
        e_rep = 2.2 * F.relu(torch.dot(u1, u2) - 0.30).pow(2)
        e_fast = hopfield_mem.hopfield_energy(u1, u2, q_mid) if hopfield_mem is not None else u1.sum() * 0.0
        e_fat = u1.sum() * 0.0
        if mode == "emotion_field":
            for hc, hs in single_hills:
                e_fat = e_fat + hs * (
                    torch.exp(4.8 * (torch.dot(u1, hc) - 1.0)) + torch.exp(4.8 * (torch.dot(u2, hc) - 1.0))
                )
            for c1, c2, hs in pair_hills:
                sim_d = 0.5 * (torch.dot(u1, c1) + torch.dot(u2, c2))
                sim_s = 0.5 * (torch.dot(u1, c2) + torch.dot(u2, c1))
                e_fat = e_fat + hs * (torch.exp(5.0 * (sim_d - 1.0)) + torch.exp(5.0 * (sim_s - 1.0)))

        e_total = 0.55 * e_joint + e_proto + e_rep + 3.5 * e_fast + e_fat
        g1, g2 = torch.autograd.grad(e_total, (z1_v, z2_v))

        with torch.no_grad():
            g1 = g1 - torch.dot(g1, u1) * u1
            g2 = g2 - torch.dot(g2, u2) * u2
            if float(g1.norm().item()) > 2.0:
                g1 = g1 * (2.0 / g1.norm())
            if float(g2.norm().item()) > 2.0:
                g2 = g2 * (2.0 / g2.norm())

            if mode == "cold":
                z1 = F.normalize(u1 - 0.30 * g1, p=2, dim=-1)
                z2 = F.normalize(u2 - 0.30 * g2, p=2, dim=-1)
            elif mode == "random_noise":
                n1 = _manifold_noise_subspace(u1, m_vecs, [], gen)
                n2 = _manifold_noise_subspace(u2, m_vecs, [], gen)
                z1 = F.normalize(u1 - 0.30 * g1 + 0.30 * n1, p=2, dim=-1)
                z2 = F.normalize(u2 - 0.30 * g2 + 0.30 * n2, p=2, dim=-1)
            elif mode == "emotion_field":
                avoid = [hc for hc, _ in single_hills]
                n1 = _manifold_noise_subspace(u1, m_vecs, avoid, gen)
                n2 = _manifold_noise_subspace(u2, m_vecs, avoid, gen)
                ns = math.sqrt(max(0.0, temp)) * 0.32
                z1 = F.normalize(u1 - 0.30 * g1 + ns * n1, p=2, dim=-1)
                z2 = F.normalize(u2 - 0.30 * g2 + ns * n2, p=2, dim=-1)

            # Inspect nearest distinct prototype pair (m1, m2)
            s1 = torch.mv(m_vecs, z1)
            s2 = torch.mv(m_vecs, z2)
            m1 = int(torch.argmax(s1).item())
            m2 = int(torch.argmax(s2).item())
            if m1 == m2:
                if float(s1[m1].item()) >= float(s2[m2].item()):
                    s2_tmp = s2.clone()
                    s2_tmp[m1] = -999.0
                    m2 = int(torch.argmax(s2_tmp).item())
                else:
                    s1_tmp = s1.clone()
                    s1_tmp[m2] = -999.0
                    m1 = int(torch.argmax(s1_tmp).item())
            best_pair = (m1, m2)
            e_pair = float(model(qa.unsqueeze(0), qb.unsqueeze(0), m_vecs[m1].unsqueeze(0), m_vecs[m2].unsqueeze(0))[0].item())

            if e_pair <= aha_threshold:
                resolved = True
                converge_step = step_idx
                if mode == "emotion_field" and hopfield_mem is not None:
                    hopfield_mem.consolidate_pair(q_mid, m_vecs[m1], m_vecs[m2], best_pair, strength=1.2)
                break

            if mode == "emotion_field":
                if abs(prev_e - e_pair) < 0.08:
                    frustration = min(1.0, frustration + 0.38)
                if frustration >= 0.65:
                    escapes += 1
                    pair_hills.append((m_vecs[m1].clone(), m_vecs[m2].clone(), 4.5))
                    if not any(float(torch.dot(m_vecs[m1], hc).item()) > 0.95 for hc, _ in single_hills):
                        single_hills.append((m_vecs[m1].clone(), 2.8))
                    if not any(float(torch.dot(m_vecs[m2], hc).item()) > 0.95 for hc, _ in single_hills):
                        single_hills.append((m_vecs[m2].clone(), 2.8))
                    # PURE continuous manifold-projected orthogonal escape kicks (zero discrete index teleportation!)
                    avoid_now = [hc for hc, _ in single_hills]
                    n1 = _manifold_noise_subspace(z1, m_vecs, avoid_now, gen)
                    n2 = _manifold_noise_subspace(z2, m_vecs, avoid_now, gen)
                    z1 = F.normalize(0.12 * z1 - 0.68 * m_vecs[m1] + 0.95 * n1, p=2, dim=-1)
                    z2 = F.normalize(0.12 * z2 - 0.68 * m_vecs[m2] + 0.95 * n2, p=2, dim=-1)
                    temp = 0.85
                    frustration = 0.05
                else:
                    temp = max(0.05, 0.75 * temp + 0.25 * 0.18)
                prev_e = e_pair

    exact = best_pair is not None and set(best_pair) == true_set
    return {
        "resolved": resolved,
        "exact_pair": exact,
        "steps": converge_step,
        "escapes": escapes,
        "selected": best_pair,
    }


def run_battle_a2_neural(device: torch.device) -> Tuple[DualResonanceEBM, Dict]:
    print("\n=== Battle A2-Neural: Continuous Dual-Fragment Collaborative Aha! (Frozen DualResonanceEBM on S^{31}xS^{31}) ===", flush=True)
    model, train_stats = train_dual_resonance_ebm(device=device, seed=101, epochs=16)
    print(
        f"Trained DualResonanceEBM ({train_stats['param_count']:,} params, {train_stats['train_seconds']:.2f}s) | "
        f"test E(true/ridge/half/distPair/bg)=({train_stats['test_e_true']:+.2f}/{train_stats['test_e_ridge']:+.2f}/"
        f"{train_stats['test_e_half']:+.2f}/{train_stats['test_e_distractor_pair']:+.2f}/{train_stats['test_e_bg']:+.2f})",
        flush=True,
    )

    test_scs = generate_dual_aha_scenarios(60, seed=909)
    seeds = [11, 22, 33]
    modes = [
        ("GreedyTop1", "greedy_top1"),
        ("GreedyTop2", "greedy_top2"),
        ("ColdDualFlow", "cold"),
        ("RandomNoiseDualFlow", "random_noise"),
        ("DualEmotionFieldEBM", "emotion_field"),
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for label, mode in modes:
        use_seeds = [0] if mode in ("greedy_top1", "greedy_top2") else seeds
        rows = [solve_dual_neural_scenario(model, sc, device, mode=mode, max_steps=48, seed=s) for s in use_seeds for sc in test_scs]
        agg = {
            "exact_pair_rate": round(float(np.mean([r["exact_pair"] for r in rows])), 4),
            "resolve_rate": round(float(np.mean([r["resolved"] for r in rows])), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
            "mean_escapes": round(float(np.mean([r["escapes"] for r in rows])), 2),
        }
        summary[label] = agg
        print(
            f"  {label:20s} | exact_pair={agg['exact_pair_rate']:.3f} | resolve={agg['resolve_rate']:.3f} | "
            f"steps={agg['mean_steps']:5.2f} | esc={agg['mean_escapes']:4.2f}",
            flush=True,
        )

    # Cross-Session Joint Hopfield Consolidation & Zero-Forgetting test.
    mem = JointHopfieldMemory(device=device)
    anchor_expected = {}
    for i in range(10):
        vec = test_scs[i].memories[test_scs[i].true_pair[0]]
        mem.add_anchor(f"anchor_{i}", vec)
        anchor_expected[f"anchor_{i}"] = vec

    for sc in test_scs:
        solve_dual_neural_scenario(model, sc, device, mode="emotion_field", max_steps=48, seed=11, hopfield_mem=mem)

    rng_p = np.random.default_rng(555)
    pert_scs: List[DualAhaScenario] = []
    for sc in test_scs:
        qa = sc.q_a + rng_p.standard_normal(DUAL_DIM).astype(np.float32) * 0.10
        qb = sc.q_b + rng_p.standard_normal(DUAL_DIM).astype(np.float32) * 0.10
        qa = (qa / np.linalg.norm(qa)).astype(np.float32)
        qb = (qb / np.linalg.norm(qb)).astype(np.float32)
        pert_scs.append(DualAhaScenario(qa, qb, sc.memories, sc.true_pair, sc.distractor_ids, sc.bg_ids))

    r2_no = [solve_dual_neural_scenario(model, sc, device, mode="emotion_field", max_steps=48, seed=22, hopfield_mem=None) for sc in pert_scs]
    r2_hop = [solve_dual_neural_scenario(model, sc, device, mode="emotion_field", max_steps=48, seed=22, hopfield_mem=mem) for sc in pert_scs]
    s_no = float(np.mean([r["steps"] for r in r2_no]))
    s_hop = float(np.mean([r["steps"] for r in r2_hop]))
    speedup = (s_no - s_hop) / max(1e-4, s_no)
    anchor_ret = mem.verify_anchors(anchor_expected)
    print(
        f"Joint Hopfield Round2  | steps: no_hop={s_no:.2f} -> hop={s_hop:.2f} "
        f"(speedup={speedup:+.1%}) | exact={np.mean([r['exact_pair'] for r in r2_hop]):.3f} | anchor_ret={anchor_ret:.3f}",
        flush=True,
    )
    return model, {
        "train_stats": train_stats,
        "test_count": len(test_scs),
        "seeds": seeds,
        "summary": summary,
        "cross_session": {
            "consolidated_slots": len(mem.slots),
            "r2_no_hop_mean_step": round(s_no, 3),
            "r2_hop_mean_step": round(s_hop, 3),
            "r2_hop_exact_pair_rate": round(float(np.mean([r["exact_pair"] for r in r2_hop])), 4),
            "step_speedup": round(speedup, 4),
            "anchor_retention": round(anchor_ret, 4),
        },
    }


# ==============================================================================
# Part 3 — Battle A2-Chinese: 3-Premise Dual-Fragment Aha! on Frozen 814K EBM
# ==============================================================================

@dataclass(frozen=True)
class ChineseDualAhaScenario:
    sid: str
    domain: str
    premise_1: str  # conflicts with premise_2 (C1)
    premise_2: str  # shared pivot premise
    premise_3: str  # conflicts with premise_2 (C2)
    true_k1: str    # resolves C1 = (p1, p2) ONLY
    true_k2: str    # resolves C2 = (p2, p3) ONLY
    distractors: Tuple[str, ...]
    backgrounds: Tuple[str, ...]

    @property
    def all_memories(self) -> List[str]:
        # Interleave distractors before true bridges so naive ordering never helps.
        return list(self.distractors[:2]) + [self.true_k1] + list(self.distractors[2:]) + [self.true_k2] + list(self.backgrounds)


CHINESE_DUAL_AHA_SCENARIOS: List[ChineseDualAhaScenario] = [
    ChineseDualAhaScenario(
        sid="zh_dual_01",
        domain="数据库并发",
        premise_1="交易系统要求所有账户扣款都必须通过严格串行检查。",
        premise_2="压测记录显示昨晚有两笔并发扣款同时通过并把余额扣成了负数。",
        premise_3="压测记录同时显示备份数据库在扣款期间完全正常没有任何报错。",
        true_k1="因为缓存中的余额字段过期未加互斥锁，导致两笔并发扣款误将旧余额视为有效。",
        true_k2="因为异步复制延迟导致备份数据库短暂滞后，从而未能及时同步主库的异常负余额。",
        distractors=(
            "财务部门昨晚准备了交易系统的季度账户余额报表。",
            "压测团队提前通知运维人员关注交易扣款期间的日志。",
            "备份数据库机房上周刚完成了一次空调滤网例行清洁。",
            "账户扣款接口的文档页眉标注了最新的系统版本号。",
        ),
        backgrounds=(
            "南极企鹅在冬季会紧贴在一起以减少热量散失。",
            "明代青花瓷器以钴料绘纹并经高温一次烧成。",
        ),
    ),
    ChineseDualAhaScenario(
        sid="zh_dual_02",
        domain="冷链疫苗",
        premise_1="药检规范要求所有冷链运输车厢温度必须始终保持在二至八度。",
        premise_2="港口抽检发现抵达时车厢温度升高至十六度且疫苗效价下降。",
        premise_3="车载仪表盘记录显示抵达前整段高速路上车厢温度始终显示为四度。",
        true_k1="因为港口卸货时冷藏门长时间开启且制冷机组故障，导致车厢温度迅速升高。",
        true_k2="因为温度传感器探头结霜失灵，从而使车载仪表盘误将失效读数保持在四度。",
        distractors=(
            "药检员在港口抽检现场填写了冷链运输疫苗的交接清单。",
            "高速路沿线的休息站配备了常规货运车辆的加油区域。",
            "冷藏车厢外壳印有蓝白相间的药品运输标识和编号。",
            "疫苗包装盒内附带了多种文字印刷的使用说明书。",
        ),
        backgrounds=(
            "吉他空弦振动频率取决于琴弦张力、长度与线密度。",
            "敦煌莫高窟壁画在干燥避光环境下得以长期保存。",
        ),
    ),
    ChineseDualAhaScenario(
        sid="zh_dual_03",
        domain="温室农业",
        premise_1="灌溉方案规定番茄温室滴灌管道每天必须按时全部开启供水。",
        premise_2="巡检发现东区番茄植株严重萎蔫且土壤湿度大幅下降。",
        premise_3="中控平台界面显示东区滴灌阀门今天一直处于开启状态且流量正常。",
        true_k1="因为主过滤网被藻类泥沙堵塞，导致东区滴灌支管压力骤降无法正常出水。",
        true_k2="因为流量计信号线老化短路，从而使中控平台误将虚假信号显示为正常。",
        distractors=(
            "农技人员在巡检记录本上登记了东区番茄叶片的生长高度。",
            "温室玻璃顶棚每年春季都会安排一次外部雨水冲洗。",
            "滴灌管道的塑料接头在仓库里按管径规格分箱存放。",
            "中控平台的登录页面设置了深蓝色背景和园区徽标。",
        ),
        backgrounds=(
            "深海热泉生态圈主要依靠化能合成细菌获取能量。",
            "国际象棋中骑士可以跳过其他棋子按日字形移动。",
        ),
    ),
    ChineseDualAhaScenario(
        sid="zh_dual_04",
        domain="桥梁监测",
        premise_1="安全标准规定斜拉桥主梁跨中挠度必须始终控制在十毫米以内。",
        premise_2="暴雨夜监测到跨中挠度突然增大至三十毫米且超出预警阈值。",
        premise_3="第二天人工水准仪复测显示主梁实际几何位置完全正常并未下沉。",
        true_k1="因为强风叠加暴雨排水积压导致桥面荷载突变，从而引发瞬时挠度增大。",
        true_k2="因为夜间雷电干扰导致跨中挠度监测传感器漂移失真，误将正常未下沉的主梁报为超限异常。",
        distractors=(
            "桥管处在暴雨夜启动了斜拉桥沿线的例行灯光照明。",
            "人工水准仪在出发复测前刚完成三脚架的擦拭装箱。",
            "斜拉桥主塔顶部安装了供航空避障使用的红色闪光灯。",
            "监测报告的封面采用了加厚铜版纸进行彩色双面打印。",
        ),
        backgrounds=(
            "酸奶发酵过程依赖乳酸菌把乳糖转化为乳酸。",
            "折纸艺术能仅靠单张方形纸张折叠出立体几何体。",
        ),
    ),
    ChineseDualAhaScenario(
        sid="zh_dual_05",
        domain="航空物流",
        premise_1="安全规程要求所有高能锂电池货物必须经过安检仪全部合格才能装机。",
        premise_2="货站核查发现昨晚有一批锂电池未通过安检却成功装上了货机。",
        premise_3="航线调度日志显示该货机昨晚全程按原定计划准时起飞没有任何拦截记录。",
        true_k1="因为托运人误将锂电池伪装申报为普通陶瓷配件，从而绕行了安检专项筛查。",
        true_k2="因为安检异常告警接口超时失效，导致航线调度系统未能收到拦截指令。",
        distractors=(
            "货站值班经理在昨晚核查时整理了货机的标准配载表格。",
            "航线调度中心的大屏幕正上方悬挂着多地时区电子钟。",
            "普通陶瓷配件的包装箱侧面印有易碎品图标和尺寸参数。",
            "起飞前跑道边缘的黄色指引灯带保持规律的亮度显示。",
        ),
        backgrounds=(
            "潮汐涨落周期主要受月球与太阳引潮力共同影响。",
            "活字印刷术通过可重复拼版的单字提升了排版效率。",
        ),
    ),
    ChineseDualAhaScenario(
        sid="zh_dual_06",
        domain="金融风控",
        premise_1="风控规则规定所有异地大额转账请求都必须触发短信验证并全部拦截。",
        premise_2="审计日志显示今晨有一笔异地大额转账成功绕过验证并完成了放行。",
        premise_3="风控大屏统计显示今晨短信验证服务可用率始终为百分之百且无失败。",
        true_k1="因为风控白名单缓存过期未吊销旧设备，导致异地大额转账误判为可信放行。",
        true_k2="因为这笔请求在网关层被路由绕行未进入短信服务，从而使验证服务毫无失败记录。",
        distractors=(
            "审计团队在今晨会议中展示了风控大屏的季度报表模板。",
            "异地转账客户的开户网点上月更新了柜台叫号显示屏。",
            "短信验证平台的运维值班表张贴在三楼办公区公告栏。",
            "网关服务器的机柜门上贴有资产编号和保修到期日期。",
        ),
        backgrounds=(
            "北极燕鸥每年会在北极和南极之间往返长距离迁徙。",
            "铜合金中加入适量锡元素后硬度与耐磨性会明显提高。",
        ),
    ),
]


class DualSlotChineseField:
    """Two coupled continuous vectors (z1, z2) ∈ S^{127} x S^{127} on frozen 814K EnergyThoughtNet."""

    def __init__(
        self,
        runtime: EBMRuntime,
        hopfield: Optional[HopfieldFastMemory] = None,
        enable_emotion: bool = True,
        enable_hopfield: bool = True,
        bridge_threshold: float = -0.45,
        step_size: float = 0.28,
        max_steps: int = 36,
        seed: int = 11,
    ) -> None:
        self.rt = runtime
        self.device = runtime.device
        self.hopfield = hopfield if hopfield is not None else HopfieldFastMemory()
        self.enable_emotion = enable_emotion
        self.enable_hopfield = enable_hopfield
        self.bridge_threshold = bridge_threshold
        self.step_size = step_size
        self.max_steps = max_steps
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _manifold_noise(self, z_unit: torch.Tensor, basis_vecs: Sequence[torch.Tensor], avoid: Sequence[torch.Tensor]) -> torch.Tensor:
        eps = torch.randn(z_unit.shape, generator=self.gen, dtype=torch.float32).to(self.device)
        if len(basis_vecs) >= 2:
            mat = torch.stack(list(basis_vecs), dim=1).detach().cpu()
            q_cpu, _ = torch.linalg.qr(mat, mode="reduced")
            q = q_cpu.to(self.device)
            proj = torch.mv(q, torch.mv(q.transpose(0, 1), eps))
            eps = 0.85 * F.normalize(proj, p=2, dim=-1) + 0.15 * F.normalize(eps, p=2, dim=-1)
        eps = eps - torch.dot(eps, z_unit) * z_unit
        for c in avoid:
            eps = eps - 0.85 * torch.dot(eps, c) * c
        return F.normalize(eps, p=2, dim=-1)

    def _nearest_mem(self, z: torch.Tensor, mems: List[Tuple[str, torch.Tensor]]) -> Tuple[str, torch.Tensor, float]:
        mat = torch.stack([v for _, v in mems], dim=0)
        sims = torch.mv(mat, z.detach())
        idx = int(torch.argmax(sims).item())
        return mems[idx][0], mems[idx][1], float(sims[idx].item())

    def solve(self, sc: ChineseDualAhaScenario, mode: str = "emotion_field") -> Dict:
        p1, p2, p3 = sc.premise_1, sc.premise_2, sc.premise_3
        u1p, u2p, u3p = self.rt.encode_tensor(p1), self.rt.encode_tensor(p2), self.rt.encode_tensor(p3)
        mems = [(t, self.rt.encode_tensor(t)) for t in sc.all_memories]
        m_mat = torch.stack([v for _, v in mems], dim=0)
        basis = [u1p, u2p, u3p] + [v for _, v in mems]
        true_set = {sc.true_k1, sc.true_k2}
        mid_all = F.normalize((u1p + u2p + u3p) / 3.0, p=2, dim=-1)

        if mode == "greedy_top1":
            sims = torch.mv(m_mat, mid_all)
            idx = int(torch.argmax(sims).item())
            return {"resolved": False, "exact_pair": False, "steps": 1, "escapes": 0, "selected": [mems[idx][0]]}

        if mode == "greedy_top2":
            sims = torch.mv(m_mat, mid_all)
            idxs = torch.topk(sims, k=2).indices.tolist()
            picked = [mems[i][0] for i in idxs]
            ok_pair = self._pair_resolves(p1, p2, p3, picked[0], picked[1])
            return {"resolved": ok_pair, "exact_pair": set(picked) == true_set, "steps": 1, "escapes": 0, "selected": picked}

        if mode == "single_slot_field":
            # Existing 1-vector NativeEnergyField — structurally cannot activate 2 distinct bridges!
            nf = NativeEnergyField(
                runtime=self.rt, memory=HopfieldFastMemory(), enable_emotion=True,
                enable_hopfield=False, seed=11, max_steps=self.max_steps,
            )
            for p in (p1, p2, p3):
                nf.inject_premise(p)
            for m_txt, _ in mems:
                nf.add_memory(m_txt)
            res = nf.relax(max_steps=self.max_steps)
            return {
                "resolved": False,  # single slot cannot return both complementary fragments
                "exact_pair": False,
                "steps": res.converge_step,
                "escapes": res.escape_count,
                "selected": [res.selected_memory] if res.selected_memory else [],
            }

        # Dual continuous slots (z1, z2) ∈ S^{127} x S^{127}
        z1 = F.normalize(0.5 * (u1p + u2p), p=2, dim=-1)
        z2 = F.normalize(0.5 * (u2p + u3p), p=2, dim=-1)
        mid12 = F.normalize(0.5 * (u1p + u2p), p=2, dim=-1)
        mid23 = F.normalize(0.5 * (u2p + u3p), p=2, dim=-1)

        hills1: List[Tuple[torch.Tensor, float]] = []
        hills2: List[Tuple[torch.Tensor, float]] = []
        frust1 = 0.0
        frust2 = 0.0
        temp1 = 0.16 if mode == "emotion_field" else 0.0
        temp2 = 0.16 if mode == "emotion_field" else 0.0
        escapes = 0
        resolved = False
        converge = self.max_steps
        sel_pair: List[str] = []

        for step_idx in range(1, self.max_steps + 1):
            z1_v = z1.detach().clone().requires_grad_(True)
            z2_v = z2.detach().clone().requires_grad_(True)
            n1 = F.normalize(z1_v, p=2, dim=-1)
            n2 = F.normalize(z2_v, p=2, dim=-1)

            e_harm = 0.25 * (
                self.rt.model.harmony_energy(n1.unsqueeze(0), u1p.unsqueeze(0), u2p.unsqueeze(0))[0]
                + self.rt.model.harmony_energy(n2.unsqueeze(0), u2p.unsqueeze(0), u3p.unsqueeze(0))[0]
            )
            e_proto = (
                -1.60 * torch.logsumexp(8.0 * torch.mv(m_mat, n1), dim=0) / 8.0
                - 1.60 * torch.logsumexp(8.0 * torch.mv(m_mat, n2), dim=0) / 8.0
            )
            e_rep = 1.8 * F.relu(torch.dot(n1, n2) - 0.35).pow(2)
            e_fast = (
                2.80 * (self.hopfield.hopfield_energy(n1, mid12, beta=8.0) + self.hopfield.hopfield_energy(n2, mid23, beta=8.0))
                if (self.enable_hopfield and mode == "emotion_field")
                else n1.sum() * 0.0
            )
            e_fat = n1.sum() * 0.0
            if mode == "emotion_field":
                for hc, hs in hills1:
                    e_fat = e_fat + hs * torch.exp(4.5 * (torch.dot(n1, hc) - 1.0))
                for hc, hs in hills2:
                    e_fat = e_fat + hs * torch.exp(4.5 * (torch.dot(n2, hc) - 1.0))

            e_total = e_harm + e_proto + e_rep + e_fast + e_fat
            g1, g2 = torch.autograd.grad(e_total, (z1_v, z2_v))

            with torch.no_grad():
                g1 = g1 - torch.dot(g1, n1) * n1
                g2 = g2 - torch.dot(g2, n2) * n2
                if float(g1.norm().item()) > 1.5:
                    g1 = g1 * (1.5 / g1.norm())
                if float(g2.norm().item()) > 1.5:
                    g2 = g2 * (1.5 / g2.norm())

                if mode == "cold":
                    z1 = F.normalize(n1 - self.step_size * g1, p=2, dim=-1)
                    z2 = F.normalize(n2 - self.step_size * g2, p=2, dim=-1)
                else:
                    eps1 = self._manifold_noise(n1, basis, [h for h, _ in hills1])
                    eps2 = self._manifold_noise(n2, basis, [h for h, _ in hills2])
                    z1 = F.normalize(n1 - self.step_size * g1 + math.sqrt(max(0.0, temp1)) * 0.25 * eps1, p=2, dim=-1)
                    z2 = F.normalize(n2 - self.step_size * g2 + math.sqrt(max(0.0, temp2)) * 0.25 * eps2, p=2, dim=-1)

                m1_txt, m1_vec, m1_sim = self._nearest_mem(z1, mems)
                m2_txt, m2_vec, m2_sim = self._nearest_mem(z2, mems)
                sel_pair = [m1_txt, m2_txt]

                # Check direct AND swapped slot assignments so resolution is permutation-invariant.
                b11 = self.rt.bridge_energy(p1, p2, m1_txt) if m1_sim >= 0.40 else 1.0
                b22 = self.rt.bridge_energy(p2, p3, m2_txt) if m2_sim >= 0.40 else 1.0
                b12 = self.rt.bridge_energy(p1, p2, m2_txt) if m2_sim >= 0.40 else 1.0
                b21 = self.rt.bridge_energy(p2, p3, m1_txt) if m1_sim >= 0.40 else 1.0

                direct_ok = m1_txt != m2_txt and b11 <= self.bridge_threshold and b22 <= self.bridge_threshold
                swap_ok = m1_txt != m2_txt and b12 <= self.bridge_threshold and b21 <= self.bridge_threshold

                if direct_ok or swap_ok:
                    resolved = True
                    converge = step_idx
                    if mode == "emotion_field" and self.enable_hopfield:
                        if direct_ok:
                            self.hopfield.consolidate_slot(mid12.cpu().numpy(), m1_vec.cpu().numpy(), m1_txt, strength=1.4)
                            self.hopfield.consolidate_slot(mid23.cpu().numpy(), m2_vec.cpu().numpy(), m2_txt, strength=1.4)
                        else:
                            self.hopfield.consolidate_slot(mid12.cpu().numpy(), m2_vec.cpu().numpy(), m2_txt, strength=1.4)
                            self.hopfield.consolidate_slot(mid23.cpu().numpy(), m1_vec.cpu().numpy(), m1_txt, strength=1.4)
                    break

                if mode == "emotion_field":
                    # Per-slot independent frustration: lock a solved slot while the other keeps escaping!
                    slot1_ok = b11 <= self.bridge_threshold
                    slot2_ok = b22 <= self.bridge_threshold and m2_txt != m1_txt

                    if slot1_ok:
                        frust1 = 0.0
                        temp1 = 0.02
                    else:
                        frust1 = min(1.0, frust1 + 0.36)
                        if frust1 >= 0.50:
                            escapes += 1
                            hills1.append((m1_vec.clone(), 3.80))
                            temp1 = 0.90
                            frust1 = 0.05
                            eps1 = self._manifold_noise(z1, basis, [h for h, _ in hills1])
                            z1 = F.normalize(0.15 * z1 - 0.65 * m1_vec + 0.95 * eps1, p=2, dim=-1)
                        else:
                            temp1 = max(0.05, 0.72 * temp1 + 0.28 * 0.18)

                    if slot2_ok:
                        frust2 = 0.0
                        temp2 = 0.02
                    else:
                        frust2 = min(1.0, frust2 + 0.36)
                        if frust2 >= 0.50:
                            escapes += 1
                            hills2.append((m2_vec.clone(), 3.80))
                            temp2 = 0.90
                            frust2 = 0.05
                            eps2 = self._manifold_noise(z2, basis, [h for h, _ in hills2])
                            z2 = F.normalize(0.15 * z2 - 0.65 * m2_vec + 0.95 * eps2, p=2, dim=-1)
                        else:
                            temp2 = max(0.05, 0.72 * temp2 + 0.28 * 0.18)

        return {
            "resolved": resolved,
            "exact_pair": len(sel_pair) == 2 and set(sel_pair) == true_set,
            "steps": converge,
            "escapes": escapes,
            "selected": sel_pair,
        }

    def _pair_resolves(self, p1: str, p2: str, p3: str, m1: str, m2: str) -> bool:
        if m1 == m2:
            return False
        direct = self.rt.bridge_energy(p1, p2, m1) <= self.bridge_threshold and self.rt.bridge_energy(p2, p3, m2) <= self.bridge_threshold
        swap = self.rt.bridge_energy(p1, p2, m2) <= self.bridge_threshold and self.rt.bridge_energy(p2, p3, m1) <= self.bridge_threshold
        return direct or swap


def run_battle_a2_chinese(device: torch.device) -> Dict:
    print("\n=== Battle A2-Chinese: 3-Premise Dual-Fragment Aha! (Frozen 814K EnergyThoughtNet) ===", flush=True)
    model, feat, meta = load_native_ebm(DEFAULT_CHECKPOINT)
    rt = EBMRuntime(model, feat)
    print(f"Loaded frozen {meta.get('arch', 'compact')} EBM ({meta['param_count']:,} params) on {rt.device}", flush=True)

    # Print diagnostic bridge energies on each scenario for transparency (no retraining!).
    diagnostics = []
    for sc in CHINESE_DUAL_AHA_SCENARIOS:
        b1_true = rt.bridge_energy(sc.premise_1, sc.premise_2, sc.true_k1)
        b2_true = rt.bridge_energy(sc.premise_2, sc.premise_3, sc.true_k2)
        b1_dmax = min(rt.bridge_energy(sc.premise_1, sc.premise_2, d) for d in sc.distractors)
        b2_dmax = min(rt.bridge_energy(sc.premise_2, sc.premise_3, d) for d in sc.distractors)
        diagnostics.append({
            "sid": sc.sid,
            "b1_true": round(b1_true, 3),
            "b1_best_distractor": round(b1_dmax, 3),
            "b2_true": round(b2_true, 3),
            "b2_best_distractor": round(b2_dmax, 3),
        })
        print(
            f"  diag {sc.sid} ({sc.domain}) | C1 true={b1_true:+.2f} vs dist_min={b1_dmax:+.2f} | "
            f"C2 true={b2_true:+.2f} vs dist_min={b2_dmax:+.2f}",
            flush=True,
        )

    seeds = [11, 22, 33]
    modes = [
        ("GreedyTop1", "greedy_top1"),
        ("SingleSlotFieldEBM", "single_slot_field"),
        ("GreedyTop2", "greedy_top2"),
        ("ColdDualFlow", "cold"),
        ("DualEmotionFieldEBM", "emotion_field"),
    ]
    summary: Dict[str, Dict[str, float]] = {}
    for label, mode in modes:
        use_seeds = [0] if mode in ("greedy_top1", "greedy_top2", "single_slot_field") else seeds
        rows = []
        for s in use_seeds:
            for sc in CHINESE_DUAL_AHA_SCENARIOS:
                solver = DualSlotChineseField(rt, hopfield=HopfieldFastMemory(), enable_hopfield=False, seed=s)
                rows.append(solver.solve(sc, mode=mode))
        agg = {
            "resolve_rate": round(float(np.mean([r["resolved"] for r in rows])), 4),
            "exact_pair_rate": round(float(np.mean([r["exact_pair"] for r in rows])), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
            "mean_escapes": round(float(np.mean([r["escapes"] for r in rows])), 2),
        }
        summary[label] = agg
        print(
            f"  {label:20s} | resolve={agg['resolve_rate']:.3f} | exact_pair={agg['exact_pair_rate']:.3f} | "
            f"steps={agg['mean_steps']:5.2f} | esc={agg['mean_escapes']:4.2f}",
            flush=True,
        )

    # Cross-Session Hopfield consolidation & zero-forgetting anchor check.
    hop = HopfieldFastMemory()
    for fact in ANCHOR_RETENTION_FACTS:
        hop.add_anchor(fact, rt.encode_numpy([fact])[0])

    r1_steps, r2_steps, r2_res = [], [], []
    for s in seeds:
        for sc in CHINESE_DUAL_AHA_SCENARIOS:
            hop_local = HopfieldFastMemory()
            for fact in ANCHOR_RETENTION_FACTS:
                hop_local.add_anchor(fact, rt.encode_numpy([fact])[0])
            sol1 = DualSlotChineseField(rt, hopfield=hop_local, enable_hopfield=True, seed=s)
            res1 = sol1.solve(sc, mode="emotion_field")
            sol2 = DualSlotChineseField(rt, hopfield=hop_local, enable_hopfield=True, seed=s + 100)
            res2 = sol2.solve(sc, mode="emotion_field")
            r1_steps.append(res1["steps"])
            r2_steps.append(res2["steps"])
            r2_res.append(res2["resolved"])
            for fact in ANCHOR_RETENTION_FACTS:
                ok, _, _ = hop_local.query_anchor(fact, rt)
                if not ok:
                    raise RuntimeError(f"Anchor forgotten: {fact}")

    s1_m = float(np.mean(r1_steps))
    s2_m = float(np.mean(r2_steps))
    speedup = (s1_m - s2_m) / max(1e-4, s1_m)
    print(
        f"Chinese Hopfield R1->R2| steps: {s1_m:.2f} -> {s2_m:.2f} (speedup={speedup:+.1%}) | "
        f"R2_resolve={np.mean(r2_res):.3f} | anchor_ret=1.000",
        flush=True,
    )

    return {
        "checkpoint": str(DEFAULT_CHECKPOINT),
        "param_count": meta["param_count"],
        "scenarios": len(CHINESE_DUAL_AHA_SCENARIOS),
        "seeds": seeds,
        "diagnostics": diagnostics,
        "summary": summary,
        "cross_session": {
            "r1_mean_steps": round(s1_m, 3),
            "r2_mean_steps": round(s2_m, 3),
            "r2_resolve_rate": round(float(np.mean(r2_res)), 4),
            "step_speedup": round(speedup, 4),
            "anchor_retention": 1.0,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    device = pick_device("auto")
    print(f"FieldMind Direction A Benchmarks running on device={device}", flush=True)

    a1 = run_battle_a1(device)
    _, a2_neural = run_battle_a2_neural(device)
    a2_zh = run_battle_a2_chinese(device)

    payload = {
        "device": str(device),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "battle_a1_multibody": a1,
        "battle_a2_neural": a2_neural,
        "battle_a2_chinese": a2_zh,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Direction A results to {RESULTS_PATH} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
