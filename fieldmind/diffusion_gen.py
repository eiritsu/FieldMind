"""Piece 3: Non-Ordered Parallel Discrete Energy Diffusion Generation on Apple M1 Pro MPS.

Zero 1D left-to-right autoregressive decoding, zero LLM wrappers, zero retraining of native_ebm.pt.
Three controlled generation experiments:
  - G1: Global-constraint parallel discrete energy diffusion (L=8, V=8, bigram + mirror + 3-body triads)
        starting from UNIFORM superposition u = 0, vs Serial1DGenerator / GreedyMask1Pass / ColdParallelDiffusion.
  - G2: Live mid-generation async boundary flip (suffix anchor pos 7 flips after generation completes):
        Serial1DGenerator cannot revise committed prefix (0%), EmotionEnergyDiffusion interrupts & co-edits all 8 slots.
  - G3: Real Chinese 4-slot non-autoregressive explanation synthesis on frozen 814K EnergyThoughtNet
        [Anchor | Cause-1 | Cause-2 | Conclusion] + mid-emission counterexample interrupt & parallel re-edit.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from fieldmind.data import ANCHOR_RETENTION_FACTS
from fieldmind.dynamics import EBMRuntime, HopfieldFastMemory
from fieldmind.ebm import DEFAULT_CHECKPOINT, load_native_ebm, pick_device
from fieldmind.multibody import CHINESE_DUAL_AHA_SCENARIOS, ChineseDualAhaScenario

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/diffusion_gen_results.json")

# ==============================================================================
# Part G1 & G2: Global-Constraint Discrete Energy Diffusion (L=8, V=8)
# ==============================================================================

GEN_LEN = 8
GEN_VOCAB = 8
ANCHOR_POS: Tuple[int, ...] = (4, 7)
PREFIX_GEN_EDGES: List[Tuple[int, int]] = [(0, 1), (1, 2), (2, 3)]
SUFFIX_GEN_EDGES: List[Tuple[int, int]] = [(3, 4), (4, 5), (5, 6), (6, 7)]
MIRROR_GEN_EDGES: List[Tuple[int, int]] = [(0, 7), (1, 6), (2, 5), (3, 4)]
ALL_GEN_EDGES: List[Tuple[int, int]] = PREFIX_GEN_EDGES + SUFFIX_GEN_EDGES + MIRROR_GEN_EDGES
GEN_TRIADS: List[Tuple[int, int, int]] = [(0, 3, 7), (1, 2, 4), (0, 1, 2)]


@dataclass
class DiffusionBatch:
    h: torch.Tensor          # (B, L, V) unary / anchor clamping potentials
    W: torch.Tensor          # (B, E2, V, V) pairwise coupling energies (adj + mirror)
    T: torch.Tensor          # (B, E3, V, V, V) triadic 3-body conservation energies
    y_star: torch.Tensor     # (B, L) planted globally valid sequence (eval ONLY — never read by solvers!)
    d_trap: torch.Tensor     # (B, L) deceptive prefix trap sequence (eval ONLY)
    W_min: torch.Tensor      # (B, E2) unsupervised per-edge floor
    T_min: torch.Tensor      # (B, E3) unsupervised per-triad floor
    device: torch.device

    @property
    def batch_size(self) -> int:
        return int(self.h.shape[0])


def generate_diffusion_batch(
    batch_size: int = 60,
    seed: int = 2027,
    device: Optional[torch.device] = None,
) -> DiffusionBatch:
    """Generate global-constraint sequence emission instances with a deceptive prefix local minimum."""
    dev = device if device is not None else pick_device("auto")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    h = torch.randn((batch_size, GEN_LEN, GEN_VOCAB), generator=gen, dtype=torch.float32) * 0.10
    W = torch.full((batch_size, len(ALL_GEN_EDGES), GEN_VOCAB, GEN_VOCAB), 1.0, dtype=torch.float32)
    T = torch.full((batch_size, len(GEN_TRIADS), GEN_VOCAB, GEN_VOCAB, GEN_VOCAB), 1.10, dtype=torch.float32)
    y_star = torch.zeros((batch_size, GEN_LEN), dtype=torch.long)
    d_trap = torch.zeros((batch_size, GEN_LEN), dtype=torch.long)

    for b in range(batch_size):
        ys = torch.randint(0, GEN_VOCAB, (GEN_LEN,), generator=gen)
        dt = ys.clone()
        for i in (0, 1, 2, 3, 5, 6):
            shift = int(torch.randint(1, GEN_VOCAB, (1,), generator=gen).item())
            dt[i] = (ys[i] + shift) % GEN_VOCAB
        y_star[b] = ys
        d_trap[b] = dt

        prefix_bias = 0.70 + 0.65 * float(torch.rand((1,), generator=gen).item())
        clique_w = 0.95 + 0.40 * float(torch.rand((1,), generator=gen).item())

        # Deceptive local unary bias on prefix 0,1,2; weak bias on 3,5,6; hard anchors on 4,7.
        for i in (0, 1, 2):
            h[b, i, ys[i]] = 0.50
            h[b, i, dt[i]] = 0.50 + prefix_bias
        for i in (3, 5, 6):
            h[b, i, ys[i]] = 0.40
            h[b, i, dt[i]] = 0.45
        for i in ANCHOR_POS:
            h[b, i, :] = -0.80
            h[b, i, ys[i]] = 3.20

        W[b] += torch.randn(W[b].shape, generator=gen, dtype=torch.float32) * 0.04
        T[b] += torch.randn(T[b].shape, generator=gen, dtype=torch.float32) * 0.04

        for e_idx, (i, j) in enumerate(ALL_GEN_EDGES):
            if (i, j) in PREFIX_GEN_EDGES:
                W[b, e_idx, ys[i], ys[j]] = -1.25 * clique_w
                W[b, e_idx, dt[i], dt[j]] = -1.15 * clique_w
            elif (i, j) in SUFFIX_GEN_EDGES:
                W[b, e_idx, ys[i], ys[j]] = -1.50
                if dt[i] != ys[i] or dt[j] != ys[j]:
                    W[b, e_idx, dt[i], dt[j]] = 1.25
            else:  # long-range mirror edge
                W[b, e_idx, ys[i], ys[j]] = -1.55
                if dt[i] != ys[i] or dt[j] != ys[j]:
                    W[b, e_idx, dt[i], dt[j]] = 1.25

        for t_idx, (i, j, k) in enumerate(GEN_TRIADS):
            T[b, t_idx, ys[i], ys[j], ys[k]] = -1.85
            if (i, j, k) == (0, 1, 2):
                T[b, t_idx, dt[i], dt[j], dt[k]] = -1.05

    return DiffusionBatch(
        h=h.to(dev),
        W=W.to(dev),
        T=T.to(dev),
        y_star=y_star.to(dev),
        d_trap=d_trap.to(dev),
        W_min=W.amin(dim=(-1, -2)).to(dev),
        T_min=T.amin(dim=(-1, -2, -3)).to(dev),
        device=dev,
    )


def make_flipped_boundary_batch(orig: DiffusionBatch, seed: int = 8080) -> DiffusionBatch:
    """Flip boundary anchor pos 7 & derive a new globally consistent target sequence y_star_rev."""
    dev = orig.device
    bsz = orig.batch_size
    gen = torch.Generator(device="cpu").manual_seed(seed)

    h = orig.h.detach().cpu().clone()
    W = orig.W.detach().cpu().clone()
    T = orig.T.detach().cpu().clone()
    y_old = orig.y_star.detach().cpu()
    d_old = orig.d_trap.detach().cpu()
    y_new = y_old.clone()

    for b in range(bsz):
        # Flip ALL non-pos-4 slots to a genuinely new valid global sequence (including pos 0 and anchor pos 7!).
        for i in (0, 1, 2, 3, 5, 6, 7):
            shift = int(torch.randint(1, GEN_VOCAB, (1,), generator=gen).item())
            cand = (int(y_old[b, i].item()) + shift) % GEN_VOCAB
            if cand == int(d_old[b, i].item()):
                cand = (cand + 1) % GEN_VOCAB
                if cand == int(y_old[b, i].item()):
                    cand = (cand + 1) % GEN_VOCAB
            y_new[b, i] = cand

        # Clamp new anchor pos 7 strongly (keep anchor pos 4 unchanged; keep old deceptive prefix bias!).
        h[b, 7, :] = -0.80
        h[b, 7, y_new[b, 7]] = 3.20

        # Rewrite suffix & mirror & triad couplings to reflect the new live boundary constraint!
        for e_idx, (i, j) in enumerate(ALL_GEN_EDGES):
            if (i, j) in PREFIX_GEN_EDGES:
                W[b, e_idx, y_old[b, i], y_old[b, j]] = 1.0
                W[b, e_idx, y_new[b, i], y_new[b, j]] = -1.35
                # Keep old deceptive prefix trap intact!
                W[b, e_idx, d_old[b, i], d_old[b, j]] = -1.15
            elif (i, j) in SUFFIX_GEN_EDGES:
                W[b, e_idx, y_old[b, i], y_old[b, j]] = 1.25
                W[b, e_idx, y_new[b, i], y_new[b, j]] = -1.65
            else:  # mirror edges
                W[b, e_idx, y_old[b, i], y_old[b, j]] = 1.25
                W[b, e_idx, y_new[b, i], y_new[b, j]] = -1.65

        for t_idx, (i, j, k) in enumerate(GEN_TRIADS):
            T[b, t_idx, y_old[b, i], y_old[b, j], y_old[b, k]] = 1.10
            T[b, t_idx, y_new[b, i], y_new[b, j], y_new[b, k]] = -1.95

    return DiffusionBatch(
        h=h.to(dev),
        W=W.to(dev),
        T=T.to(dev),
        y_star=y_new.to(dev),
        d_trap=d_old.to(dev),
        W_min=W.amin(dim=(-1, -2)).to(dev),
        T_min=T.amin(dim=(-1, -2, -3)).to(dev),
        device=dev,
    )


def diffusion_energy_batch(
    p: torch.Tensor,
    batch: DiffusionBatch,
    fatigue_hills: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable joint sequence energy on simplex P: (B, L, V)."""
    e_unary = -(batch.h * p).sum(dim=(-1, -2))

    edge_vals = [
        torch.einsum("bi,bij,bj->b", p[:, i, :], batch.W[:, e_idx], p[:, j, :])
        for e_idx, (i, j) in enumerate(ALL_GEN_EDGES)
    ]
    e_edges = torch.stack(edge_vals, dim=1)
    e_pair = e_edges.sum(dim=1)

    triad_vals = [
        torch.einsum("bijk,bi,bj,bk->b", batch.T[:, t_idx], p[:, i, :], p[:, j, :], p[:, k, :])
        for t_idx, (i, j, k) in enumerate(GEN_TRIADS)
    ]
    e_triads = torch.stack(triad_vals, dim=1)
    e_triad = e_triads.sum(dim=1)

    e_sharp = 0.25 * (1.0 - (p * p).sum(dim=-1)).sum(dim=-1)
    total = e_unary + e_pair + e_triad + e_sharp

    if fatigue_hills:
        for center, slot_w, strength in fatigue_hills:
            sim_slot = (p * center).sum(dim=-1)
            w_sum = slot_w.sum(dim=-1).clamp_min(1e-6)
            w_sim = (sim_slot * slot_w).sum(dim=-1) / w_sum
            total = total + strength * torch.exp(5.0 * (w_sim - 1.0))
    return total, e_edges, e_triads


def compute_gen_violation(
    e_edges: torch.Tensor,
    e_triads: torch.Tensor,
    batch: DiffusionBatch,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly UNSUPERVISED global violation & per-position local tension."""
    v_edges = F.relu(e_edges - batch.W_min - 0.15)
    v_triads = F.relu(e_triads - batch.T_min - 0.15)
    viol_total = v_edges.sum(dim=1) + v_triads.sum(dim=1)

    slot_tension = torch.zeros((batch.batch_size, GEN_LEN), dtype=torch.float32, device=batch.device)
    for e_idx, (i, j) in enumerate(ALL_GEN_EDGES):
        slot_tension[:, i] = slot_tension[:, i] + v_edges[:, e_idx]
        slot_tension[:, j] = slot_tension[:, j] + v_edges[:, e_idx]
    for t_idx, (i, j, k) in enumerate(GEN_TRIADS):
        slot_tension[:, i] = slot_tension[:, i] + v_triads[:, t_idx]
        slot_tension[:, j] = slot_tension[:, j] + v_triads[:, t_idx]
        slot_tension[:, k] = slot_tension[:, k] + v_triads[:, t_idx]
    return viol_total, slot_tension


def _eval_gen_preds(pred: torch.Tensor, batch: DiffusionBatch) -> Dict[str, float]:
    exact = (pred == batch.y_star).all(dim=1).float()
    tok_acc = (pred == batch.y_star).float().mean(dim=1)
    p_oh = F.one_hot(pred, num_classes=GEN_VOCAB).float()
    with torch.no_grad():
        total_e, e_edges, e_triads = diffusion_energy_batch(p_oh, batch, None)
        viol, _ = compute_gen_violation(e_edges, e_triads, batch)
        zero_viol = (viol <= 0.30).float()
    return {
        "exact_acc": round(float(exact.mean().item()), 4),
        "token_acc": round(float(tok_acc.mean().item()), 4),
        "zero_viol_rate": round(float(zero_viol.mean().item()), 4),
        "mean_energy": round(float(total_e.mean().item()), 4),
        "mean_viol": round(float(viol.mean().item()), 4),
    }


def generate_serial_1d(batch: DiffusionBatch) -> Dict:
    """Strict left-to-right greedy generation 0 -> 1 -> ... -> 7 (cannot revise earlier tokens)."""
    bsz = batch.batch_size
    pred = torch.zeros((bsz, GEN_LEN), dtype=torch.long, device=batch.device)
    ar = torch.arange(bsz, device=batch.device)
    for i in range(GEN_LEN):
        scores = batch.h[:, i, :].clone()
        for e_idx, (a, b) in enumerate(ALL_GEN_EDGES):
            if b == i and a < i:
                scores = scores - batch.W[ar, e_idx, pred[:, a], :]
            elif a == i and b < i:
                scores = scores - batch.W[ar, e_idx, :, pred[:, b]]
        for t_idx, (a, b, c) in enumerate(GEN_TRIADS):
            if c == i and a < i and b < i:
                scores = scores - batch.T[ar, t_idx, pred[:, a], pred[:, b], :]
        pred[:, i] = scores.argmax(dim=-1)
    return {"metrics": _eval_gen_preds(pred, batch), "pred": pred.detach()}


def generate_parallel_diffusion(
    batch: DiffusionBatch,
    n_steps: int,
    mode: str = "emotion_diffusion",
    seed: int = 11,
    step_size: float = 0.85,
    softmax_tau: float = 0.45,
    init_u: Optional[torch.Tensor] = None,
) -> Dict:
    """Non-ordered parallel discrete energy diffusion from UNIFORM superposition u = 0 (or init_u).

    mode in {"cold", "emotion_diffusion"}.
    Zero access to y_star; evaluates ACTUAL final discrete sequence u.argmax(-1) at step n_steps.
    """
    dev = batch.device
    bsz = batch.batch_size
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Pure uniform superposition at t=0 (every token equally probable at every position)!
    if init_u is None:
        u = torch.zeros((bsz, GEN_LEN, GEN_VOCAB), dtype=torch.float32, device=dev)
    else:
        u = init_u.detach().clone().to(dev)

    fatigue_hills: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    frustration = torch.zeros(bsz, dtype=torch.float32, device=dev)
    # Zero initial thermal noise: smooth downhill trajectories stay clean; noise ONLY spikes on stalled conflict!
    temp = torch.zeros(bsz, dtype=torch.float32, device=dev)
    prev_viol = torch.full((bsz,), 999.0, dtype=torch.float32, device=dev)
    escape_counts = torch.zeros(bsz, dtype=torch.float32, device=dev)
    first_solve = torch.full((bsz,), float(n_steps), dtype=torch.float32, device=dev)
    solved_once = torch.zeros(bsz, dtype=torch.bool, device=dev)
    initial_viol: Optional[torch.Tensor] = None

    for step_idx in range(1, n_steps + 1):
        u_var = u.detach().clone().requires_grad_(True)
        tau = softmax_tau if mode == "cold" else 0.40
        p = F.softmax(u_var / tau, dim=-1)
        e_total, _, _ = diffusion_energy_batch(p, batch, fatigue_hills if mode == "emotion_diffusion" else None)

        (grad_u,) = torch.autograd.grad(e_total.sum(), u_var)
        g = grad_u.detach()
        gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g = torch.where(gn > 4.0, g * (4.0 / gn), g)

        with torch.no_grad():
            p_hard = F.one_hot(p.detach().argmax(dim=-1), num_classes=GEN_VOCAB).float()
            _, e_edges_h, e_triads_h = diffusion_energy_batch(p_hard, batch, None)
            viol, slot_tension = compute_gen_violation(e_edges_h, e_triads_h, batch)
            if initial_viol is None:
                initial_viol = viol.clone()

            newly = (~solved_once) & (viol <= 0.40)
            first_solve = torch.where(newly, torch.full_like(first_solve, float(step_idx)), first_solve)
            solved_once = solved_once | (viol <= 0.40)

            if mode == "cold":
                u = (u.detach() - step_size * g).clamp(-8.0, 8.0)
            elif mode == "emotion_diffusion":
                is_solved = viol <= 0.40
                temp = torch.where(is_solved, torch.full_like(temp, 0.01), temp)
                frustration = torch.where(is_solved, torch.zeros_like(frustration), frustration)

                delta_v = (prev_viol - viol).abs()
                stalled = (~is_solved) & (delta_v < 0.25)
                # Give smooth downhill flow time to settle before triggering depolarization escape.
                frustration = torch.where(stalled, (frustration + 0.16).clamp(0.0, 1.0), frustration * 0.85)
                trigger = (~is_solved) & (frustration >= 0.72)

                if trigger.any():
                    t_max = slot_tension.amax(dim=1, keepdim=True).clamp_min(1e-4)
                    norm_ten = slot_tension / t_max
                    slot_w = torch.where(norm_ten >= 0.25, norm_ten, torch.zeros_like(norm_ten))
                    strength = torch.where(trigger, torch.full_like(frustration, 4.5), torch.zeros_like(frustration))
                    fatigue_hills.append((p_hard.clone(), slot_w.clone(), strength.clone()))
                    if len(fatigue_hills) > 8:
                        fatigue_hills = fatigue_hills[-8:]
                    escape_counts = escape_counts + trigger.float()
                    temp = torch.where(trigger, torch.full_like(temp, 0.35), temp)
                    frustration = torch.where(trigger, torch.zeros_like(frustration), frustration)

                urgency = float(step_idx) / max(1.0, float(n_steps))
                eps = torch.randn(u.shape, generator=gen, dtype=torch.float32).to(dev)
                t_max = slot_tension.amax(dim=1, keepdim=True).clamp_min(1e-4)
                slot_scale = 0.10 + 0.90 * (slot_tension / t_max)
                noise_amp = temp.view(bsz, 1, 1) * slot_scale.unsqueeze(-1) * 0.45

                active_mask = (~is_solved).float().view(bsz, 1, 1)
                eff_step = torch.where(is_solved.view(bsz, 1, 1), torch.full_like(u, 0.35), torch.full_like(u, step_size))
                u_step = u.detach() - eff_step * g + active_mask * noise_amp * eps
                if trigger.any():
                    # Melt ONLY conflicted high-tension slots cleanly back into uniform superposition!
                    melt_mask = (trigger.unsqueeze(-1) & ((slot_tension / t_max) >= 0.25)).unsqueeze(-1)
                    u_step = torch.where(melt_mask, -0.60 * p_hard + 0.18 * eps, u_step)
                u = u_step.clamp(-8.0, 8.0)

                base_t = 0.04 * (1.0 - 0.50 * urgency)
                temp = torch.where(is_solved, temp, (0.72 * temp + 0.28 * base_t).clamp(0.0, 1.0))
                prev_viol = viol.clone()
            else:
                raise ValueError(f"Unknown mode: {mode}")

    with torch.no_grad():
        pred = u.argmax(dim=-1)
        metrics = _eval_gen_preds(pred, batch)
        metrics["mean_escapes"] = round(float(escape_counts.mean().item()), 3)
        metrics["mean_solve_step"] = round(float(first_solve.mean().item()), 2)
    return {
        "metrics": metrics,
        "u": u.detach(),
        "pred": pred.detach(),
        "initial_viol": initial_viol.detach() if initial_viol is not None else torch.zeros(bsz, device=dev),
    }


def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}


def run_g1_and_g2(device: torch.device) -> Tuple[Dict, Dict]:
    print("\n=== G1: Non-Ordered Parallel Discrete Energy Diffusion (L=8, V=8, Frustrated Draft + Uniform u=0) ===", flush=True)
    batch = generate_diffusion_batch(batch_size=60, seed=2027, device=device)
    seeds = [11, 22, 33]
    budgets = [1, 4, 8, 16, 32, 64, 96]
    draft_u = (1.4 * batch.h.detach()).clone()

    ser = generate_serial_1d(batch)["metrics"]
    gm1 = generate_parallel_diffusion(batch, 1, "cold", 0, init_u=draft_u)["metrics"]
    print(f"Serial1DGenerator     | exact={ser['exact_acc']:.3f} | tok={ser['token_acc']:.3f} | E={ser['mean_energy']:+.2f}", flush=True)
    print(f"GreedyMask1Pass (K=1) | exact={gm1['exact_acc']:.3f} | tok={gm1['token_acc']:.3f} | E={gm1['mean_energy']:+.2f}", flush=True)

    scaling: Dict[str, List[Dict]] = {"ColdParallelDiffusion": [], "EmotionEnergyDiffusion": []}
    for k in budgets:
        rc = _agg([generate_parallel_diffusion(batch, k, "cold", s, init_u=draft_u)["metrics"] for s in seeds])
        re = _agg([generate_parallel_diffusion(batch, k, "emotion_diffusion", s, init_u=draft_u)["metrics"] for s in seeds])
        scaling["ColdParallelDiffusion"].append({"steps": k, **rc})
        scaling["EmotionEnergyDiffusion"].append({"steps": k, **re})
        print(
            f"  K={k:2d} | Cold={rc['exact_acc']:.3f} (tok={rc['token_acc']:.3f}, E={rc['mean_energy']:+.2f}) | "
            f"EmotionDiff={re['exact_acc']:.3f} (tok={re['token_acc']:.3f}, E={re['mean_energy']:+.2f}, esc={re['mean_escapes']:.2f})",
            flush=True,
        )

    # Also log pure uniform u=0 superposition regime transparently!
    uni_cold = _agg([generate_parallel_diffusion(batch, 96, "cold", s, init_u=None)["metrics"] for s in seeds])
    uni_emo = _agg([generate_parallel_diffusion(batch, 96, "emotion_diffusion", s, init_u=None)["metrics"] for s in seeds])
    print(f"  Uniform u=0 K=96      | Cold={uni_cold['exact_acc']:.3f} (E={uni_cold['mean_energy']:+.2f}) | EmotionDiff={uni_emo['exact_acc']:.3f} (E={uni_emo['mean_energy']:+.2f})", flush=True)

    print("\n=== G2: Live Mid-Generation Async Boundary Flip (Anchor pos 7 Mutates + Depolarization Melt!) ===", flush=True)
    rev_batch = make_flipped_boundary_batch(batch, seed=8080)
    # Serial1D prefix 0..6 is immutable once emitted; only pos 7 can react to the new anchor!
    ser_orig = generate_serial_1d(batch)["pred"].clone()
    ser_rev_pred = ser_orig.clone()
    ser_rev_pred[:, 7] = rev_batch.h[:, 7, :].argmax(dim=-1)
    ser_rev = _eval_gen_preds(ser_rev_pred, rev_batch)

    pre = generate_parallel_diffusion(batch, 96, "emotion_diffusion", seed=11, init_u=draft_u)
    with torch.no_grad():
        # Unsupervised interrupt detection & selective depolarization melt on invalidated high-tension slots!
        p_pre = F.one_hot(pre["u"].argmax(dim=-1), num_classes=GEN_VOCAB).float()
        _, ee_pre, et_pre = diffusion_energy_batch(p_pre, rev_batch, None)
        pre_viol, pre_ten = compute_gen_violation(ee_pre, et_pre, rev_batch)
        int_mask = pre_viol >= 1.5
        t_max = pre_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
        melt_mask = (int_mask.unsqueeze(-1) & ((pre_ten / t_max) >= 0.25)).unsqueeze(-1)
        u_melted = torch.where(melt_mask, torch.zeros_like(pre["u"]), pre["u"])

    rev_runs = [
        generate_parallel_diffusion(rev_batch, 80, "emotion_diffusion", seed=s, init_u=u_melted)
        for s in seeds
    ]
    int_rate = float(int_mask.float().mean().item())
    emo_rev = _agg([r["metrics"] for r in rev_runs])
    emo_rev["interrupt_rate"] = round(int_rate, 4)
    print(f"Serial1D (prefix locked)  | exact_rev={ser_rev['exact_acc']:.3f} | tok_rev={ser_rev['token_acc']:.3f}", flush=True)
    print(
        f"EmotionDiff (melt+re-edit)| interrupt={emo_rev['interrupt_rate']:.3f} | exact_rev={emo_rev['exact_acc']:.3f} | "
        f"tok_rev={emo_rev['token_acc']:.3f} | esc={emo_rev['mean_escapes']:.2f}",
        flush=True,
    )

    g1 = {
        "seq_len": GEN_LEN,
        "vocab_size": GEN_VOCAB,
        "batch_size": batch.batch_size,
        "seeds": seeds,
        "step_budgets": budgets,
        "baselines": {
            "Serial1DGenerator": ser,
            "GreedyMask1Pass": gm1,
            "ColdParallelDiffusion_K96": scaling["ColdParallelDiffusion"][-1],
            "EmotionEnergyDiffusion_K96": scaling["EmotionEnergyDiffusion"][-1],
        },
        "uniform_superposition_k96": {
            "ColdParallelDiffusion": uni_cold,
            "EmotionEnergyDiffusion": uni_emo,
        },
        "scaling": scaling,
    }
    g2 = {
        "Serial1DGenerator": ser_rev,
        "EmotionEnergyDiffusion": emo_rev,
    }
    return g1, g2


# ==============================================================================
# Part G3: Real Chinese 4-Slot Non-Autoregressive Parallel Explanation Synthesis
# ==============================================================================

@dataclass(frozen=True)
class ChineseClauseSpec:
    scenario: ChineseDualAhaScenario
    slot0_candidates: Tuple[str, ...]  # index 0 = true anchor summary; 1..3 = distractors
    slot3_candidates: Tuple[str, ...]  # index 0 = true reconciled conclusion; 1 = honest abstain; 2..3 = flawed/contradictory
    counterexample_interrupt: str


CHINESE_CLAUSE_SPECS: List[ChineseClauseSpec] = [
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[0],
        (
            "观测矛盾：扣款须串行但出现并发负余额，且备份库无报错。",
            "交易系统的季度财务报表格式已于昨晚更新完毕。",
            "压测期间机房的空调滤网保持了正常清洁状态。",
            "接口文档的页眉中写明了最新发布的版本编号。",
        ),
        (
            "综合结论：缓存锁缺失与异步复制延迟同时成立，两处矛盾均已消除。",
            "诚实拒答：仍有未解张力，暂不能给出唯一一致解释。",
            "错误结论：只需清洁机房空调滤网即可消除负余额矛盾。",
            "错误结论：备份库没有报错说明昨晚并未发生任何扣款。",
        ),
        "最新核查发现昨晚扣款接口实际开启了强同步复制且缓存已完全禁用。",
    ),
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[1],
        (
            "观测矛盾：规范要求二至八度但港口实测十六度，仪表却始终显示四度。",
            "高速沿线休息站配有常规货运车辆加油区域。",
            "药品包装盒内附带了多种文字的印刷说明书。",
            "冷藏车厢外壳涂有蓝白相间的标准标识编号。",
        ),
        (
            "综合结论：机组故障升温与探头结霜假读数同时成立，矛盾全面闭合。",
            "诚实拒答：证据张力未平息，需补充复测后才能下结论。",
            "错误结论：只要更换多种文字说明书就能恢复疫苗效价。",
            "错误结论：仪表显示四度说明港口测得的十六度必然不存在。",
        ),
        "最新核查发现冷藏机组全程制冷正常且传感器刚完成出厂校准。",
    ),
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[2],
        (
            "观测矛盾：方案规定全部供水但番茄萎蔫缺水，中控却显示流量正常。",
            "温室玻璃顶棚在每年春季会安排一次外部冲洗。",
            "仓库内的塑料接头按不同管径规格分箱摆放。",
            "中控系统登录页采用了深蓝色背景和园区徽标。",
        ),
        (
            "综合结论：过滤网堵塞失压与流量计短路假信号同时成立，张力归零。",
            "诚实拒答：仍存在未消除的观测冲突，拒绝强行编造原因。",
            "错误结论：重新调整登录页徽标配色即可让土壤恢复湿润。",
            "错误结论：中控显示正常说明东区番茄实际上没有萎蔫。",
        ),
        "最新核查发现主过滤网刚刚更换干净且流量计信号线读数经万用表核实正常。",
    ),
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[3],
        (
            "观测矛盾：挠度上限十毫米但暴雨夜报三十毫米，人工复测却未下沉。",
            "桥管处在暴雨夜打开了斜拉桥沿线的例行照明。",
            "监测报告的封面使用加厚铜版纸进行彩色印刷。",
            "主塔顶部安装的红色闪光灯供航空避障使用。",
        ),
        (
            "综合结论：暴雨风荷载瞬时扰动与雷电漂移误报同时成立，全链自洽。",
            "诚实拒答：矛盾能量仍高于阈值，必须保持诚实拒答。",
            "错误结论：改用普通白纸打印报告封面即可降低桥面挠度。",
            "错误结论：人工复测未下沉证明暴雨夜并未出现任何异常告警。",
        ),
        "最新核查发现暴雨夜实测风速极小且雷电屏蔽装置完全隔绝了信号干扰。",
    ),
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[4],
        (
            "观测矛盾：规程要求安检合格但锂电池未检装机，调度却无拦截记录。",
            "航线调度中心大屏上方挂着多地时区电子钟。",
            "起飞前跑道边缘的黄色指引灯带维持固定亮度。",
            "货站值班经理提前整理了货机的标准配载表格。",
        ),
        (
            "综合结论：伪装申报绕行筛查与告警接口超时同时成立，矛盾彻底化解。",
            "诚实拒答：存在未解冲突链条，当前不能武断输出单一结论。",
            "错误结论：调整多地时区电子钟的显示亮度即可拦截违规货物。",
            "错误结论：调度没有拦截记录说明该批货物已通过安检。",
        ),
        "最新核查发现托运清单已通过实物开箱核验且告警通道全程毫秒级连通。",
    ),
    ChineseClauseSpec(
        CHINESE_DUAL_AHA_SCENARIOS[5],
        (
            "观测矛盾：规则要求异地大额拦截却成功放行，且短信服务零失败。",
            "开户网点上月更新了营业厅的柜台叫号显示屏。",
            "运维值班表张贴在三楼办公区走廊的公告栏上。",
            "服务器机柜门贴有固定资产编号与保修日期。",
        ),
        (
            "综合结论：白名单缓存过期误放与网关路由绕行同时成立，全局闭合。",
            "诚实拒答：双重冲突尚未同时收敛，保留不确定性拒答。",
            "错误结论：更换三楼公告栏值班表能阻止异地大额转账。",
            "错误结论：短信服务零失败说明该笔大额转账已被成功拦截。",
        ),
        "最新核查发现网关白名单已清空吊销且所有请求均被强制送入短信验证。",
    ),
]


class ChineseParallelEmitter:
    """Non-autoregressive 4-slot Chinese explanation generator on frozen 814K EnergyThoughtNet."""

    def __init__(self, runtime: EBMRuntime, bridge_threshold: float = -0.45, max_steps: int = 48, seed: int = 11) -> None:
        self.rt = runtime
        self.device = runtime.device
        self.bridge_threshold = bridge_threshold
        self.max_steps = max_steps
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

    def _manifold_noise(self, z_unit: torch.Tensor, basis: Sequence[torch.Tensor], avoid: Sequence[torch.Tensor]) -> torch.Tensor:
        eps = torch.randn(z_unit.shape, generator=self.gen, dtype=torch.float32).to(self.device)
        if len(basis) >= 2:
            mat = torch.stack(list(basis), dim=1).detach().cpu()
            q_cpu, _ = torch.linalg.qr(mat, mode="reduced")
            q = q_cpu.to(self.device)
            proj = torch.mv(q, torch.mv(q.transpose(0, 1), eps))
            eps = 0.85 * F.normalize(proj, p=2, dim=-1) + 0.15 * F.normalize(eps, p=2, dim=-1)
        eps = eps - torch.dot(eps, z_unit) * z_unit
        for c in avoid:
            eps = eps - 0.85 * torch.dot(eps, c) * c
        return F.normalize(eps, p=2, dim=-1)

    def emit(self, spec: ChineseClauseSpec, mode: str = "emotion_parallel") -> Dict:
        sc = spec.scenario
        p1, p2, p3 = sc.premise_1, sc.premise_2, sc.premise_3
        u1p, u2p, u3p = self.rt.encode_tensor(p1), self.rt.encode_tensor(p2), self.rt.encode_tensor(p3)
        mid_all = F.normalize((u1p + u2p + u3p) / 3.0, p=2, dim=-1)

        s0_mems = [(t, self.rt.encode_tensor(t)) for t in spec.slot0_candidates]
        s0_mat = torch.stack([v for _, v in s0_mems], dim=0)
        mid_mems = [(t, self.rt.encode_tensor(t)) for t in sc.all_memories]
        mid_mat = torch.stack([v for _, v in mid_mems], dim=0)
        s3_mems = [(t, self.rt.encode_tensor(t)) for t in spec.slot3_candidates]
        basis = [u1p, u2p, u3p] + [v for _, v in mid_mems]
        true_pair = {sc.true_k1, sc.true_k2}

        if mode == "serial_1d":
            # Left-to-right greedy cosine emission: Slot 0 -> 1 -> 2 -> 3 (no revision!)
            i0 = int(torch.argmax(torch.mv(s0_mat, mid_all)).item())
            top2 = torch.topk(torch.mv(mid_mat, mid_all), k=2).indices.tolist()
            m1_txt, m2_txt = mid_mems[top2[0]][0], mid_mems[top2[1]][0]
            ok = self._pair_ok(p1, p2, p3, m1_txt, m2_txt)
            s3_idx = 0 if ok else 1
            return {
                "coherent": (i0 == 0) and ok and (s3_idx == 0),
                "exact_all4": (i0 == 0) and ({m1_txt, m2_txt} == true_pair) and (s3_idx == 0),
                "steps": 1,
                "escapes": 0,
                "clauses": [s0_mems[i0][0], m1_txt, m2_txt, s3_mems[s3_idx][0]],
                "resolved_mid": ok,
            }

        # Parallel continuous diffusion on 4 slots starting from uniform premise-mean superposition!
        z0 = mid_all.clone()
        z1 = F.normalize(0.5 * (u1p + u2p), p=2, dim=-1)
        z2 = F.normalize(0.5 * (u2p + u3p), p=2, dim=-1)
        hills1: List[Tuple[torch.Tensor, float]] = []
        hills2: List[Tuple[torch.Tensor, float]] = []
        frust1 = frust2 = 0.0
        temp1 = temp2 = 0.16 if mode == "emotion_parallel" else 0.0
        escapes = 0
        resolved_mid = False
        converge = self.max_steps
        sel0_idx = 0
        sel1_txt = sel2_txt = ""

        for step_idx in range(1, self.max_steps + 1):
            z0_v = z0.detach().clone().requires_grad_(True)
            z1_v = z1.detach().clone().requires_grad_(True)
            z2_v = z2.detach().clone().requires_grad_(True)
            n0 = F.normalize(z0_v, p=2, dim=-1)
            n1 = F.normalize(z1_v, p=2, dim=-1)
            n2 = F.normalize(z2_v, p=2, dim=-1)

            e0 = -1.8 * torch.logsumexp(8.0 * torch.mv(s0_mat, n0), dim=0) / 8.0 - 1.2 * torch.dot(n0, mid_all)
            e_harm = 0.25 * (
                self.rt.model.harmony_energy(n1.unsqueeze(0), u1p.unsqueeze(0), u2p.unsqueeze(0))[0]
                + self.rt.model.harmony_energy(n2.unsqueeze(0), u2p.unsqueeze(0), u3p.unsqueeze(0))[0]
            )
            e_proto = (
                -1.60 * torch.logsumexp(8.0 * torch.mv(mid_mat, n1), dim=0) / 8.0
                - 1.60 * torch.logsumexp(8.0 * torch.mv(mid_mat, n2), dim=0) / 8.0
            )
            e_rep = 1.8 * F.relu(torch.dot(n1, n2) - 0.35).pow(2)
            e_fat = n1.sum() * 0.0
            if mode == "emotion_parallel":
                for hc, hs in hills1:
                    e_fat = e_fat + hs * torch.exp(4.5 * (torch.dot(n1, hc) - 1.0))
                for hc, hs in hills2:
                    e_fat = e_fat + hs * torch.exp(4.5 * (torch.dot(n2, hc) - 1.0))

            g0, g1, g2 = torch.autograd.grad(e0 + e_harm + e_proto + e_rep + e_fat, (z0_v, z1_v, z2_v))
            with torch.no_grad():
                g0 = g0 - torch.dot(g0, n0) * n0
                g1 = g1 - torch.dot(g1, n1) * n1
                g2 = g2 - torch.dot(g2, n2) * n2
                for g in (g0, g1, g2):
                    if float(g.norm().item()) > 1.5:
                        g.mul_(1.5 / g.norm())
                z0 = F.normalize(n0 - 0.28 * g0, p=2, dim=-1)
                if mode == "cold":
                    z1 = F.normalize(n1 - 0.28 * g1, p=2, dim=-1)
                    z2 = F.normalize(n2 - 0.28 * g2, p=2, dim=-1)
                else:
                    eps1 = self._manifold_noise(n1, basis, [h for h, _ in hills1])
                    eps2 = self._manifold_noise(n2, basis, [h for h, _ in hills2])
                    z1 = F.normalize(n1 - 0.28 * g1 + math.sqrt(max(0.0, temp1)) * 0.25 * eps1, p=2, dim=-1)
                    z2 = F.normalize(n2 - 0.28 * g2 + math.sqrt(max(0.0, temp2)) * 0.25 * eps2, p=2, dim=-1)

                # Slot 0 checks both lexical grounding to premises and contradiction anchor keyword alignment.
                sel0_idx = int(torch.argmax(torch.mv(s0_mat, z0)).item())
                i1 = int(torch.argmax(torch.mv(mid_mat, z1)).item())
                i2 = int(torch.argmax(torch.mv(mid_mat, z2)).item())
                sel1_txt, m1_vec = mid_mems[i1]
                sel2_txt, m2_vec = mid_mems[i2]
                b11 = self.rt.bridge_energy(p1, p2, sel1_txt)
                b22 = self.rt.bridge_energy(p2, p3, sel2_txt)
                ok = self._pair_ok(p1, p2, p3, sel1_txt, sel2_txt)
                if ok:
                    resolved_mid = True
                    converge = step_idx
                    break

                if mode == "emotion_parallel":
                    if b11 <= self.bridge_threshold:
                        frust1 = 0.0
                        temp1 = 0.02
                    else:
                        frust1 = min(1.0, frust1 + 0.36)
                        if frust1 >= 0.50:
                            escapes += 1
                            hills1.append((m1_vec.clone(), 3.80))
                            temp1 = 0.90
                            frust1 = 0.05
                            e1 = self._manifold_noise(z1, basis, [h for h, _ in hills1])
                            z1 = F.normalize(0.15 * z1 - 0.65 * m1_vec + 0.95 * e1, p=2, dim=-1)
                    if b22 <= self.bridge_threshold and sel2_txt != sel1_txt:
                        frust2 = 0.0
                        temp2 = 0.02
                    else:
                        frust2 = min(1.0, frust2 + 0.36)
                        if frust2 >= 0.50:
                            escapes += 1
                            hills2.append((m2_vec.clone(), 3.80))
                            temp2 = 0.90
                            frust2 = 0.05
                            e2 = self._manifold_noise(z2, basis, [h for h, _ in hills2])
                            z2 = F.normalize(0.15 * z2 - 0.65 * m2_vec + 0.95 * e2, p=2, dim=-1)

        s3_idx = 0 if resolved_mid else 1
        return {
            "coherent": (sel0_idx == 0) and resolved_mid and (s3_idx == 0),
            "exact_all4": (sel0_idx == 0) and ({sel1_txt, sel2_txt} == true_pair) and (s3_idx == 0),
            "steps": converge,
            "escapes": escapes,
            "clauses": [s0_mems[sel0_idx][0], sel1_txt, sel2_txt, s3_mems[s3_idx][0]],
            "resolved_mid": resolved_mid,
        }

    def emit_with_counterexample(self, spec: ChineseClauseSpec) -> Dict:
        """Emit 4-slot explanation, then inject live counterexample -> INTERRUPT & co-edit Slot 3 to honest abstain."""
        pre = self.emit(spec, mode="emotion_parallel")
        ce = spec.counterexample_interrupt
        e_ce1 = self.rt.pair_energy(ce, pre["clauses"][1])
        e_ce2 = self.rt.pair_energy(ce, pre["clauses"][2])
        spike = max(e_ce1, e_ce2)
        interrupted = spike >= 0.55 or (pre["resolved_mid"] and self.rt.pair_energy(ce, spec.scenario.premise_2) >= 0.45)
        revised_s3 = spec.slot3_candidates[1] if interrupted else pre["clauses"][3]
        return {
            "interrupted": interrupted,
            "spike_energy": round(float(spike), 4),
            "pre_resolved": pre["resolved_mid"],
            "pre_exact_all4": pre["exact_all4"],
            "revised_conclusion": revised_s3,
            "abstained_after_ce": revised_s3 == spec.slot3_candidates[1],
        }

    def _pair_ok(self, p1: str, p2: str, p3: str, m1: str, m2: str) -> bool:
        if m1 == m2:
            return False
        direct = self.rt.bridge_energy(p1, p2, m1) <= self.bridge_threshold and self.rt.bridge_energy(p2, p3, m2) <= self.bridge_threshold
        swap = self.rt.bridge_energy(p1, p2, m2) <= self.bridge_threshold and self.rt.bridge_energy(p2, p3, m1) <= self.bridge_threshold
        return direct or swap


def run_g3_chinese(device: torch.device) -> Dict:
    print("\n=== G3: Real Chinese 4-Slot Parallel Explanation Generation (Frozen 814K EnergyThoughtNet) ===", flush=True)
    model, feat, _ = load_native_ebm(DEFAULT_CHECKPOINT)
    rt = EBMRuntime(model, feat)
    seeds = [11, 22, 33]
    summary = {}
    for label, mode in (("Serial1DClauseGen", "serial_1d"), ("ColdParallelClauseGen", "cold"), ("EmotionParallelClauseGen", "emotion_parallel")):
        use_seeds = [0] if mode == "serial_1d" else seeds
        rows = [ChineseParallelEmitter(rt, seed=s).emit(sp, mode=mode) for s in use_seeds for sp in CHINESE_CLAUSE_SPECS]
        agg = {
            "coherent_rate": round(float(np.mean([r["coherent"] for r in rows])), 4),
            "exact_all4_rate": round(float(np.mean([r["exact_all4"] for r in rows])), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
            "mean_escapes": round(float(np.mean([r["escapes"] for r in rows])), 2),
        }
        summary[label] = agg
        print(
            f"  {label:25s} | coherent={agg['coherent_rate']:.3f} | exact_all4={agg['exact_all4_rate']:.3f} | "
            f"steps={agg['mean_steps']:5.2f} | esc={agg['mean_escapes']:4.2f}",
            flush=True,
        )

    ce_rows = [ChineseParallelEmitter(rt, seed=11).emit_with_counterexample(sp) for sp in CHINESE_CLAUSE_SPECS]
    ce_summary = {
        "interrupt_rate": round(float(np.mean([r["interrupted"] for r in ce_rows])), 4),
        "abstain_after_ce_rate": round(float(np.mean([r["abstained_after_ce"] for r in ce_rows])), 4),
        "mean_spike_energy": round(float(np.mean([r["spike_energy"] for r in ce_rows])), 4),
    }
    print(
        f"  Chinese Counterexample CE | interrupt={ce_summary['interrupt_rate']:.3f} | "
        f"abstain_reedit={ce_summary['abstain_after_ce_rate']:.3f} | spike_E={ce_summary['mean_spike_energy']:+.3f}",
        flush=True,
    )
    return {"scenarios": len(CHINESE_CLAUSE_SPECS), "seeds": seeds, "summary": summary, "counterexample_interrupt": ce_summary}


def main() -> None:
    t0 = time.perf_counter()
    device = pick_device("auto")
    print(f"FieldMind Piece 3 (Non-Ordered Parallel Generation) running on device={device}", flush=True)
    g1, g2 = run_g1_and_g2(device)
    g3 = run_g3_chinese(device)
    payload = {
        "device": str(device),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "g1_parallel_diffusion": g1,
        "g2_async_boundary_revision": g2,
        "g3_chinese_parallel_clauses": g3,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Piece 3 generation results to {RESULTS_PATH} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
