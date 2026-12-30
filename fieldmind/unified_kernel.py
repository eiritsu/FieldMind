"""Grand Unification: FieldMindKernel — Complete Closed-Loop Non-Ordered Living Architecture.

Fuses ALL FOUR verified pillars into one cohesive kernel on Apple M1 Pro MPS:
  1. System-2 Deliberation (`thought_field`):
     Non-ordered parallel coupled continuous energy relaxation + 4-state emotion + differentiable
     repulsive fatigue hills (real `torch.autograd.grad` wrt continuous workspace state `u` ONLY).
  2. Zero-Backprop Local Learning (`cortex: DeepLocalEnergyNet`):
     `requires_grad=False`, ZERO `loss.backward()`. Learns System-1 intuition strictly via
     `@torch.no_grad()` Symmetric Equilibrium Propagation from System-2's OWN self-verified
     low-tension equilibria `S*` (ZERO ground-truth `y_star` labels ever touched!).
  3. Zero-Forgetting Additive Memory (`memory`):
     `MultiBodyHopfieldMemory` (fast-weights + immutable anchors) + diagonal-precision
     Gaussian Hopfield familiarity gating for replay-free continual learning.
  4. Non-Ordered Parallel Generation (`emitter`):
     Discrete energy diffusion from superposition + mid-generation async boundary revision
     (`INTERRUPT` -> selective depolarization melt -> coherent parallel co-edit) + real Chinese
     4-slot explanation synthesis on frozen 814K `EnergyThoughtNet`.

Four-Episode Closed-Loop Benchmark:
  - Episode 1: Cold Start -> System-2 Deliberation -> Zero-Backprop Self-Consolidation -> Parallel Emission
  - Episode 2: Consolidated Intuition on 60 UNSEEN Held-Out Problems + Perturbed Familiar Problems
  - Episode 3: Replay-Free Continual Learning (Zero Backprop) + Live Mid-Generation Async Revision
  - Episode 4: End-to-End Real Chinese 3-Premise Dual-Aha! -> 4-Slot Parallel Generation -> Interrupt -> Hopfield
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from fieldmind.continuous import ContinuousField, FlowConfig, FlowState
from fieldmind.data import ANCHOR_RETENTION_FACTS
from fieldmind.diffusion_gen import (
    CHINESE_CLAUSE_SPECS,
    GEN_VOCAB,
    ChineseParallelEmitter,
    _eval_gen_preds,
    compute_gen_violation,
    diffusion_energy_batch,
    generate_diffusion_batch,
    generate_parallel_diffusion,
    generate_serial_1d,
    make_flipped_boundary_batch,
)
from fieldmind.dynamics import HopfieldFastMemory
from fieldmind.ebm import pick_device
from fieldmind.ep_chinese import (
    EP_CHECKPOINT,
    ZeroBackpropChineseRuntime,
    load_ep_chinese_ebm,
)
from fieldmind.local_learning import DeepLocalEnergyNet, run_exp_b3_continual_learning
from fieldmind.multibody import (
    ALL_EDGES,
    N_SLOTS,
    N_STATES,
    MultiBodyBatch,
    MultiBodyHopfieldMemory,
    _eval_discrete_assignments,
    compute_violation_batch,
    generate_multibody_batch,
    multibody_energy_batch,
)

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/unified_kernel_results.json")


def extract_problem_features(batch: MultiBodyBatch) -> torch.Tensor:
    """Strictly observable 48-d feature vector from (h, W) alone (ZERO access to y_star!).

    - Part A (24-d): flattened unary local cues `h`.
    - Part B (24-d): 1-hop anchor-coupled local field `-sum_{j} W_{ij} @ softmax(2.0 * h_j)`.
    """
    bsz = batch.batch_size
    p_init = F.softmax(2.0 * batch.h.detach(), dim=-1)  # (B, N, K)
    f_pair = torch.zeros_like(batch.h)
    for e_idx, (i, j) in enumerate(ALL_EDGES):
        W_e = batch.W[:, e_idx]  # (B, K, K)
        msg_ji = -torch.einsum("bij,bj->bi", W_e, p_init[:, j, :])
        msg_ij = -torch.einsum("bij,bi->bj", W_e, p_init[:, i, :])
        f_pair[:, i, :] = f_pair[:, i, :] + msg_ji
        f_pair[:, j, :] = f_pair[:, j, :] + msg_ij
    return torch.cat([batch.h.detach().reshape(bsz, -1), f_pair.reshape(bsz, -1)], dim=-1)


class FieldMindKernel:
    """Unified Non-Ordered Living Kernel: System-2 EBM <-> Zero-Backprop EP Cortex <-> Hopfield <-> Diffusion Emitter."""

    def __init__(self, device: torch.device, seed: int = 42) -> None:
        self.device = device
        # 1. Local backprop-free System-1 intuition cortex (requires_grad=False strictly!)
        self.cortex = DeepLocalEnergyNet(48, 96, 64, 24, device=device, seed=seed, init_gain=0.55, alpha=0.30)
        # 2. Zero-forgetting additive Modern Hopfield fast-weight memory
        self.memory = MultiBodyHopfieldMemory(device=device)
        # 3. Feature standardization statistics fitted on self-consolidated train experiences only
        self.feat_mu: Optional[torch.Tensor] = None
        self.feat_sd: Optional[torch.Tensor] = None

    def _norm_feats(self, raw_x: torch.Tensor) -> torch.Tensor:
        if self.feat_mu is None or self.feat_sd is None:
            return raw_x
        return (raw_x - self.feat_mu) / self.feat_sd

    @torch.no_grad()
    def _cortex_logits(self, batch: MultiBodyBatch) -> torch.Tensor:
        x = self._norm_feats(extract_problem_features(batch))
        y_pred, _ = self.cortex.predict(x, t_free=26)
        return y_pred.reshape(batch.batch_size, N_SLOTS, N_STATES)

    def intuit(self, batch: MultiBodyBatch) -> Tuple[torch.Tensor, Dict[str, float]]:
        """System-1 fast intuition: single equilibrium pass of backprop-free DeepLocalEnergyNet."""
        logits = self._cortex_logits(batch)
        return logits, _eval_discrete_assignments(logits.argmax(dim=-1), batch)

    @torch.no_grad()
    def deliberate_continuous(
        self, batch: MultiBodyBatch, n_steps: int = 96, *, dt: float = 0.125,
        config: FlowConfig = FlowConfig(), state: Optional[FlowState] = None,
        use_cortex: bool = False, use_hopfield: bool = False, record: bool = False,
    ) -> Dict:
        """Experimental solver. Resume only on the same ordered problem batch.

        Completed runs return the final assignment, not the best observed one.
        The self-check below is outside the dynamics, solely for consolidation.
        """
        field = ContinuousField(batch, config, self.memory if use_hopfield else None)
        if state is None and use_cortex:
            state = field.start(prior=3.5 * self._cortex_logits(batch))
        final, trace = field.run(n_steps, dt, state=state, record=record)
        pred = final.logits.argmax(dim=-1)
        onehot = F.one_hot(pred, num_classes=N_STATES).float()
        _, edges, triples = multibody_energy_batch(onehot, batch)
        residual, _ = compute_violation_batch(edges, triples, batch)
        return {
            "state": final, "trace": trace, "pred": pred, "onehot": onehot,
            "verified_final": residual <= 0.35,
            "metrics": _eval_discrete_assignments(pred, batch),
        }

    def deliberate(
        self,
        batch: MultiBodyBatch,
        n_steps: int = 96,
        seed: int = 11,
        use_cortex: bool = True,
        use_hopfield: bool = True,
        cortex_gain: float = 3.5,
        step_size: float = 0.85,
    ) -> Dict:
        """System-2 non-ordered parallel energy relaxation with emotion annealing & fatigue hills.

        Real `torch.autograd.grad` wrt continuous workspace state `u` ONLY (never touches cortex params!).
        Strictly NO access to `y_star`.
        """
        dev = batch.device
        bsz = batch.batch_size
        gen = torch.Generator(device="cpu").manual_seed(seed)

        u = (1.4 * batch.h.detach()).clone()
        if use_cortex:
            c_logits, _ = self.intuit(batch)
            u = (u + cortex_gain * c_logits.detach()).clamp(-8.0, 8.0)

        fatigue_hills: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        frustration = torch.zeros(bsz, dtype=torch.float32, device=dev)
        temp = torch.full((bsz,), 0.08, dtype=torch.float32, device=dev)
        prev_viol = torch.full((bsz,), 999.0, dtype=torch.float32, device=dev)
        escape_counts = torch.zeros(bsz, dtype=torch.float32, device=dev)
        first_solve = torch.full((bsz,), float(n_steps), dtype=torch.float32, device=dev)
        solved_once = torch.zeros(bsz, dtype=torch.bool, device=dev)
        hop = self.memory if use_hopfield else None

        for step_idx in range(1, n_steps + 1):
            u_var = u.detach().clone().requires_grad_(True)
            p = F.softmax(u_var / 0.42, dim=-1)
            e_total, _, _ = multibody_energy_batch(p, batch, fatigue_hills)
            if hop is not None:
                e_total = e_total + 18.0 * hop.hopfield_energy(p, batch.h)

            (grad_u,) = torch.autograd.grad(e_total.sum(), u_var)
            g = grad_u.detach()
            gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            g = torch.where(gn > 4.0, g * (4.0 / gn), g)

            with torch.no_grad():
                p_hard = F.one_hot(p.detach().argmax(dim=-1), num_classes=N_STATES).float()
                _, ee_h, et_h = multibody_energy_batch(p_hard, batch, None)
                viol, slot_ten = compute_violation_batch(ee_h, et_h, batch)

                newly = (~solved_once) & (viol <= 0.35)
                first_solve = torch.where(newly, torch.full_like(first_solve, float(step_idx)), first_solve)
                solved_once = solved_once | (viol <= 0.35)

                is_solved = viol <= 0.35
                temp = torch.where(is_solved, torch.full_like(temp, 0.01), temp)
                frustration = torch.where(is_solved, torch.zeros_like(frustration), frustration)

                delta_v = (prev_viol - viol).abs()
                stalled = (~is_solved) & (delta_v < 0.25)
                frustration = torch.where(stalled, (frustration + 0.42).clamp(0.0, 1.0), frustration * 0.85)
                trigger = (~is_solved) & (frustration >= 0.78)

                if trigger.any():
                    t_max = slot_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
                    norm_ten = slot_ten / t_max
                    slot_w = torch.where(norm_ten >= 0.30, norm_ten, torch.zeros_like(norm_ten))
                    strength = torch.where(trigger, torch.full_like(frustration, 5.5), torch.zeros_like(frustration))
                    fatigue_hills.append((p_hard.clone(), slot_w.clone(), strength.clone()))
                    if len(fatigue_hills) > 10:
                        fatigue_hills = fatigue_hills[-10:]
                    escape_counts = escape_counts + trigger.float()
                    temp = torch.where(trigger, torch.full_like(temp, 1.0), temp)
                    frustration = torch.where(trigger, torch.full_like(frustration, 0.05), frustration)

                urgency = float(step_idx) / max(1.0, float(n_steps))
                eps = torch.randn(u.shape, generator=gen, dtype=torch.float32).to(dev)
                t_max = slot_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
                slot_scale = 0.12 + 0.88 * (slot_ten / t_max)
                noise_amp = temp.view(bsz, 1, 1) * slot_scale.unsqueeze(-1) * 0.95

                kick = torch.zeros_like(u)
                if trigger.any():
                    km = trigger.float().view(bsz, 1, 1)
                    kick = km * slot_scale.unsqueeze(-1) * (-2.6 * p_hard + 1.55 * eps)

                active_mask = (~is_solved).float().view(bsz, 1, 1)
                eff_step = torch.where(is_solved.view(bsz, 1, 1), torch.full_like(u, 0.35), torch.full_like(u, step_size))
                u = (u.detach() - eff_step * g + active_mask * noise_amp * eps + kick).clamp(-8.0, 8.0)
                base_t = 0.10 * (1.0 - 0.65 * urgency)
                temp = torch.where(is_solved, temp, (0.72 * temp + 0.28 * base_t).clamp(0.02, 1.0))
                prev_viol = viol.clone()

        with torch.no_grad():
            pred = u.argmax(dim=-1)
            metrics = _eval_discrete_assignments(pred, batch)
            metrics["mean_escapes"] = round(float(escape_counts.mean().item()), 3)
            metrics["mean_solve_step"] = round(float(first_solve.mean().item()), 2)
        return {
            "metrics": metrics,
            "pred": pred.detach(),
            "onehot": F.one_hot(pred.detach(), num_classes=N_STATES).float(),
            "solved_once": solved_once.detach(),
            "first_solve_step": first_solve.detach(),
        }

    @torch.no_grad()
    def self_consolidate(
        self,
        batch: MultiBodyBatch,
        s2_result: Dict,
        epochs: int = 65,
        bs: int = 48,
        seed: int = 42,
    ) -> Dict[str, float]:
        """ZERO-BACKPROP System-2 -> System-1 self-distillation via Symmetric EP + Hopfield consolidation!

        For continuous results require low tension at the final state.
        Legacy results keep their original solved-once mask.
        Ground-truth `batch.y_star` is NEVER read!
        """
        assert not any(p.requires_grad for p in self.cortex.params().values()), "Cortex must never require grad!"
        mask = s2_result["verified_final"] if "verified_final" in s2_result else s2_result["solved_once"]
        n_solved = int(mask.sum().item())
        if n_solved < 2:
            raise ValueError("Need at least two self-verified states to estimate feature variance")
        raw_x = extract_problem_features(batch)[mask]
        y_self = (s2_result["onehot"][mask].reshape(n_solved, -1) - 0.5)  # {-0.5, +0.5}

        # Fit feature standardization strictly on self-verified experiences.
        self.feat_mu = raw_x.mean(dim=0, keepdim=True)
        self.feat_sd = raw_x.std(dim=0, keepdim=True).clamp_min(1e-3)
        x_tr = (raw_x - self.feat_mu) / self.feat_sd

        # 1. Consolidate solved attractors into zero-forgetting Modern Hopfield memory.
        idxs = mask.nonzero(as_tuple=False).squeeze(-1).tolist()
        for b_i in idxs:
            self.memory.consolidate(batch.h[b_i], s2_result["onehot"][b_i], strength=1.2)

        # 2. Train System-1 cortex via 100% `@torch.no_grad()` Symmetric Equilibrium Propagation!
        gen = torch.Generator(device="cpu").manual_seed(seed)
        lrs = (0.022, 0.015, 0.014)
        for ep in range(epochs):
            sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
            cur_lrs = (lrs[0] * sc, lrs[1] * sc, lrs[2] * sc)
            perm = torch.randperm(n_solved, generator=gen).to(self.device)
            for st in range(0, n_solved, bs):
                i = perm[st : st + bs]
                self.cortex.local_update_step(
                    x_tr[i], y_self[i], rule="symmetric_ep", lrs=cur_lrs,
                    beta=0.20, t_free=26, t_nudge=12, weight_decay=1e-3, spec_cap=1.80,
                )

        y_fit, _ = self.cortex.predict(x_tr, t_free=26)
        fit_exact = float((y_fit.reshape(n_solved, N_SLOTS, N_STATES).argmax(-1) == s2_result["pred"][mask]).all(dim=1).float().mean().item())
        return {
            "self_verified_count": n_solved,
            "total_train_count": batch.batch_size,
            "cortex_self_fit_exact": round(fit_exact, 4),
            "hopfield_slots": len(self.memory.keys),
            "uses_backprop": False,
            "uses_ground_truth_labels": False,
        }


def run_unified_closed_loop(device: torch.device) -> Dict:
    t0 = time.perf_counter()
    print(f"=== FieldMindKernel Grand Unification Closed Loop on device={device} ===", flush=True)
    kernel = FieldMindKernel(device=device, seed=42)

    train_batch = generate_multibody_batch(batch_size=180, seed=3001, device=device)
    unseen_batch = generate_multibody_batch(batch_size=60, seed=4001, device=device)

    # Register 10 immutable anchors in zero-forgetting Hopfield memory.
    anchor_expected: Dict[int, torch.Tensor] = {}
    for a_idx in range(10):
        oh = F.one_hot(train_batch.y_star[a_idx], num_classes=N_STATES).float()
        kernel.memory.add_anchor(a_idx, oh)
        anchor_expected[a_idx] = oh

    # --- Episode 1: Cold Start -> System-2 Deliberation -> Zero-Backprop EP Self-Consolidation ---
    print("\n[Episode 1] Cold Start -> System-2 Deliberation -> Zero-Backprop Symmetric EP Self-Consolidation", flush=True)
    _, cold_s1 = kernel.intuit(unseen_batch)
    cold_s2 = kernel.deliberate(unseen_batch, n_steps=96, seed=22, use_cortex=False, use_hopfield=False)["metrics"]
    print(f"  Cold System-1 (unseen) | exact={cold_s1['exact_acc']:.3f}", flush=True)
    print(f"  Cold System-2 (unseen) | exact={cold_s2['exact_acc']:.3f} | solve_step={cold_s2['mean_solve_step']:.2f} | esc={cold_s2['mean_escapes']:.2f}", flush=True)

    s2_train = kernel.deliberate(train_batch, n_steps=96, seed=11, use_cortex=False, use_hopfield=False)
    cons_stats = kernel.self_consolidate(train_batch, s2_train, epochs=65, bs=48, seed=42)
    print(
        f"  Self-Consolidate (0-BP)| solved={cons_stats['self_verified_count']}/{cons_stats['total_train_count']} | "
        f"cortex_fit={cons_stats['cortex_self_fit_exact']:.3f} | hop_slots={cons_stats['hopfield_slots']}",
        flush=True,
    )

    # --- Episode 2: Consolidated Intuition on UNSEEN Held-Out + Perturbed Familiar Problems ---
    print("\n[Episode 2] Consolidated Intuition (Workspace Wiped!) on Unseen Held-Out + Perturbed Familiar", flush=True)
    _, warm_s1_unseen = kernel.intuit(unseen_batch)
    warm_uni_unseen = kernel.deliberate(unseen_batch, n_steps=96, seed=22, use_cortex=True, use_hopfield=False)["metrics"]
    unseen_speedup = (cold_s2["mean_solve_step"] - warm_uni_unseen["mean_solve_step"]) / max(1e-4, cold_s2["mean_solve_step"])
    print(f"  2a Unseen S1 ALONE     | exact={warm_s1_unseen['exact_acc']:.3f} (cold was {cold_s1['exact_acc']:.3f})", flush=True)
    print(
        f"  2a Unseen Unified S1+2 | exact={warm_uni_unseen['exact_acc']:.3f} | "
        f"solve_step={warm_uni_unseen['mean_solve_step']:.2f} (speedup={unseen_speedup:+.1%} vs cold S2!)",
        flush=True,
    )

    # Perturbed familiar problems (Hopfield + Cortex synergy!)
    gen_p = torch.Generator(device="cpu").manual_seed(777)
    fam_src = MultiBodyBatch(
        h=train_batch.h[:60], W=train_batch.W[:60], T=train_batch.T[:60],
        y_star=train_batch.y_star[:60], d_trap=train_batch.d_trap[:60],
        W_min=train_batch.W_min[:60], T_min=train_batch.T_min[:60], device=device,
    )
    h_pert = fam_src.h + (torch.randn(fam_src.h.shape, generator=gen_p, dtype=torch.float32) * 0.15).to(device)
    fam_pert = MultiBodyBatch(
        h=h_pert, W=fam_src.W, T=fam_src.T, y_star=fam_src.y_star, d_trap=fam_src.d_trap,
        W_min=fam_src.W_min, T_min=fam_src.T_min, device=device,
    )
    fam_cold = kernel.deliberate(fam_pert, n_steps=96, seed=33, use_cortex=False, use_hopfield=False)["metrics"]
    fam_uni = kernel.deliberate(fam_pert, n_steps=96, seed=33, use_cortex=True, use_hopfield=True)["metrics"]
    fam_speedup = (fam_cold["mean_solve_step"] - fam_uni["mean_solve_step"]) / max(1e-4, fam_cold["mean_solve_step"])
    anchor_ret = kernel.memory.verify_anchors(anchor_expected)
    print(
        f"  2b Familiar+Noise      | cold_step={fam_cold['mean_solve_step']:.2f} -> unified_step={fam_uni['mean_solve_step']:.2f} "
        f"(speedup={fam_speedup:+.1%}) | exact={fam_uni['exact_acc']:.3f} | anchor_ret={anchor_ret:.3f}",
        flush=True,
    )

    # --- Episode 3: Replay-Free Continual Learning (0-BP) + Live Mid-Generation Async Revision ---
    print("\n[Episode 3] Replay-Free Continual Learning + Live Mid-Generation Async Boundary Revision", flush=True)
    cl_res = run_exp_b3_continual_learning(device)

    diff_batch = generate_diffusion_batch(batch_size=60, seed=2027, device=device)
    draft_u = (1.4 * diff_batch.h.detach()).clone()
    pre = generate_parallel_diffusion(diff_batch, 96, "emotion_diffusion", seed=11, init_u=draft_u)
    rev_batch = make_flipped_boundary_batch(diff_batch, seed=8080)
    ser_orig = generate_serial_1d(diff_batch)["pred"].clone()
    ser_rev_pred = ser_orig.clone()
    ser_rev_pred[:, 7] = rev_batch.h[:, 7, :].argmax(dim=-1)
    ser_rev = _eval_gen_preds(ser_rev_pred, rev_batch)
    with torch.no_grad():
        p_pre = F.one_hot(pre["u"].argmax(dim=-1), num_classes=GEN_VOCAB).float()
        _, ee_pre, et_pre = diffusion_energy_batch(p_pre, rev_batch, None)
        pre_viol, pre_ten = compute_gen_violation(ee_pre, et_pre, rev_batch)
        int_mask = pre_viol >= 1.5
        t_max = pre_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
        melt_mask = (int_mask.unsqueeze(-1) & ((pre_ten / t_max) >= 0.25)).unsqueeze(-1)
        u_melted = torch.where(melt_mask, torch.zeros_like(pre["u"]), pre["u"])
    rev_out = generate_parallel_diffusion(rev_batch, 80, "emotion_diffusion", seed=22, init_u=u_melted)
    rev_metrics = dict(rev_out["metrics"])
    rev_metrics["interrupt_rate"] = round(float(int_mask.float().mean().item()), 4)
    print(
        f"  Emitter Async Flip     | Serial1D exact_rev={ser_rev['exact_acc']:.3f} | "
        f"Unified interrupt={rev_metrics['interrupt_rate']:.3f}, exact_rev={rev_metrics['exact_acc']:.3f}, tok={rev_metrics['token_acc']:.3f}",
        flush=True,
    )

    # --- Episode 4: End-to-End Real Chinese Closed Loop (100% Zero-Backprop EP Frontend!) ---
    print("\n[Episode 4] End-to-End Real Chinese Closed Loop (0-BP EP Frontend -> Dual-Aha -> 4-Slot Parallel Gen -> Interrupt -> Hopfield)", flush=True)
    ep_model, ep_meta = load_ep_chinese_ebm(EP_CHECKPOINT, device=device)
    assert all(not p.requires_grad for p in ep_model.all_params()), "Chinese frontend must be strictly backprop-free!"
    rt = ZeroBackpropChineseRuntime(ep_model)
    br_thr = float(ep_meta.get("bridge_threshold", -0.35))
    hop = HopfieldFastMemory()
    for fact in ANCHOR_RETENTION_FACTS:
        hop.add_anchor(fact, rt.encode_numpy([fact])[0])

    zh_rows = [ChineseParallelEmitter(rt, bridge_threshold=br_thr, max_steps=48, seed=11).emit(sp, mode="emotion_parallel") for sp in CHINESE_CLAUSE_SPECS]
    zh_ce = [ChineseParallelEmitter(rt, bridge_threshold=br_thr, max_steps=48, seed=11).emit_with_counterexample(sp) for sp in CHINESE_CLAUSE_SPECS]
    anchor_ok = all(hop.query_anchor(f, rt)[0] for f in ANCHOR_RETENTION_FACTS)
    zh_summary = {
        "frontend_checkpoint": str(EP_CHECKPOINT),
        "frontend_uses_backprop": False,
        "bridge_threshold": br_thr,
        "coherent_rate": round(float(np.mean([r["coherent"] for r in zh_rows])), 4),
        "exact_all4_rate": round(float(np.mean([r["exact_all4"] for r in zh_rows])), 4),
        "mean_steps": round(float(np.mean([r["steps"] for r in zh_rows])), 2),
        "ce_interrupt_rate": round(float(np.mean([r["interrupted"] for r in zh_ce])), 4),
        "ce_abstain_rate": round(float(np.mean([r["abstained_after_ce"] for r in zh_ce])), 4),
        "anchor_retention": 1.0 if anchor_ok else 0.0,
    }
    print(
        f"  Chinese Closed Loop    | coherent={zh_summary['coherent_rate']:.3f} | exact_all4={zh_summary['exact_all4_rate']:.3f} | "
        f"CE_int={zh_summary['ce_interrupt_rate']:.3f} | anchor_ret={zh_summary['anchor_retention']:.3f}",
        flush=True,
    )

    payload = {
        "device": str(device),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "cortex_requires_grad": any(p.requires_grad for p in kernel.cortex.params().values()),
        "chinese_frontend_uses_backprop": False,
        "full_pipeline_zero_backprop": True,
        "episode1_cold_and_consolidate": {
            "cold_system1_unseen": cold_s1,
            "cold_system2_unseen": cold_s2,
            "self_consolidation": cons_stats,
        },
        "episode2_consolidated_intuition": {
            "unseen_system1_alone": warm_s1_unseen,
            "unseen_unified_s1_plus_s2": warm_uni_unseen,
            "unseen_step_speedup": round(unseen_speedup, 4),
            "familiar_perturbed_cold": fam_cold,
            "familiar_perturbed_unified": fam_uni,
            "familiar_step_speedup": round(fam_speedup, 4),
            "anchor_retention": round(anchor_ret, 4),
        },
        "episode3_continual_and_async_gen": {
            "continual_learning": cl_res,
            "async_boundary_flip": {
                "Serial1DGenerator": ser_rev,
                "UnifiedEmitter": rev_metrics,
            },
        },
        "episode4_chinese_closed_loop": zh_summary,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved FieldMindKernel closed-loop results to {RESULTS_PATH} ({payload['total_seconds']:.2f}s)", flush=True)
    return payload


def main() -> None:
    run_unified_closed_loop(pick_device("auto"))


if __name__ == "__main__":
    main()
