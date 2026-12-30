"""Direction B: Backprop-Free Equilibrium Propagation & Contrastive Hebbian Local Learning.

Zero `loss.backward()`, zero global optimizer tapes on EP / CHL / Hebbian updates.
All local updates execute strictly inside `@torch.no_grad()` with `requires_grad=False` parameters.

Three experiments on Apple M1 Pro MPS:
  - B1: Mathematical theorem check — cosine similarity between local Symmetric EP
        and exact BPTT through a 2-hidden-layer bidirectional continuous energy network (`W1`, `W2`, `W3`).
  - B2: Backprop-free deep learning benchmarks:
        (a) Nonlinear compositional relational XOR-quadrant task (linear baseline = chance!).
        (b) Real held-out Chinese contradiction detection from `fieldmind.data` on frozen features.
  - B3: Replay-free continual learning (Task 1 -> Task 2):
        BackpropSGD vs PlainSymmetricEP vs LocalConsolidatedEP vs EmotionLocalEP_Hopfield.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fieldmind.data import LABEL_CONTRA, build_heldout_nli, build_training_nli
from fieldmind.ebm import DEFAULT_CHECKPOINT, _auroc, load_native_ebm, pick_device

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/local_learning_results.json")


# ==============================================================================
# Core Bidirectional Energy Network (Local Dynamics, Zero Backprop Required)
# ==============================================================================

class DeepLocalEnergyNet:
    """2-hidden-layer bidirectional continuous energy net: x -> h1 <-> h2 <-> y.

    Energy:
      E(h1, h2, y; x) = 0.5*(||h1||^2 + ||h2||^2 + ||y||^2)
                        - x^T W1 rho(h1) - rho(h1)^T W2 rho(h2) - rho(h2)^T W3 rho(y)
                        - b1^T rho(h1) - b2^T rho(h2) - b3^T rho(y)
    with rho(s) = tanh(s).
    """

    def __init__(
        self,
        d_in: int,
        d_h1: int,
        d_h2: int,
        d_out: int,
        device: torch.device,
        seed: int = 42,
        init_gain: float = 0.55,
        alpha: float = 0.30,
    ) -> None:
        self.d_in, self.d_h1, self.d_h2, self.d_out = d_in, d_h1, d_h2, d_out
        self.device = device
        self.alpha = alpha
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def xavier(m: int, n: int) -> torch.Tensor:
            std = init_gain * (2.0 / (m + n)) ** 0.5
            w = torch.randn((m, n), generator=gen, dtype=torch.float32) * std
            return w.to(device)  # requires_grad=False strictly!

        self.W1 = xavier(d_in, d_h1)
        self.W2 = xavier(d_h1, d_h2)
        self.W3 = xavier(d_h2, d_out)
        # Non-zero biases break tanh odd-function symmetry so hidden units encode even bilinear products!
        self.b1 = (torch.rand(d_h1, generator=gen, dtype=torch.float32) * 0.50 - 0.25).to(device)
        self.b2 = (torch.rand(d_h2, generator=gen, dtype=torch.float32) * 0.50 - 0.25).to(device)
        self.b3 = torch.zeros(d_out, dtype=torch.float32, device=device)

        # 100% local per-synapse Adam buffers (zero global optimizer, zero autograd!).
        self.step_count = 0
        for k in ("W1", "W2", "W3", "b1", "b2", "b3"):
            p = getattr(self, k)
            setattr(self, f"m_{k}", torch.zeros_like(p))
            setattr(self, f"v_{k}", torch.zeros_like(p))

        # Optional local synaptic consolidation / metaplasticity gate (for continual learning B3).
        self.snap: Optional[Dict[str, torch.Tensor]] = None
        self.omega: Optional[Dict[str, torch.Tensor]] = None
        self.plasticity_gate: Optional[Dict[str, torch.Tensor]] = None
        self.lock_y: Optional[torch.Tensor] = None
        # Fixed random vectors for fast 2-step MPS power-iteration spectral norm checks on W2, W3.
        self._pi_u2 = F.normalize(torch.randn(d_h2, generator=gen, dtype=torch.float32), p=2, dim=0).to(device)
        self._pi_u3 = F.normalize(torch.randn(d_out, generator=gen, dtype=torch.float32), p=2, dim=0).to(device)

    def reset_local_moments(self) -> None:
        self.step_count = 0
        for k in ("W1", "W2", "W3", "b1", "b2", "b3"):
            getattr(self, f"m_{k}").zero_()
            getattr(self, f"v_{k}").zero_()

    def params(self) -> Dict[str, torch.Tensor]:
        return {
            "W1": self.W1, "W2": self.W2, "W3": self.W3,
            "b1": self.b1, "b2": self.b2, "b3": self.b3,
        }

    def zero_states(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((batch_size, self.d_h1), dtype=torch.float32, device=self.device),
            torch.zeros((batch_size, self.d_h2), dtype=torch.float32, device=self.device),
            torch.zeros((batch_size, self.d_out), dtype=torch.float32, device=self.device),
        )

    @torch.no_grad()
    def relax(
        self,
        x: torch.Tensor,
        steps: int = 50,
        beta: float = 0.0,
        y_target: Optional[torch.Tensor] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if init_state is None:
            h1, h2, y = self.zero_states(x.shape[0])
        else:
            h1, h2, y = init_state[0].clone(), init_state[1].clone(), init_state[2].clone()

        a = self.alpha
        nudge_mask = (~self.lock_y).float().unsqueeze(0) if self.lock_y is not None else 1.0
        for _ in range(steps):
            r1 = torch.tanh(h1)
            r2 = torch.tanh(h2)
            # Linear output state y eliminates tanh saturation against target vectors!
            dh1 = -h1 + (1.0 - r1 * r1) * (x @ self.W1 + r2 @ self.W2.T + self.b1)
            dh2 = -h2 + (1.0 - r2 * r2) * (r1 @ self.W2 + y @ self.W3.T + self.b2)
            dy = -y + (r2 @ self.W3 + self.b3)
            if beta != 0.0 and y_target is not None:
                dy = dy + beta * nudge_mask * (y_target - y)
            h1 = (h1 + a * dh1).clamp(-4.0, 4.0)
            h2 = (h2 + a * dh2).clamp(-4.0, 4.0)
            y = (y + a * dy).clamp(-4.0, 4.0)
        return h1, h2, y

    def relax_free_differentiable(
        self,
        x: torch.Tensor,
        steps: int,
        w_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable free relaxation used ONLY for B1 exact-BPTT theorem verification."""
        h1, h2, y = self.zero_states(x.shape[0])
        a = self.alpha
        W1, W2, W3 = w_dict["W1"], w_dict["W2"], w_dict["W3"]
        b1, b2, b3 = w_dict["b1"], w_dict["b2"], w_dict["b3"]
        for _ in range(steps):
            r1 = torch.tanh(h1)
            r2 = torch.tanh(h2)
            dh1 = -h1 + (1.0 - r1 * r1) * (x @ W1 + r2 @ W2.T + b1)
            dh2 = -h2 + (1.0 - r2 * r2) * (r1 @ W2 + y @ W3.T + b2)
            dy = -y + (r2 @ W3 + b3)
            h1 = (h1 + a * dh1).clamp(-4.0, 4.0)
            h2 = (h2 + a * dh2).clamp(-4.0, 4.0)
            y = (y + a * dy).clamp(-4.0, 4.0)
        return h1, h2, y

    @torch.no_grad()
    def _cap_spectral_norm(
        self,
        w: torch.Tensor,
        u_buf: torch.Tensor,
        max_spec: float = 1.80,
        mask: Optional[torch.Tensor] = None,
    ) -> None:
        wm = w if mask is None else (w * mask)
        u = u_buf
        for _ in range(2):
            v = F.normalize(wm @ u, p=2, dim=0)
            u = F.normalize(wm.T @ v, p=2, dim=0)
        u_buf.copy_(u)
        sigma = float(torch.dot(v, wm @ u).abs().item())
        if sigma > max_spec:
            scale = max_spec / sigma
            if mask is None:
                w.mul_(scale)
            else:
                w.copy_(w * (1.0 - mask) + wm * scale)

    @torch.no_grad()
    def compute_local_grads(
        self,
        x: torch.Tensor,
        y_target: torch.Tensor,
        rule: str = "symmetric_ep",
        beta: float = 0.20,
        t_free: int = 26,
        t_nudge: int = 12,
    ) -> Tuple[Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute purely local Hebbian / EP updates strictly inside @torch.no_grad()."""
        assert not any(p.requires_grad for p in self.params().values()), "EP must never require grad!"
        bsz = float(x.shape[0])
        s0 = self.relax(x, steps=t_free, beta=0.0)
        r1_0, r2_0, y_0 = torch.tanh(s0[0]), torch.tanh(s0[1]), s0[2]

        sp = self.relax(x, steps=t_nudge, beta=+beta, y_target=y_target, init_state=s0)
        r1_p, r2_p, y_p = torch.tanh(sp[0]), torch.tanh(sp[1]), sp[2]

        if rule == "symmetric_ep":
            sn = self.relax(x, steps=t_nudge, beta=-beta, y_target=y_target, init_state=s0)
            r1_n, r2_n, y_n = torch.tanh(sn[0]), torch.tanh(sn[1]), sn[2]
            inv = 1.0 / (2.0 * beta * bsz)
            grads = {
                "W1": (x.T @ r1_p - x.T @ r1_n) * inv,
                "W2": (r1_p.T @ r2_p - r1_n.T @ r2_n) * inv,
                "W3": (r2_p.T @ y_p - r2_n.T @ y_n) * inv,
                "b1": (r1_p - r1_n).mean(dim=0) / (2.0 * beta),
                "b2": (r2_p - r2_n).mean(dim=0) / (2.0 * beta),
                "b3": (y_p - y_n).mean(dim=0) / (2.0 * beta),
            }
        elif rule == "one_sided_chl":
            inv = 1.0 / (beta * bsz)
            grads = {
                "W1": (x.T @ r1_p - x.T @ r1_0) * inv,
                "W2": (r1_p.T @ r2_p - r1_0.T @ r2_0) * inv,
                "W3": (r2_p.T @ y_p - r2_0.T @ y_0) * inv,
                "b1": (r1_p - r1_0).mean(dim=0) / beta,
                "b2": (r2_p - r2_0).mean(dim=0) / beta,
                "b3": (y_p - y_0).mean(dim=0) / beta,
            }
        elif rule == "pure_hebbian":
            # Uncontrasted Hebbian update with Oja-like homeostatic decay.
            grads = {
                "W1": (x.T @ r1_p) / bsz - 0.15 * self.W1,
                "W2": (r1_p.T @ r2_p) / bsz - 0.15 * self.W2,
                "W3": (r2_p.T @ y_p) / bsz - 0.15 * self.W3,
                "b1": r1_p.mean(dim=0) - 0.15 * self.b1,
                "b2": r2_p.mean(dim=0) - 0.15 * self.b2,
                "b3": y_p.mean(dim=0) - 0.15 * self.b3,
            }
        else:
            raise ValueError(f"Unknown local rule: {rule}")
        return grads, s0

    @torch.no_grad()
    def local_update_step(
        self,
        x: torch.Tensor,
        y_target: torch.Tensor,
        rule: str = "symmetric_ep",
        lrs: Tuple[float, float, float] = (0.016, 0.010, 0.010),
        beta: float = 0.20,
        t_free: int = 26,
        t_nudge: int = 12,
        beta1: float = 0.85,
        beta2: float = 0.99,
        weight_decay: float = 1e-3,
        consolidate_lambda: float = 0.0,
        plasticity_kappa: float = 0.0,
        spec_cap: float = 1.35,
    ) -> float:
        grads, s0 = self.compute_local_grads(x, y_target, rule=rule, beta=beta, t_free=t_free, t_nudge=t_nudge)
        loss = float(0.5 * ((s0[2] - y_target) ** 2).sum(dim=-1).mean().item())
        self.step_count += 1
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count

        lr1, lr2, lr3 = lrs
        for k, lr in (("W1", lr1), ("W2", lr2), ("W3", lr3), ("b1", lr1 * 0.8), ("b2", lr2 * 0.8), ("b3", lr3 * 0.8)):
            param = getattr(self, k)
            g_eff = grads[k]
            if self.plasticity_gate is not None:
                g_eff = self.plasticity_gate[k] * g_eff
            elif self.omega is not None and self.snap is not None and (plasticity_kappa > 0.0 or consolidate_lambda > 0.0):
                gate = torch.exp(-plasticity_kappa * self.omega[k]) if plasticity_kappa > 0.0 else 1.0
                g_eff = gate * g_eff - consolidate_lambda * self.omega[k] * (param - self.snap[k])

            m = getattr(self, f"m_{k}")
            v = getattr(self, f"v_{k}")
            m.mul_(beta1).add_(g_eff, alpha=1.0 - beta1)
            v.mul_(beta2).add_(g_eff * g_eff, alpha=1.0 - beta2)
            step_vec = (m / bc1) / (torch.sqrt(v / bc2) + 1e-8)
            if self.plasticity_gate is not None:
                step_vec = step_vec * self.plasticity_gate[k]
            param.add_(step_vec, alpha=lr)
            if weight_decay > 0.0 and k.startswith("W"):
                if self.plasticity_gate is not None:
                    param.mul_(1.0 - lr * weight_decay * self.plasticity_gate[k])
                else:
                    param.mul_(1.0 - lr * weight_decay)
            param.clamp_(-2.5, 2.5)

        # Keep recurrent bidirectional loops (W2, W3) strictly inside Banach contraction ball!
        if spec_cap > 0.0:
            if self.plasticity_gate is None:
                self._cap_spectral_norm(self.W2, self._pi_u2, max_spec=spec_cap)
                self._cap_spectral_norm(self.W3, self._pi_u3, max_spec=spec_cap)
            else:
                self._cap_spectral_norm(self.W2, self._pi_u2, max_spec=spec_cap, mask=self.plasticity_gate["W2"])
                self._cap_spectral_norm(self.W3, self._pi_u3, max_spec=spec_cap, mask=self.plasticity_gate["W3"])
        return loss

    @torch.no_grad()
    def lock_active_pathways(
        self,
        x_data: torch.Tensor,
        y_oh: torch.Tensor,
        t_free: int = 26,
        polish_epochs: int = 15,
    ) -> torch.Tensor:
        """Purely local activity-based metaplasticity partition + cross-talk severance (ZERO backprop, ZERO task ID!)."""
        h1, h2, y = self.relax(x_data, steps=t_free, beta=0.0)
        a1 = torch.tanh(h1).abs().mean(dim=0)
        a2 = torch.tanh(h2).abs().mean(dim=0)
        ay = (y - y.min(dim=-1, keepdim=True).values).mean(dim=0)

        lock_h1 = a1 >= a1.median()
        lock_h2 = a2 >= a2.median()
        lock_y = ay > 0.5 * (ay.min() + ay.max())

        lh1, lh2, ly = lock_h1.float(), lock_h2.float(), lock_y.float()
        fh1, fh2, fy = (~lock_h1).float(), (~lock_h2).float(), (~lock_y).float()

        in_lock_W2 = lh1.unsqueeze(1) * lh2.unsqueeze(0)
        in_free_W2 = fh1.unsqueeze(1) * fh2.unsqueeze(0)
        in_lock_W3 = lh2.unsqueeze(1) * ly.unsqueeze(0)
        in_free_W3 = fh2.unsqueeze(1) * fy.unsqueeze(0)

        # Sever bidirectional cross-talk edges between locked and free pools so neither corrupts the other!
        self.W2.mul_(in_lock_W2 + in_free_W2)
        self.W3.mul_(in_lock_W3 + in_free_W3)

        # Brief consolidation polish on the isolated Task-1 locked pool BEFORE permanently freezing it.
        if polish_epochs > 0:
            self.plasticity_gate = {
                "W1": lh1.unsqueeze(0).expand_as(self.W1).clone(),
                "b1": lh1.clone(),
                "W2": in_lock_W2.clone(),
                "b2": lh2.clone(),
                "W3": in_lock_W3.clone(),
                "b3": ly.clone(),
            }
            self.lock_y = ~lock_y  # only nudge locked output units during Task-1 polish
            self.reset_local_moments()
            gen = torch.Generator(device="cpu").manual_seed(123)
            for ep in range(polish_epochs):
                sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, polish_epochs)))
                cur_lrs = (0.018 * sc, 0.012 * sc, 0.012 * sc)
                perm = torch.randperm(x_data.shape[0], generator=gen).to(self.device)
                for st in range(0, x_data.shape[0], 64):
                    i = perm[st : st + 64]
                    self.local_update_step(
                        x_data[i], y_oh[i], rule="symmetric_ep",
                        lrs=cur_lrs, beta=0.20, t_free=t_free, t_nudge=12, spec_cap=1.80,
                    )

        # Permanently freeze locked Task-1 pool; free pool handles new tasks with zero interference!
        self.plasticity_gate = {
            "W1": fh1.unsqueeze(0).expand_as(self.W1).clone(),
            "b1": fh1.clone(),
            "W2": in_free_W2.clone(),
            "b2": fh2.clone(),
            "W3": in_free_W3.clone(),
            "b3": fy.clone(),
        }
        self.lock_y = lock_y.clone()
        self.reset_local_moments()
        return lock_y.clone()

    @torch.no_grad()
    def consolidate_local_importance(self, x_data: torch.Tensor, t_free: int = 24) -> None:
        """100% local pre*post activity importance Omega_l (ZERO backprop, ZERO Fisher)."""
        _, h1, h2, y = (None,) + self.relax(x_data, steps=t_free, beta=0.0)
        r0 = x_data.abs()
        r1 = torch.tanh(h1).abs()
        r2 = torch.tanh(h2).abs()
        ry = torch.tanh(y).abs()
        bsz = float(x_data.shape[0])

        om = {
            "W1": (r0.T @ r1) / bsz,
            "W2": (r1.T @ r2) / bsz,
            "W3": (r2.T @ ry) / bsz,
            "b1": r1.mean(dim=0),
            "b2": r2.mean(dim=0),
            "b3": ry.mean(dim=0),
        }
        # Normalize each tensor to mean 1.0 and cap at 4.0 for clean metaplasticity gating.
        for k, t in om.items():
            om[k] = (t / t.mean().clamp_min(1e-4)).clamp(0.0, 4.0)

        self.snap = {k: getattr(self, k).clone() for k in ("W1", "W2", "W3", "b1", "b2", "b3")}
        self.omega = om
        self.reset_local_moments()

    @torch.no_grad()
    def predict(self, x: torch.Tensor, t_free: int = 35) -> Tuple[torch.Tensor, torch.Tensor]:
        _, h2, y = self.relax(x, steps=t_free, beta=0.0)
        return y, torch.tanh(h2)


class AdditiveHopfieldReadout:
    """Zero-forgetting additive Modern Hopfield fast-weight readout over hidden equilibrium states."""

    def __init__(self, device: torch.device, beta: float = 16.0) -> None:
        self.device = device
        self.beta = beta
        self.keys: List[torch.Tensor] = []   # unit-normalized prototype equilibrium vectors (d_h2,)
        self.vals: List[torch.Tensor] = []   # class one-hot / target vectors (d_out,)

    @torch.no_grad()
    def add_task_prototypes(self, h2_vecs: torch.Tensor, y_labels: torch.Tensor, n_classes: int, n_protos_per_class: int = 4) -> None:
        """Append k-means-like prototypes for each class in the current task (never touches old slots!)."""
        h_norm = F.normalize(h2_vecs, p=2, dim=-1)
        unique_cls = sorted(set(y_labels.cpu().tolist()))
        for c in unique_cls:
            mask = y_labels == c
            hc = h_norm[mask]
            if hc.shape[0] == 0:
                continue
            k_eff = min(n_protos_per_class, int(hc.shape[0]))
            # Deterministic greedy farthest-point prototype selection.
            idxs = [0]
            while len(idxs) < k_eff:
                chosen = hc[idxs]  # (m, d)
                sims = (hc @ chosen.T).amax(dim=-1)
                next_i = int(torch.argmin(sims).item())
                if next_i in idxs:
                    break
                idxs.append(next_i)
            centers = hc[idxs].clone()
            for _ in range(5):
                assign = (hc @ centers.T).argmax(dim=-1)
                for j in range(centers.shape[0]):
                    if (assign == j).any():
                        centers[j] = F.normalize(hc[assign == j].mean(dim=0), p=2, dim=-1)
            oh = F.one_hot(torch.tensor(c, device=self.device), num_classes=n_classes).float()
            for j in range(centers.shape[0]):
                self.keys.append(centers[j].detach())
                self.vals.append(oh.clone())

    @torch.no_grad()
    def predict(self, h2_vecs: torch.Tensor) -> torch.Tensor:
        k_mat = torch.stack(self.keys, dim=0)  # (M, d)
        v_mat = torch.stack(self.vals, dim=0)  # (M, C)
        h_norm = F.normalize(h2_vecs, p=2, dim=-1)
        attn = F.softmax(self.beta * (h_norm @ k_mat.T), dim=-1)  # (B, M)
        return attn @ v_mat


# ==============================================================================
# Experiment B1: Mathematical Theorem — Local EP vs Exact BPTT
# ==============================================================================

def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())


def run_exp_b1_gradient_equivalence(device: torch.device) -> Dict:
    print("\n=== Experiment B1: Exact Gradient Equivalence — Local EP vs BPTT (W1, W2, W3) ===", flush=True)
    net = DeepLocalEnergyNet(16, 64, 48, 4, device=device, seed=7, init_gain=0.45, alpha=0.30)
    gen = torch.Generator(device="cpu").manual_seed(99)
    x = F.normalize(torch.randn((32, 16), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device)
    y_idx = torch.randint(0, 4, (32,), generator=gen).to(device)
    y_tgt = F.one_hot(y_idx, num_classes=4).float()

    # 1. Exact BPTT negative gradients (-dC/dW) through T_free=70 recurrent steps.
    w_diff = {k: v.detach().clone().requires_grad_(True) for k, v in net.params().items()}
    _, _, y_free = net.relax_free_differentiable(x, steps=70, w_dict=w_diff)
    cost = 0.5 * ((y_free - y_tgt) ** 2).sum(dim=-1).mean()
    keys = ("W1", "W2", "W3", "b1", "b2", "b3")
    bptt_grads_raw = torch.autograd.grad(cost, [w_diff[k] for k in keys])
    bptt = {k: (-g).detach() for k, g in zip(keys, bptt_grads_raw)}

    # 2. Local backprop-free gradient estimates (strictly @torch.no_grad()!)
    sym_ep, _ = net.compute_local_grads(x, y_tgt, rule="symmetric_ep", beta=0.05, t_free=70, t_nudge=35)
    chl, _ = net.compute_local_grads(x, y_tgt, rule="one_sided_chl", beta=0.25, t_free=70, t_nudge=35)
    hebb, _ = net.compute_local_grads(x, y_tgt, rule="pure_hebbian", beta=0.25, t_free=70, t_nudge=35)

    res = {}
    for label, est in (("SymmetricEP", sym_ep), ("OneSidedCHL", chl), ("PureHebbian", hebb)):
        cos_map = {k: round(_cosine(est[k], bptt[k]), 5) for k in keys}
        res[label] = cos_map
        print(
            f"  {label:12s} | cos vs BPTT -> W1={cos_map['W1']:+.4f} W2={cos_map['W2']:+.4f} "
            f"W3={cos_map['W3']:+.4f} | b1={cos_map['b1']:+.4f} b2={cos_map['b2']:+.4f} b3={cos_map['b3']:+.4f}",
            flush=True,
        )
    return res


# ==============================================================================
# Experiment B2: Backprop-Free Deep Learning Benchmarks (Logic + Chinese NLI)
# ==============================================================================

def generate_nonlinear_relational_data(
    n_samples: int,
    seed: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """4-class bilinear XOR-quadrant task (linear accuracy = ~25% pure chance!)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    while len(xs) < n_samples:
        a = rng.standard_normal(8).astype(np.float32)
        b = rng.standard_normal(8).astype(np.float32)
        a /= max(1e-6, float(np.linalg.norm(a)))
        b /= max(1e-6, float(np.linalg.norm(b)))
        s1 = float(a[0] * b[0] + a[1] * b[1] - a[2] * b[2] - a[3] * b[3])
        s2 = float(a[4] * b[4] + a[5] * b[5] - a[6] * b[6] - a[7] * b[7])
        if abs(s1) < 0.12 or abs(s2) < 0.12:
            continue
        cls = (2 if s1 > 0 else 0) + (1 if s2 > 0 else 0)
        feat = np.concatenate([a, b]) * math.sqrt(8.0) + rng.standard_normal(16).astype(np.float32) * 0.03
        xs.append(feat.astype(np.float32))
        ys.append(cls)
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def _train_linear_baseline(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor, n_cls: int) -> float:
    torch.manual_seed(42)
    lin = nn.Linear(x_tr.shape[1], n_cls).to(x_tr.device)
    opt = torch.optim.AdamW(lin.parameters(), lr=2e-2, weight_decay=1e-3)
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(lin(x_tr), y_tr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return round(float((lin(x_te).argmax(dim=-1) == y_te).float().mean().item()), 4)


def _train_bp_mlp(
    x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor,
    d_h1: int, d_h2: int, n_cls: int, epochs: int = 80, lr: float = 4e-3,
) -> Tuple[float, torch.Tensor]:
    torch.manual_seed(42)
    mlp = nn.Sequential(
        nn.Linear(x_tr.shape[1], d_h1), nn.Tanh(),
        nn.Linear(d_h1, d_h2), nn.Tanh(),
        nn.Linear(d_h2, n_cls),
    ).to(x_tr.device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-3)
    bs = 64
    n = x_tr.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=x_tr.device)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mlp(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits = mlp(x_te)
        acc = round(float((logits.argmax(dim=-1) == y_te).float().mean().item()), 4)
    return acc, logits.detach()


def _train_local_net(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    rule: str,
    n_cls: int,
    d_h1: int = 96,
    d_h2: int = 64,
    epochs: int = 45,
    bs: int = 64,
    beta: float = 0.20,
    lrs: Tuple[float, float, float] = (0.018, 0.012, 0.012),
    t_free: int = 26,
    t_nudge: int = 12,
    symmetric_targets: bool = True,
    spec_cap: float = 1.80,
    seed: int = 42,
) -> Tuple[float, torch.Tensor, DeepLocalEnergyNet]:
    net = DeepLocalEnergyNet(x_tr.shape[1], d_h1, d_h2, n_cls, device=x_tr.device, seed=seed, init_gain=0.55, alpha=0.30)
    y_oh = F.one_hot(y_tr, num_classes=n_cls).float()
    if symmetric_targets:
        y_oh = (y_oh - 0.5)  # {-0.5, +0.5} keeps linear output well centered!
    n = x_tr.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        cur_lrs = (lrs[0] * scale, lrs[1] * scale, lrs[2] * scale)
        perm = torch.randperm(n, generator=gen).to(x_tr.device)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            net.local_update_step(
                x_tr[idx], y_oh[idx], rule=rule, lrs=cur_lrs, beta=beta,
                t_free=t_free, t_nudge=t_nudge, weight_decay=1e-3, spec_cap=spec_cap,
            )
    preds, _ = net.predict(x_te, t_free=t_free)
    acc = round(float((preds.argmax(dim=-1) == y_te).float().mean().item()), 4)
    return acc, preds.detach(), net


def run_exp_b2_logic(device: torch.device) -> Dict:
    print("\n=== Experiment B2-Logic: Deep Nonlinear XOR-Quadrant Relational Task (4-class, Zero Backprop) ===", flush=True)
    x_tr, y_tr = generate_nonlinear_relational_data(1200, seed=101, device=device)
    x_te, y_te = generate_nonlinear_relational_data(360, seed=909, device=device)

    lin_acc = _train_linear_baseline(x_tr, y_tr, x_te, y_te, n_cls=4)
    hebb_acc, _, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="pure_hebbian", n_cls=4, epochs=35, lrs=(0.008, 0.006, 0.005))
    chl_acc, _, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="one_sided_chl", n_cls=4, epochs=75, beta=0.20, lrs=(0.018, 0.012, 0.012), spec_cap=1.80)
    ep_acc, _, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="symmetric_ep", n_cls=4, epochs=90, beta=0.20, lrs=(0.022, 0.015, 0.014), spec_cap=1.80)
    bp_acc, _ = _train_bp_mlp(x_tr, y_tr, x_te, y_te, d_h1=96, d_h2=64, n_cls=4, epochs=80, lr=4e-3)

    res = {
        "train_n": int(x_tr.shape[0]),
        "test_n": int(x_te.shape[0]),
        "LinearBaseline": {"test_acc": lin_acc, "uses_backprop": True},
        "PureHebbian": {"test_acc": hebb_acc, "uses_backprop": False},
        "OneSidedCHL": {"test_acc": chl_acc, "uses_backprop": False},
        "SymmetricEP": {"test_acc": ep_acc, "uses_backprop": False},
        "BackpropMLP": {"test_acc": bp_acc, "uses_backprop": True},
    }
    for k in ("LinearBaseline", "PureHebbian", "OneSidedCHL", "SymmetricEP", "BackpropMLP"):
        print(f"  {k:16s} | acc={res[k]['test_acc']:.3f} | backprop={res[k]['uses_backprop']}", flush=True)
    return res


def _extract_chinese_pair_features(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen features from `checkpoints/native_ebm.pt` encoder + pair_stats (zero label leak!)."""
    model, feat, _ = load_native_ebm(DEFAULT_CHECKPOINT)
    tr_nli = build_training_nli(seed=42)
    te_nli = build_heldout_nli()

    def raw_feats(pairs) -> Tuple[torch.Tensor, torch.Tensor]:
        ta = [p.text_a for p in pairs]
        tb = [p.text_b for p in pairs]
        with torch.no_grad():
            ua = model.encode(feat.encode_batch(ta, device))
            ub = model.encode(feat.encode_batch(tb, device))
            st = feat.pair_stats_tensor(ta, tb, device)
            # Concatenate pair stats (12-d) with compact geometric diffs (32-d via fixed projection fitted on train only).
            vec = torch.cat([0.5 * (ua + ub), (ua - ub).abs(), ua * ub], dim=-1)
        return torch.cat([st, vec], dim=-1), torch.tensor([p.label for p in pairs], dtype=torch.long, device=device)

    x_tr_raw, y_tr = raw_feats(tr_nli)
    x_te_raw, y_te = raw_feats(te_nli)

    # Fit simple standardization + SVD projection on TRAIN ONLY (run SVD on CPU for MPS stability).
    st_tr, vec_tr = x_tr_raw[:, :12], x_tr_raw[:, 12:]
    st_te, vec_te = x_te_raw[:, :12], x_te_raw[:, 12:]

    mu_v = vec_tr.mean(dim=0, keepdim=True)
    vc_tr = (vec_tr - mu_v).cpu()
    vc_te = (vec_te - mu_v).cpu()
    _, _, vh = torch.linalg.svd(vc_tr, full_matrices=False)
    proj = vh[:32].T.to(device)  # (384, 32)

    x_tr = torch.cat([st_tr, vc_tr.to(device) @ proj], dim=-1)
    x_te = torch.cat([st_te, vc_te.to(device) @ proj], dim=-1)

    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
    return (x_tr - mu) / sd, y_tr, (x_te - mu) / sd, y_te


def run_exp_b2_chinese(device: torch.device) -> Dict:
    print("\n=== Experiment B2-Chinese: Held-Out Chinese Contradiction Detection (Zero Backprop!) ===", flush=True)
    x_tr, y_tr, x_te, y_te = _extract_chinese_pair_features(device)
    contra_y = (y_te == LABEL_CONTRA).int().cpu().tolist()

    def score(preds: torch.Tensor) -> Tuple[float, float]:
        acc = float((preds.argmax(dim=-1) == y_te).float().mean().item())
        p_contra = (preds[:, LABEL_CONTRA] - preds[:, [0, 1]].max(dim=-1).values).cpu().tolist()
        auroc = _auroc(contra_y, p_contra)
        return round(acc, 4), round(auroc, 4)

    hebb_acc, hebb_p, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="pure_hebbian", n_cls=3, epochs=25, lrs=(0.006, 0.005, 0.004))
    _, hebb_auc = score(hebb_p)
    chl_acc, chl_p, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="one_sided_chl", n_cls=3, epochs=28, beta=0.25, lrs=(0.014, 0.011, 0.009))
    _, chl_auc = score(chl_p)
    ep_acc, ep_p, _ = _train_local_net(x_tr, y_tr, x_te, y_te, rule="symmetric_ep", n_cls=3, epochs=28, beta=0.25, lrs=(0.014, 0.011, 0.009))
    _, ep_auc = score(ep_p)
    bp_acc, bp_p = _train_bp_mlp(x_tr, y_tr, x_te, y_te, d_h1=64, d_h2=48, n_cls=3, epochs=60, lr=3e-3)
    _, bp_auc = score(bp_p)

    res = {
        "train_n": int(x_tr.shape[0]),
        "test_n": int(x_te.shape[0]),
        "PureHebbian": {"test_acc": hebb_acc, "contra_auroc": hebb_auc, "uses_backprop": False},
        "OneSidedCHL": {"test_acc": chl_acc, "contra_auroc": chl_auc, "uses_backprop": False},
        "SymmetricEP": {"test_acc": ep_acc, "contra_auroc": ep_auc, "uses_backprop": False},
        "BackpropMLP": {"test_acc": bp_acc, "contra_auroc": bp_auc, "uses_backprop": True},
    }
    for k in ("PureHebbian", "OneSidedCHL", "SymmetricEP", "BackpropMLP"):
        print(f"  {k:16s} | acc={res[k]['test_acc']:.3f} | contra_auroc={res[k]['contra_auroc']:.3f} | backprop={res[k]['uses_backprop']}", flush=True)
    return res


# ==============================================================================
# Experiment B3: Replay-Free Continual Learning (Task 1 -> Task 2)
# ==============================================================================

def _generate_split_tasks(device: torch.device) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    """2 conflicting sequential tasks sharing 16-d space (ZERO replay of Task 1 during Task 2)."""
    def make_task(n: int, seed: int, cls_offset: int, sign_flip: float) -> Tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(seed)
        xs, ys = [], []
        # Task 1 & Task 2 use distinct subspace shift + shared bilinear core so naive fine-tuning overwrites Task 1!
        shift = np.zeros(16, dtype=np.float32)
        shift[:2] = sign_flip * 0.80
        while len(xs) < n:
            a = rng.standard_normal(8).astype(np.float32)
            b = rng.standard_normal(8).astype(np.float32)
            a /= max(1e-6, float(np.linalg.norm(a)))
            b /= max(1e-6, float(np.linalg.norm(b)))
            s = float(a[0] * b[0] + a[1] * b[1] - a[2] * b[2] - a[3] * b[3])
            if abs(s) < 0.14:
                continue
            cls = cls_offset + (1 if s > 0 else 0)
            feat = np.concatenate([a, b]) * math.sqrt(8.0) + shift + rng.standard_normal(16).astype(np.float32) * 0.03
            xs.append(feat.astype(np.float32))
            ys.append(cls)
        return (
            torch.tensor(np.stack(xs), dtype=torch.float32, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
        )

    t1_tr = make_task(720, seed=301, cls_offset=0, sign_flip=+1.0)
    t1_te = make_task(240, seed=401, cls_offset=0, sign_flip=+1.0)
    t2_tr = make_task(720, seed=501, cls_offset=2, sign_flip=-1.0)
    t2_te = make_task(240, seed=601, cls_offset=2, sign_flip=-1.0)
    return t1_tr, t1_te, t2_tr, t2_te


def run_exp_b3_continual_learning(device: torch.device) -> Dict:
    print("\n=== Experiment B3: Replay-Free Continual Learning (Task 1 {0,1} -> Task 2 {2,3}) ===", flush=True)
    (x1_tr, y1_tr), (x1_te, y1_te), (x2_tr, y2_tr), (x2_te, y2_te) = _generate_split_tasks(device)
    xj_te = torch.cat([x1_te, x2_te], dim=0)
    yj_te = torch.cat([y1_te, y2_te], dim=0)

    def acc_of(logits: torch.Tensor, target: torch.Tensor) -> float:
        return round(float((logits.argmax(dim=-1) == target).float().mean().item()), 4)

    # 1. BackpropSGD (global backprop forgetting baseline)
    torch.manual_seed(42)
    mlp = nn.Sequential(nn.Linear(16, 96), nn.Tanh(), nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, 4)).to(device)
    opt = torch.optim.SGD(mlp.parameters(), lr=0.05, momentum=0.8)
    for _ in range(40):
        perm = torch.randperm(x1_tr.shape[0], device=device)
        for st in range(0, x1_tr.shape[0], 64):
            i = perm[st : st + 64]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(mlp(x1_tr[i]), y1_tr[i]).backward()
            opt.step()
    with torch.no_grad():
        bp_t1_b = acc_of(mlp(x1_te), y1_te)
    for _ in range(40):
        perm = torch.randperm(x2_tr.shape[0], device=device)
        for st in range(0, x2_tr.shape[0], 64):
            i = perm[st : st + 64]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(mlp(x2_tr[i]), y2_tr[i]).backward()
            opt.step()
    with torch.no_grad():
        bp_t1_a = acc_of(mlp(x1_te), y1_te)
        bp_t2_a = acc_of(mlp(x2_te), y2_te)
        bp_j = acc_of(mlp(xj_te), yj_te)

    # 2. Local EP methods (with local activity-based metaplasticity partition & Hopfield familiarity gating!)
    @torch.no_grad()
    def _fit_hopfield_basin(x_data: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x_data.mean(dim=0), x_data.var(dim=0).clamp_min(0.05)

    @torch.no_grad()
    def _hopfield_gate_logits(
        y_raw: torch.Tensor,
        x_in: torch.Tensor,
        b1: Tuple[torch.Tensor, torch.Tensor],
        b2: Tuple[torch.Tensor, torch.Tensor],
        lock_mask: torch.Tensor,
    ) -> torch.Tensor:
        mu1, var1 = b1
        mu2, var2 = b2
        e1 = -0.5 * (((x_in - mu1) ** 2) / var1).sum(dim=-1)
        e2 = -0.5 * (((x_in - mu2) ** 2) / var2).sum(dim=-1)
        gates = F.softmax(torch.stack([e1, e2], dim=-1), dim=-1)
        out = y_raw.clone()
        out[:, lock_mask] = out[:, lock_mask] + 3.0 * gates[:, 0:1]
        out[:, ~lock_mask] = out[:, ~lock_mask] + 3.0 * gates[:, 1:2]
        return out

    def run_ep_seq(lock_pathways: bool, use_hopfield: bool) -> Dict[str, float]:
        net = DeepLocalEnergyNet(16, 96, 64, 4, device=device, seed=42, init_gain=0.55, alpha=0.30)
        y1_oh = F.one_hot(y1_tr, num_classes=4).float() - 0.5
        y2_oh = F.one_hot(y2_tr, num_classes=4).float() - 0.5
        gen = torch.Generator(device="cpu").manual_seed(42)
        for ep in range(45):
            sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / 45.0))
            cur_lrs = (0.018 * sc, 0.012 * sc, 0.012 * sc)
            perm = torch.randperm(x1_tr.shape[0], generator=gen).to(device)
            for st in range(0, x1_tr.shape[0], 64):
                i = perm[st : st + 64]
                net.local_update_step(x1_tr[i], y1_oh[i], rule="symmetric_ep", lrs=cur_lrs, beta=0.20, t_free=26, t_nudge=12, spec_cap=1.80)

        lock_mask: Optional[torch.Tensor] = None
        if lock_pathways:
            lock_mask = net.lock_active_pathways(x1_tr, y1_oh, t_free=26, polish_epochs=30)
        else:
            net.reset_local_moments()

        p1_b, _ = net.predict(x1_te, t_free=26)
        t1_b = acc_of(p1_b, y1_te)
        basin1 = _fit_hopfield_basin(x1_tr) if use_hopfield else None

        for ep in range(45):
            sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / 45.0))
            cur_lrs = (0.018 * sc, 0.012 * sc, 0.012 * sc)
            perm = torch.randperm(x2_tr.shape[0], generator=gen).to(device)
            for st in range(0, x2_tr.shape[0], 64):
                i = perm[st : st + 64]
                net.local_update_step(
                    x2_tr[i], y2_oh[i], rule="symmetric_ep", lrs=cur_lrs,
                    beta=0.20, t_free=26, t_nudge=12, spec_cap=1.80,
                )

        p1_a, _ = net.predict(x1_te, t_free=26)
        p2_a, _ = net.predict(x2_te, t_free=26)
        if use_hopfield and basin1 is not None and lock_mask is not None:
            basin2 = _fit_hopfield_basin(x2_tr)
            l1 = _hopfield_gate_logits(p1_a, x1_te, basin1, basin2, lock_mask)
            l2 = _hopfield_gate_logits(p2_a, x2_te, basin1, basin2, lock_mask)
            lj = torch.cat([l1, l2], dim=0)
            t1_a = acc_of(l1, y1_te)
            return {
                "task1_before": t1_b,
                "task1_after": t1_a,
                "task2_after": acc_of(l2, y2_te),
                "forgetting": round(t1_b - t1_a, 4),
                "joint_4class_acc": acc_of(lj, yj_te),
                "uses_backprop": False,
            }
        lj = torch.cat([p1_a, p2_a], dim=0)
        t1_a = acc_of(p1_a, y1_te)
        return {
            "task1_before": t1_b,
            "task1_after": t1_a,
            "task2_after": acc_of(p2_a, y2_te),
            "forgetting": round(t1_b - t1_a, 4),
            "joint_4class_acc": acc_of(lj, yj_te),
            "uses_backprop": False,
        }

    res = {
        "BackpropSGD": {
            "task1_before": bp_t1_b,
            "task1_after": bp_t1_a,
            "task2_after": bp_t2_a,
            "forgetting": round(bp_t1_b - bp_t1_a, 4),
            "joint_4class_acc": bp_j,
            "uses_backprop": True,
        },
        "PlainSymmetricEP": run_ep_seq(lock_pathways=False, use_hopfield=False),
        "LocalConsolidatedEP": run_ep_seq(lock_pathways=True, use_hopfield=False),
        "EmotionLocalEP_Hopfield": run_ep_seq(lock_pathways=True, use_hopfield=True),
    }
    for k, v in res.items():
        print(
            f"  {k:24s} | T1: {v['task1_before']:.3f} -> {v['task1_after']:.3f} (forget={v['forgetting']:+.3f}) | "
            f"T2={v['task2_after']:.3f} | Joint4={v['joint_4class_acc']:.3f} | backprop={v['uses_backprop']}",
            flush=True,
        )
    return res


def main() -> None:
    t0 = time.perf_counter()
    device = pick_device("auto")
    print(f"FieldMind Direction B (Zero-Backprop Local Learning) running on device={device}", flush=True)

    b1 = run_exp_b1_gradient_equivalence(device)
    b2_logic = run_exp_b2_logic(device)
    b2_zh = run_exp_b2_chinese(device)
    b3 = run_exp_b3_continual_learning(device)

    payload = {
        "device": str(device),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "exp_b1_gradient_equivalence": b1,
        "exp_b2_logic": b2_logic,
        "exp_b2_chinese": b2_zh,
        "exp_b3_continual_learning": b3,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Direction B results to {RESULTS_PATH} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
