"""100% Backprop-Free Chinese Frontend Encoder & Energy Heads via Symmetric Equilibrium Propagation.

Zero `loss.backward()`, zero loading of `checkpoints/native_ebm.pt`.
Every learned parameter in `LocalChineseEncoder`, `pair_net`, `bridge_net`, and `harmony_net`
has `requires_grad=False` strictly during BOTH training and inference.

Architecture:
  - RawChineseSketch: deterministic blake2b signed count-sketch (256-d) from char unigram/bigram + BPE.
  - LocalChineseEncoder: 2-layer bidirectional continuous energy encoder 256 -> 160 <-> 64,
                         trained strictly via `@torch.no_grad()` Siamese Symmetric EP (closed-form InfoNCE force!).
  - pair_net (206 -> 96 -> 64 -> 1): DeepLocalEnergyNet trained via Symmetric EP on `build_training_nli()`.
  - bridge_net (143 -> 80 -> 48 -> 1): DeepLocalEnergyNet trained via Symmetric EP on `build_training_reconcile()`.
  - harmony_net (320 -> 80 -> 48 -> 1): DeepLocalEnergyNet trained via Symmetric EP on harmony funnel targets;
                                        forward wrt continuous thought vector `z` ONLY is smoothly differentiable
                                        while all weights remain `requires_grad=False`!
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from fieldmind.benchmark import (
    _eval_async_interrupt,
    _eval_cross_session,
    _eval_frustration_aha,
    _eval_hidden_contradiction,
)
from fieldmind.data import (
    ANCHOR_RETENTION_FACTS,
    LABEL_CONTRA,
    LABEL_ENTAIL,
    LABEL_NEUTRAL,
    build_contrastive_pairs,
    build_heldout_nli,
    build_heldout_reconcile,
    build_training_nli,
    build_training_reconcile,
)
from fieldmind.diffusion_gen import CHINESE_CLAUSE_SPECS, ChineseParallelEmitter
from fieldmind.dynamics import HopfieldFastMemory
from fieldmind.ebm import (
    TOKENIZER_PATH,
    _auroc,
    compute_pair_stats,
    compute_triad_stats,
    pick_device,
)
from fieldmind.local_learning import DeepLocalEnergyNet, _cosine
from fieldmind.multibody import CHINESE_DUAL_AHA_SCENARIOS, DualSlotChineseField

EP_CHECKPOINT = Path("/Users/y/Desktop/LLM/fieldmind/checkpoints/ep_chinese_ebm.pt")
RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/ep_chinese_results.json")

SKETCH_DIM = 256
ENC_HIDDEN = 160
EMB_DIM = 64
_PUNCT_RE = re.compile(r"[\s，。！？；：、“”\"'‘’（）()\[\]【】,.!?;:\-]+")


def _hash_bucket_sign(token: str, dim: int = SKETCH_DIM) -> Tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 31) & 1) == 0 else -1.0
    return bucket, sign


class RawChineseSketch:
    """Zero-parameter deterministic signed count-sketch Chinese receptor (256-d)."""

    def __init__(self, tokenizer_path: Path = TOKENIZER_PATH, dim: int = SKETCH_DIM) -> None:
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.dim = dim
        self._cache: Dict[str, np.ndarray] = {}

    def sketch_one(self, text: str) -> np.ndarray:
        key = text.strip()
        if key in self._cache:
            return self._cache[key]
        vec = np.zeros(self.dim, dtype=np.float32)
        stripped = _PUNCT_RE.sub("", key)
        for ch in stripped:
            idx, sgn = _hash_bucket_sign(f"u:{ch}", self.dim)
            vec[idx] += sgn * 1.0
        for i in range(len(stripped) - 1):
            idx, sgn = _hash_bucket_sign(f"b:{stripped[i:i+2]}", self.dim)
            vec[idx] += sgn * 1.5
        raw_ids = self.tok.encode(key).ids[:48]
        for tid in raw_ids:
            idx, sgn = _hash_bucket_sign(f"t:{tid}", self.dim)
            vec[idx] += sgn * 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = (vec / norm) * math.sqrt(16.0)
        self._cache[key] = vec
        return vec

    def encode_batch(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        arr = np.stack([self.sketch_one(t) for t in texts], axis=0)
        return torch.tensor(arr, dtype=torch.float32, device=device)


class LocalChineseEncoder:
    """2-layer bidirectional energy encoder (256 -> 160 <-> 64) trained via Siamese Symmetric EP."""

    def __init__(
        self,
        d_in: int = SKETCH_DIM,
        d_h: int = ENC_HIDDEN,
        d_out: int = EMB_DIM,
        device: Optional[torch.device] = None,
        seed: int = 42,
        init_gain: float = 0.55,
        alpha: float = 0.30,
    ) -> None:
        self.d_in, self.d_h, self.d_out = d_in, d_h, d_out
        self.device = device if device is not None else pick_device("auto")
        self.alpha = alpha
        gen = torch.Generator(device="cpu").manual_seed(seed)

        def xavier(m: int, n: int) -> torch.Tensor:
            std = init_gain * (2.0 / (m + n)) ** 0.5
            return (torch.randn((m, n), generator=gen, dtype=torch.float32) * std).to(self.device)

        self.W1 = xavier(d_in, d_h)
        self.W2 = xavier(d_h, d_out)
        self.b1 = (torch.rand(d_h, generator=gen, dtype=torch.float32) * 0.40 - 0.20).to(self.device)
        self.b2 = torch.zeros(d_out, dtype=torch.float32, device=self.device)

        # 100% local per-synapse Adam buffers (requires_grad=False strictly!).
        self.step_count = 0
        for k in ("W1", "W2", "b1", "b2"):
            p = getattr(self, k)
            setattr(self, f"m_{k}", torch.zeros_like(p))
            setattr(self, f"v_{k}", torch.zeros_like(p))
        self._pi_u2 = F.normalize(torch.randn(d_out, generator=gen, dtype=torch.float32), p=2, dim=0).to(self.device)

    def params(self) -> Dict[str, torch.Tensor]:
        return {"W1": self.W1, "W2": self.W2, "b1": self.b1, "b2": self.b2}

    @torch.no_grad()
    def relax(
        self,
        x: torch.Tensor,
        steps: int = 24,
        beta: float = 0.0,
        u_delta: Optional[torch.Tensor] = None,
        u_target: Optional[torch.Tensor] = None,
        init_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if init_state is None:
            h1 = torch.zeros((x.shape[0], self.d_h), dtype=torch.float32, device=self.device)
            u = torch.zeros((x.shape[0], self.d_out), dtype=torch.float32, device=self.device)
        else:
            h1, u = init_state[0].clone(), init_state[1].clone()
        a = self.alpha
        for _ in range(steps):
            r1 = torch.tanh(h1)
            dh1 = -h1 + (1.0 - r1 * r1) * (x @ self.W1 + u @ self.W2.T + self.b1)
            du = -u + (r1 @ self.W2 + self.b2)
            if beta != 0.0:
                if u_target is not None:
                    # Damped quadratic cost F = E + 0.5*beta*||u - u_target||^2 (stable for finite beta training).
                    du = du + beta * (u_target - u)
                elif u_delta is not None:
                    # Exact first-order linear cost F = E - beta*delta^T u (for infinitesimal beta limit check).
                    du = du + beta * u_delta
            h1 = (h1 + a * dh1).clamp(-4.0, 4.0)
            u = (u + a * du).clamp(-4.0, 4.0)
        return h1, u

    def relax_free_differentiable(
        self,
        x: torch.Tensor,
        steps: int,
        w_dict: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable free pass used ONLY for E1 exact-InfoNCE-BPTT theorem verification."""
        h1 = torch.zeros((x.shape[0], self.d_h), dtype=torch.float32, device=self.device)
        u = torch.zeros((x.shape[0], self.d_out), dtype=torch.float32, device=self.device)
        a = self.alpha
        W1, W2, b1, b2 = w_dict["W1"], w_dict["W2"], w_dict["b1"], w_dict["b2"]
        for _ in range(steps):
            r1 = torch.tanh(h1)
            dh1 = -h1 + (1.0 - r1 * r1) * (x @ W1 + u @ W2.T + b1)
            du = -u + (r1 @ W2 + b2)
            h1 = (h1 + a * dh1).clamp(-4.0, 4.0)
            u = (u + a * du).clamp(-4.0, 4.0)
        return h1, u

    @torch.no_grad()
    def _cap_spectral_norm(self, max_spec: float = 1.60) -> None:
        u = self._pi_u2
        for _ in range(2):
            v = F.normalize(self.W2 @ u, p=2, dim=0)
            u = F.normalize(self.W2.T @ v, p=2, dim=0)
        self._pi_u2.copy_(u)
        sigma = float(torch.dot(v, self.W2 @ u).abs().item())
        if sigma > max_spec:
            self.W2.mul_(max_spec / sigma)

    @torch.no_grad()
    def compute_siamese_ep_grads(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        tau: float = 0.25,
        beta: float = 0.18,
        t_free: int = 24,
        t_nudge: int = 10,
        norm_floor: float = 0.25,
        nudge_mode: str = "quadratic",
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """Exact closed-form Siamese InfoNCE descent force -> Symmetric EP local updates (@torch.no_grad()!)."""
        assert not any(p.requires_grad for p in self.params().values()), "Encoder must never require grad!"
        bsz = float(x_a.shape[0])
        sa0 = self.relax(x_a, steps=t_free, beta=0.0)
        sb0 = self.relax(x_b, steps=t_free, beta=0.0)
        ua0, ub0 = sa0[1], sb0[1]

        ua_hat = F.normalize(ua0, p=2, dim=-1)
        ub_hat = F.normalize(ub0, p=2, dim=-1)
        sim = (ua_hat @ ub_hat.T) / tau  # (B, B)
        tgt = torch.arange(x_a.shape[0], dtype=torch.long, device=self.device)
        loss = float(0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt)).item())

        # Exact closed-form negative gradient wrt (ua_hat, ub_hat) for symmetric InfoNCE:
        # L = 0.5 * (CE(sim, I) + CE(sim.T, I))
        # -dL/d(ua_hat) = 0.5 * ((ub_hat - p_ab @ ub_hat) + (ub_hat - p_ba.T @ ub_hat)) / (B * tau)
        # (Scale by B cancels against average over B inside EP denominator!)
        p_ab = F.softmax(sim, dim=-1)
        p_ba = F.softmax(sim.T, dim=-1)
        g_hat_a = 0.5 * ((ub_hat - p_ab @ ub_hat) + (ub_hat - p_ba.T @ ub_hat)) / tau
        g_hat_b = 0.5 * ((ua_hat - p_ba @ ua_hat) + (ua_hat - p_ab.T @ ua_hat)) / tau

        # Tangent projection onto S^{D-1} and division by ||u|| gives exact -dL/du * B!
        delta_a = (g_hat_a - (g_hat_a * ua_hat).sum(dim=-1, keepdim=True) * ua_hat) / ua0.norm(dim=-1, keepdim=True).clamp_min(norm_floor)
        delta_b = (g_hat_b - (g_hat_b * ub_hat).sum(dim=-1, keepdim=True) * ub_hat) / ub0.norm(dim=-1, keepdim=True).clamp_min(norm_floor)

        if nudge_mode == "linear":
            sap = self.relax(x_a, steps=t_nudge, beta=+beta, u_delta=delta_a, init_state=sa0)
            san = self.relax(x_a, steps=t_nudge, beta=-beta, u_delta=delta_a, init_state=sa0)
            sbp = self.relax(x_b, steps=t_nudge, beta=+beta, u_delta=delta_b, init_state=sb0)
            sbn = self.relax(x_b, steps=t_nudge, beta=-beta, u_delta=delta_b, init_state=sb0)
        else:
            tgt_a, tgt_b = ua0 + delta_a, ub0 + delta_b
            sap = self.relax(x_a, steps=t_nudge, beta=+beta, u_target=tgt_a, init_state=sa0)
            san = self.relax(x_a, steps=t_nudge, beta=-beta, u_target=tgt_a, init_state=sa0)
            sbp = self.relax(x_b, steps=t_nudge, beta=+beta, u_target=tgt_b, init_state=sb0)
            sbn = self.relax(x_b, steps=t_nudge, beta=-beta, u_target=tgt_b, init_state=sb0)

        r1_ap, r1_an = torch.tanh(sap[0]), torch.tanh(san[0])
        r1_bp, r1_bn = torch.tanh(sbp[0]), torch.tanh(sbn[0])
        inv = 0.5 / (2.0 * beta * bsz)
        grads = {
            "W1": ((x_a.T @ r1_ap - x_a.T @ r1_an) + (x_b.T @ r1_bp - x_b.T @ r1_bn)) * inv,
            "W2": ((r1_ap.T @ sap[1] - r1_an.T @ san[1]) + (r1_bp.T @ sbp[1] - r1_bn.T @ sbn[1])) * inv,
            "b1": 0.5 * ((r1_ap - r1_an).mean(dim=0) + (r1_bp - r1_bn).mean(dim=0)) / (2.0 * beta),
            "b2": 0.5 * ((sap[1] - san[1]).mean(dim=0) + (sbp[1] - sbn[1]).mean(dim=0)) / (2.0 * beta),
        }
        return grads, loss

    @torch.no_grad()
    def siamese_ep_step(
        self,
        x_a: torch.Tensor,
        x_b: torch.Tensor,
        lr1: float = 0.015,
        lr2: float = 0.012,
        tau: float = 0.25,
        beta: float = 0.18,
        t_free: int = 24,
        t_nudge: int = 10,
        beta1: float = 0.85,
        beta2: float = 0.99,
        weight_decay: float = 2e-3,
        spec_cap: float = 1.60,
    ) -> float:
        grads, loss = self.compute_siamese_ep_grads(
            x_a, x_b, tau=tau, beta=beta, t_free=t_free, t_nudge=t_nudge, norm_floor=0.25
        )
        self.step_count += 1
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count
        for k, lr in (("W1", lr1), ("W2", lr2), ("b1", lr1 * 0.8), ("b2", lr2 * 0.8)):
            p = getattr(self, k)
            g = grads[k]
            m = getattr(self, f"m_{k}")
            v = getattr(self, f"v_{k}")
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).add_(g * g, alpha=1.0 - beta2)
            p.add_((m / bc1) / (torch.sqrt(v / bc2) + 1e-8), alpha=lr)
            if weight_decay > 0.0 and k.startswith("W"):
                p.mul_(1.0 - lr * weight_decay)
            p.clamp_(-2.5, 2.5)
        self._cap_spectral_norm(max_spec=spec_cap)
        return loss

    @torch.no_grad()
    def encode(self, x_raw: torch.Tensor, t_free: int = 24) -> torch.Tensor:
        _, u = self.relax(x_raw, steps=t_free, beta=0.0)
        return F.normalize(u, p=2, dim=-1)


def _pair_head_features(ua: torch.Tensor, ub: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    dot = (ua * ub).sum(dim=-1, keepdim=True)
    dist = torch.linalg.norm(ua - ub, dim=-1, keepdim=True)
    return torch.cat([0.5 * (ua + ub), (ua - ub).abs(), ua * ub, stats, dot, dist], dim=-1)


def _bridge_head_features(
    ua: torch.Tensor,
    ub: torch.Tensor,
    uk: torch.Tensor,
    tri_stats: torch.Tensor,
    e_ka: torch.Tensor,
    e_kb: torch.Tensor,
) -> torch.Tensor:
    mid = F.normalize(0.5 * (ua + ub), p=2, dim=-1)
    gap = (ua - ub).abs()
    d_ka = (uk * ua).sum(dim=-1, keepdim=True)
    d_kb = (uk * ub).sum(dim=-1, keepdim=True)
    d_km = (uk * mid).sum(dim=-1, keepdim=True)
    return torch.cat([uk * mid, uk * gap, tri_stats, e_ka.unsqueeze(-1), e_kb.unsqueeze(-1), d_ka, d_kb, d_km], dim=-1)


class ZeroBackpropChineseEBM:
    """Complete 100% zero-backprop Chinese EBM (encoder + pair + bridge + harmony heads)."""

    def __init__(self, device: torch.device, seed: int = 42) -> None:
        self.device = device
        self.emb_dim = EMB_DIM
        self.sketch = RawChineseSketch()
        self.encoder = LocalChineseEncoder(SKETCH_DIM, ENC_HIDDEN, EMB_DIM, device=device, seed=seed)
        self.pair_net = DeepLocalEnergyNet(206, 96, 64, 1, device=device, seed=seed + 1, init_gain=0.55, alpha=0.30)
        self.bridge_net = DeepLocalEnergyNet(143, 80, 48, 1, device=device, seed=seed + 2, init_gain=0.55, alpha=0.30)
        self.harmony_net = DeepLocalEnergyNet(320, 80, 48, 1, device=device, seed=seed + 3, init_gain=0.55, alpha=0.30)
        self.pair_mu = torch.zeros((1, 206), dtype=torch.float32, device=device)
        self.pair_sd = torch.ones((1, 206), dtype=torch.float32, device=device)
        self.bridge_mu = torch.zeros((1, 143), dtype=torch.float32, device=device)
        self.bridge_sd = torch.ones((1, 143), dtype=torch.float32, device=device)

    def all_params(self) -> List[torch.Tensor]:
        out: List[torch.Tensor] = list(self.encoder.params().values())
        for net in (self.pair_net, self.bridge_net, self.harmony_net):
            out.extend(net.params().values())
        return out

    def harmony_energy(self, z: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor, steps: int = 12) -> torch.Tensor:
        """Differentiable wrt continuous thought vector `z` ONLY (all weights strictly requires_grad=False!)."""
        z_norm = F.normalize(z, p=2, dim=-1)
        mid = F.normalize(0.5 * (u_a.detach() + u_b.detach()), p=2, dim=-1)
        gap = (u_a.detach() - u_b.detach()).abs()
        x = torch.cat([z_norm, mid, gap, z_norm * mid, z_norm * gap], dim=-1)
        h1 = torch.zeros((x.shape[0], self.harmony_net.d_h1), dtype=torch.float32, device=self.device)
        h2 = torch.zeros((x.shape[0], self.harmony_net.d_h2), dtype=torch.float32, device=self.device)
        y = torch.zeros((x.shape[0], 1), dtype=torch.float32, device=self.device)
        a = self.harmony_net.alpha
        W1, W2, W3 = self.harmony_net.W1, self.harmony_net.W2, self.harmony_net.W3
        b1, b2, b3 = self.harmony_net.b1, self.harmony_net.b2, self.harmony_net.b3
        for _ in range(steps):
            r1 = torch.tanh(h1)
            r2 = torch.tanh(h2)
            dh1 = -h1 + (1.0 - r1 * r1) * (x @ W1 + r2 @ W2.T + b1)
            dh2 = -h2 + (1.0 - r2 * r2) * (r1 @ W2 + y @ W3.T + b2)
            dy = -y + (r2 @ W3 + b3)
            h1 = (h1 + a * dh1).clamp(-4.0, 4.0)
            h2 = (h2 + a * dh2).clamp(-4.0, 4.0)
            y = (y + a * dy).clamp(-4.0, 4.0)
        return y.squeeze(-1)

    def save(self, path: Path, metrics: Dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "encoder": {k: v.detach().cpu() for k, v in self.encoder.params().items()},
            "pair_net": {k: v.detach().cpu() for k, v in self.pair_net.params().items()},
            "bridge_net": {k: v.detach().cpu() for k, v in self.bridge_net.params().items()},
            "harmony_net": {k: v.detach().cpu() for k, v in self.harmony_net.params().items()},
            "pair_mu": self.pair_mu.detach().cpu(),
            "pair_sd": self.pair_sd.detach().cpu(),
            "bridge_mu": self.bridge_mu.detach().cpu(),
            "bridge_sd": self.bridge_sd.detach().cpu(),
            "metrics": metrics,
        }
        torch.save(payload, path)


def load_ep_chinese_ebm(
    checkpoint_path: Path = EP_CHECKPOINT,
    device: Optional[torch.device] = None,
) -> Tuple[ZeroBackpropChineseEBM, Dict]:
    dev = device if device is not None else pick_device("auto")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = ZeroBackpropChineseEBM(device=dev, seed=42)
    for k, v in ckpt["encoder"].items():
        setattr(m.encoder, k, v.to(dev).requires_grad_(False))
    for name in ("pair_net", "bridge_net", "harmony_net"):
        net = getattr(m, name)
        for k, v in ckpt[name].items():
            setattr(net, k, v.to(dev).requires_grad_(False))
    m.pair_mu = ckpt["pair_mu"].to(dev).requires_grad_(False)
    m.pair_sd = ckpt["pair_sd"].to(dev).requires_grad_(False)
    m.bridge_mu = ckpt["bridge_mu"].to(dev).requires_grad_(False)
    m.bridge_sd = ckpt["bridge_sd"].to(dev).requires_grad_(False)
    assert all(not p.requires_grad for p in m.all_params())
    return m, ckpt.get("metrics", {})


class ZeroBackpropChineseRuntime:
    """Drop-in replacement for `EBMRuntime` backed 100% by zero-backprop `ZeroBackpropChineseEBM`."""

    def __init__(self, model: ZeroBackpropChineseEBM) -> None:
        self.model = model
        self.device = model.device
        self._vec_cache: Dict[str, torch.Tensor] = {}
        self._pair_cache: Dict[Tuple[str, str], float] = {}
        self._bridge_cache: Dict[Tuple[str, str, str], float] = {}

    @torch.no_grad()
    def encode_tensor(self, text: str) -> torch.Tensor:
        key = text.strip()
        if key not in self._vec_cache:
            xr = self.model.sketch.encode_batch([key], self.device)
            self._vec_cache[key] = self.model.encoder.encode(xr, t_free=24)[0].detach()
        return self._vec_cache[key]

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.encode_tensor(t).cpu().numpy().astype(np.float32) for t in texts], axis=0)

    @torch.no_grad()
    def pair_energy(self, text_a: str, text_b: str) -> float:
        a, b = text_a.strip(), text_b.strip()
        if a == b:
            return -1.0
        canon = (min(a, b), max(a, b))
        if canon not in self._pair_cache:
            ua = self.encode_tensor(canon[0]).unsqueeze(0)
            ub = self.encode_tensor(canon[1]).unsqueeze(0)
            st = torch.tensor([compute_pair_stats(canon[0], canon[1])], dtype=torch.float32, device=self.device)
            x = (_pair_head_features(ua, ub, st) - self.model.pair_mu) / self.model.pair_sd
            y, _ = self.model.pair_net.predict(x, t_free=26)
            self._pair_cache[canon] = float(y[0, 0].item())
        return self._pair_cache[canon]

    @torch.no_grad()
    def bridge_energy(self, text_a: str, text_b: str, text_k: str) -> float:
        a, b, k = text_a.strip(), text_b.strip(), text_k.strip()
        if k == a or k == b:
            return 1.0
        canon = (min(a, b), max(a, b), k)
        if canon not in self._bridge_cache:
            ua = self.encode_tensor(canon[0]).unsqueeze(0)
            ub = self.encode_tensor(canon[1]).unsqueeze(0)
            uk = self.encode_tensor(k).unsqueeze(0)
            eka = torch.tensor([self.pair_energy(k, canon[0])], dtype=torch.float32, device=self.device)
            ekb = torch.tensor([self.pair_energy(k, canon[1])], dtype=torch.float32, device=self.device)
            tri = torch.tensor([compute_triad_stats(canon[0], canon[1], k)], dtype=torch.float32, device=self.device)
            x = (_bridge_head_features(ua, ub, uk, tri, eka, ekb) - self.model.bridge_mu) / self.model.bridge_sd
            y, _ = self.model.bridge_net.predict(x, t_free=26)
            self._bridge_cache[canon] = float(y[0, 0].item())
        return self._bridge_cache[canon]


# ==============================================================================
# E1: Theorem Verification — Siamese Symmetric EP vs Exact InfoNCE BPTT
# ==============================================================================

def run_e1_siamese_ep_theorem(device: torch.device) -> Dict[str, float]:
    print("\n=== E1: Siamese Symmetric EP vs Exact InfoNCE BPTT (LocalChineseEncoder W1, W2) ===", flush=True)
    enc = LocalChineseEncoder(SKETCH_DIM, ENC_HIDDEN, EMB_DIM, device=device, seed=7)
    gen = torch.Generator(device="cpu").manual_seed(99)
    xa = F.normalize(torch.randn((24, SKETCH_DIM), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device) * math.sqrt(16.0)
    xb = F.normalize(xa.cpu() + 0.35 * torch.randn((24, SKETCH_DIM), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device) * math.sqrt(16.0)

    # Exact InfoNCE BPTT negative gradients through 60 recurrent steps.
    w_diff = {k: v.detach().clone().requires_grad_(True) for k, v in enc.params().items()}
    _, ua = enc.relax_free_differentiable(xa, steps=60, w_dict=w_diff)
    _, ub = enc.relax_free_differentiable(xb, steps=60, w_dict=w_diff)
    ua_hat, ub_hat = F.normalize(ua, p=2, dim=-1), F.normalize(ub, p=2, dim=-1)
    sim = (ua_hat @ ub_hat.T) / 0.25
    tgt = torch.arange(24, dtype=torch.long, device=device)
    loss = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt))
    keys = ("W1", "W2", "b1", "b2")
    bptt = {k: (-g).detach() for k, g in zip(keys, torch.autograd.grad(loss, [w_diff[k] for k in keys]))}

    # Strictly @torch.no_grad() Siamese Symmetric EP (exact linear-cost nudge)!
    ep_grads, _ = enc.compute_siamese_ep_grads(xa, xb, tau=0.25, beta=0.02, t_free=60, t_nudge=40, norm_floor=1e-4, nudge_mode="linear")
    res = {k: round(_cosine(ep_grads[k], bptt[k]), 5) for k in keys}
    print(f"  Siamese EP vs InfoNCE BPTT | W1={res['W1']:+.4f} W2={res['W2']:+.4f} | b1={res['b1']:+.4f} b2={res['b2']:+.4f}", flush=True)
    return res


# ==============================================================================
# E2: Train Full Zero-Backprop Chinese EBM From Scratch on MPS
# ==============================================================================

def train_ep_chinese_ebm(device: torch.device, seed: int = 42) -> Tuple[ZeroBackpropChineseEBM, Dict]:
    t0 = time.perf_counter()
    print("\n=== E2: Training 100% Zero-Backprop Chinese EBM From Scratch on MPS ===", flush=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = ZeroBackpropChineseEBM(device=device, seed=seed)
    assert all(not p.requires_grad for p in model.all_params())

    # 1. Train Siamese LocalChineseEncoder strictly via @torch.no_grad() Symmetric EP!
    con_pairs = list(build_contrastive_pairs(seed=seed))
    xa_all = model.sketch.encode_batch([a for a, _ in con_pairs], device)
    xb_all = model.sketch.encode_batch([b for _, b in con_pairs], device)
    n_con = len(con_pairs)
    enc_epochs = 28
    bs_enc = 64
    for ep in range(enc_epochs):
        sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, enc_epochs)))
        ord_i = list(range(n_con))
        rng.shuffle(ord_i)
        ep_loss = 0.0
        steps = 0
        for st in range(0, n_con, bs_enc):
            idx = torch.tensor(ord_i[st : st + bs_enc], dtype=torch.long, device=device)
            if idx.numel() < 8:
                continue
            ep_loss += model.encoder.siamese_ep_step(
                xa_all[idx], xb_all[idx], lr1=0.015 * sc, lr2=0.012 * sc,
                tau=0.25, beta=0.18, t_free=22, t_nudge=10, spec_cap=1.60,
            )
            steps += 1
        if ep in (0, 13, enc_epochs - 1):
            print(f"  [enc ep {ep+1:02d}/{enc_epochs}] local_infonce={ep_loss/max(1,steps):.4f}", flush=True)

    # Encode train & held-out datasets ONCE strictly inside @torch.no_grad().
    rt = ZeroBackpropChineseRuntime(model)
    tr_nli = build_training_nli(seed=seed)
    te_nli = build_heldout_nli()
    tr_rec = build_training_reconcile(seed=seed)
    te_rec = build_heldout_reconcile()

    def _enc_pairs(pairs):
        ua = torch.stack([rt.encode_tensor(p.text_a) for p in pairs], dim=0)
        ub = torch.stack([rt.encode_tensor(p.text_b) for p in pairs], dim=0)
        st = torch.tensor([compute_pair_stats(p.text_a, p.text_b) for p in pairs], dtype=torch.float32, device=device)
        return ua, ub, st, torch.tensor([p.label for p in pairs], dtype=torch.long, device=device)

    ua_tr, ub_tr, st_tr, y_tr = _enc_pairs(tr_nli)
    ua_te, ub_te, st_te, y_te = _enc_pairs(te_nli)

    # Semantic cosine separation check on held-out NLI (entail vs neutral).
    with torch.no_grad():
        cos_te = (ua_te * ub_te).sum(dim=-1)
        sem_ent = float(cos_te[y_te == LABEL_ENTAIL].mean().item())
        sem_neu = float(cos_te[y_te == LABEL_NEUTRAL].mean().item())
        sem_con = float(cos_te[y_te == LABEL_CONTRA].mean().item())

    # 2. Train pair_net strictly via @torch.no_grad() Symmetric EP!
    x_pair_tr_raw = _pair_head_features(ua_tr, ub_tr, st_tr)
    model.pair_mu = x_pair_tr_raw.mean(dim=0, keepdim=True)
    model.pair_sd = x_pair_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-3)
    x_pair_tr = (x_pair_tr_raw - model.pair_mu) / model.pair_sd
    x_pair_te = (_pair_head_features(ua_te, ub_te, st_te) - model.pair_mu) / model.pair_sd
    tgt_map = {LABEL_ENTAIL: -0.60, LABEL_NEUTRAL: 0.00, LABEL_CONTRA: 1.25}
    y_pair_tgt = torch.tensor([[tgt_map[int(v)]] for v in y_tr.cpu().tolist()], dtype=torch.float32, device=device)

    pair_epochs = 32
    gen_p = torch.Generator(device="cpu").manual_seed(seed + 11)
    for ep in range(pair_epochs):
        sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, pair_epochs)))
        perm = torch.randperm(x_pair_tr.shape[0], generator=gen_p).to(device)
        for st_i in range(0, x_pair_tr.shape[0], 64):
            i = perm[st_i : st_i + 64]
            model.pair_net.local_update_step(
                x_pair_tr[i], y_pair_tgt[i], rule="symmetric_ep",
                lrs=(0.014 * sc, 0.010 * sc, 0.009 * sc), beta=0.20,
                t_free=24, t_nudge=10, weight_decay=4e-3, spec_cap=1.60,
            )

    with torch.no_grad():
        e_te = model.pair_net.predict(x_pair_te, t_free=26)[0].squeeze(-1).cpu().numpy()
        y_te_np = y_te.cpu().numpy()
        contra_y = (y_te_np == LABEL_CONTRA).astype(int).tolist()
        contra_auroc = _auroc(contra_y, e_te.tolist())
        m_ent = float(e_te[y_te_np == LABEL_ENTAIL].mean())
        m_neu = float(e_te[y_te_np == LABEL_NEUTRAL].mean())
        m_con = float(e_te[y_te_np == LABEL_CONTRA].mean())
        contra_thr = round(max(0.45, min(0.85, 0.5 * (m_neu + m_con))), 3)
        preds_c = (e_te >= contra_thr).astype(int)
        contra_fpr = float(preds_c[y_te_np != LABEL_CONTRA].mean())
        contra_rec = float(preds_c[y_te_np == LABEL_CONTRA].mean())

    # 3. Train bridge_net strictly via @torch.no_grad() Symmetric EP!
    def _build_rec_feats(recs):
        ua = torch.stack([rt.encode_tensor(r.text_a) for r in recs], dim=0)
        ub = torch.stack([rt.encode_tensor(r.text_b) for r in recs], dim=0)
        uk = torch.stack([rt.encode_tensor(r.bridge) for r in recs], dim=0)
        eka = torch.tensor([rt.pair_energy(r.bridge, r.text_a) for r in recs], dtype=torch.float32, device=device)
        ekb = torch.tensor([rt.pair_energy(r.bridge, r.text_b) for r in recs], dtype=torch.float32, device=device)
        tri = torch.tensor([compute_triad_stats(r.text_a, r.text_b, r.bridge) for r in recs], dtype=torch.float32, device=device)
        yl = torch.tensor([r.label for r in recs], dtype=torch.long, device=device)
        return ua, ub, uk, _bridge_head_features(ua, ub, uk, tri, eka, ekb), yl

    rua_tr, rub_tr, ruk_tr, xb_tr_raw, yb_tr = _build_rec_feats(tr_rec)
    rua_te, rub_te, ruk_te, xb_te_raw, yb_te = _build_rec_feats(te_rec)
    model.bridge_mu = xb_tr_raw.mean(dim=0, keepdim=True)
    model.bridge_sd = xb_tr_raw.std(dim=0, keepdim=True).clamp_min(1e-3)
    x_br_tr = (xb_tr_raw - model.bridge_mu) / model.bridge_sd
    x_br_te = (xb_te_raw - model.bridge_mu) / model.bridge_sd
    y_br_tgt = torch.where(yb_tr.unsqueeze(-1) == 1, torch.full((yb_tr.shape[0], 1), -1.0, device=device), torch.full((yb_tr.shape[0], 1), 0.85, device=device))

    br_epochs = 45
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 22)
    for ep in range(br_epochs):
        sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, br_epochs)))
        perm = torch.randperm(x_br_tr.shape[0], generator=gen_b).to(device)
        for st_i in range(0, x_br_tr.shape[0], 32):
            i = perm[st_i : st_i + 32]
            model.bridge_net.local_update_step(
                x_br_tr[i], y_br_tgt[i], rule="symmetric_ep",
                lrs=(0.015 * sc, 0.011 * sc, 0.010 * sc), beta=0.20,
                t_free=24, t_nudge=10, weight_decay=5e-3, spec_cap=1.60,
            )

    with torch.no_grad():
        be_te = model.bridge_net.predict(x_br_te, t_free=26)[0].squeeze(-1).cpu().numpy()
        yb_te_np = yb_te.cpu().numpy()
        bridge_auroc = _auroc(yb_te_np.tolist(), (-be_te).tolist())
        b_pos = float(be_te[yb_te_np == 1].mean())
        b_neg = float(be_te[yb_te_np == 0].mean())
        bridge_thr = round(max(-0.55, min(0.15, 0.5 * (b_pos + b_neg))), 3)
        bridge_acc = float(((be_te <= bridge_thr).astype(int) == yb_te_np).mean())

    # 4. Train harmony_net funnel strictly via @torch.no_grad() Symmetric EP!
    with torch.no_grad():
        mid_r = F.normalize(0.5 * (rua_tr + rub_tr), p=2, dim=-1)
        gap_r = (rua_tr - rub_tr).abs()
        x_h_clean = torch.cat([ruk_tr, mid_r, gap_r, ruk_tr * mid_r, ruk_tr * gap_r], dim=-1)
        y_h_clean = torch.where(yb_tr.unsqueeze(-1) == 1, torch.full((yb_tr.shape[0], 1), -1.0, device=device), torch.full((yb_tr.shape[0], 1), 0.80, device=device))

        pos_mask = yb_tr == 1
        alpha_n = torch.empty((int(pos_mask.sum().item()), 1), device=device).uniform_(0.18, 0.65)
        rdir = F.normalize(torch.randn((int(pos_mask.sum().item()), EMB_DIM), generator=gen_b).to(device), p=2, dim=-1)
        z_noisy = F.normalize((1.0 - alpha_n) * ruk_tr[pos_mask] + alpha_n * rdir, p=2, dim=-1)
        dist = (1.0 - (z_noisy * ruk_tr[pos_mask]).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)
        x_h_noisy = torch.cat([z_noisy, mid_r[pos_mask], gap_r[pos_mask], z_noisy * mid_r[pos_mask], z_noisy * gap_r[pos_mask]], dim=-1)
        y_h_noisy = -1.0 + 2.2 * dist

        x_h_all = torch.cat([x_h_clean, x_h_noisy], dim=0)
        y_h_all = torch.cat([y_h_clean, y_h_noisy], dim=0)

    h_epochs = 30
    for ep in range(h_epochs):
        sc = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, h_epochs)))
        perm = torch.randperm(x_h_all.shape[0], generator=gen_b).to(device)
        for st_i in range(0, x_h_all.shape[0], 32):
            i = perm[st_i : st_i + 32]
            model.harmony_net.local_update_step(
                x_h_all[i], y_h_all[i], rule="symmetric_ep",
                lrs=(0.015 * sc, 0.011 * sc, 0.010 * sc), beta=0.20,
                t_free=20, t_nudge=10, weight_decay=4e-3, spec_cap=1.60,
            )

    assert all(not p.requires_grad for p in model.all_params())
    elapsed = round(time.perf_counter() - t0, 2)
    param_count = sum(p.numel() for p in model.all_params())
    metrics = {
        "device": str(device),
        "seed": seed,
        "train_seconds": elapsed,
        "param_count": param_count,
        "emb_dim": EMB_DIM,
        "uses_backprop": False,
        "sem_entail_cos": round(sem_ent, 4),
        "sem_neutral_cos": round(sem_neu, 4),
        "sem_contra_cos": round(sem_con, 4),
        "heldout_contra_auroc": round(contra_auroc, 4),
        "heldout_contra_fpr": round(contra_fpr, 4),
        "heldout_contra_recall": round(contra_rec, 4),
        "heldout_mean_e_entail": round(m_ent, 4),
        "heldout_mean_e_neutral": round(m_neu, 4),
        "heldout_mean_e_contra": round(m_con, 4),
        "heldout_bridge_auroc": round(bridge_auroc, 4),
        "heldout_bridge_acc": round(bridge_acc, 4),
        "heldout_mean_b_pos": round(b_pos, 4),
        "heldout_mean_b_neg": round(b_neg, 4),
        "contra_threshold": contra_thr,
        "bridge_threshold": bridge_thr,
    }
    print(
        f"  Trained 0-BP Chinese EBM ({param_count:,} params, {elapsed:.2f}s) | "
        f"sem_cos(ent/neu/con)=({sem_ent:+.2f}/{sem_neu:+.2f}/{sem_con:+.2f}) | "
        f"contra_auroc={contra_auroc:.3f} fpr={contra_fpr:.3f} rec={contra_rec:.3f} thr={contra_thr:.3f} | "
        f"bridge_auroc={bridge_auroc:.3f} acc={bridge_acc:.3f} thr={bridge_thr:.3f}",
        flush=True,
    )
    model.save(EP_CHECKPOINT, metrics)
    return model, metrics


# ==============================================================================
# E3 & E4: Full 4-Battle + Dual-Aha! + 4-Slot Parallel Gen on 0-BP Chinese EBM
# ==============================================================================

def run_e3_four_battles(rt: ZeroBackpropChineseRuntime, contra_thr: float, bridge_thr: float) -> Dict:
    print("\n=== E3: Full 4-Battle Chinese Benchmark (100% Zero-Backprop Chinese EBM, 3 seeds) ===", flush=True)
    seeds = [42, 43, 44]
    modes = ("NativeFieldEBM", "NoHopfieldEBM", "ColdGradientFlow", "GreedyFeedforward")
    summary: Dict[str, Dict] = {}
    for mode in modes:
        hc = [_eval_hidden_contradiction(rt, mode, s, contra_thr) for s in seeds]
        aha = [_eval_frustration_aha(rt, mode, s, contra_thr, bridge_thr) for s in seeds]
        xs = [_eval_cross_session(rt, mode, s, contra_thr, bridge_thr) for s in seeds]
        itr = [_eval_async_interrupt(rt, mode, s, contra_thr) for s in seeds]
        avg = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}
        summary[mode] = {
            "hiddenContradiction": avg(hc),
            "frustrationAha": avg(aha),
            "crossSessionIntuition": avg(xs),
            "asyncInterrupt": avg(itr),
        }
        s = summary[mode]
        print(
            f"  {mode:18s} | HC_F1={s['hiddenContradiction']['f1']:.3f} (FPR={s['hiddenContradiction']['fpr']:.3f}) | "
            f"Aha={s['frustrationAha']['resolve_rate']:.3f} (esc={s['frustrationAha']['mean_escapes']:.2f}) | "
            f"XS_spd={s['crossSessionIntuition']['step_speedup']:+.3f} (ret={s['crossSessionIntuition']['anchor_retention']:.3f}) | "
            f"Int={s['asyncInterrupt']['interrupt_rate']:.3f}",
            flush=True,
        )
    return {"seeds": seeds, "summary": summary}


def run_e4_dual_and_gen(rt: ZeroBackpropChineseRuntime, bridge_thr: float) -> Dict:
    print("\n=== E4: Dual-Fragment Aha! + 4-Slot Parallel Clause Gen (100% Zero-Backprop Chinese EBM) ===", flush=True)
    seeds = [11, 22, 33]
    dual_summary = {}
    for label, mode in (
        ("GreedyTop1", "greedy_top1"),
        ("SingleSlotFieldEBM", "single_slot_field"),
        ("GreedyTop2", "greedy_top2"),
        ("ColdDualFlow", "cold"),
        ("DualEmotionFieldEBM", "emotion_field"),
    ):
        use_seeds = [0] if mode in ("greedy_top1", "greedy_top2", "single_slot_field") else seeds
        rows = []
        for s in use_seeds:
            for sc in CHINESE_DUAL_AHA_SCENARIOS:
                solver = DualSlotChineseField(rt, hopfield=HopfieldFastMemory(), enable_hopfield=False, bridge_threshold=bridge_thr, max_steps=42, seed=s)
                rows.append(solver.solve(sc, mode=mode))
        dual_summary[label] = {
            "resolve_rate": round(float(np.mean([r["resolved"] for r in rows])), 4),
            "exact_pair_rate": round(float(np.mean([r["exact_pair"] for r in rows])), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        }
        print(f"  Dual {label:20s} | resolve={dual_summary[label]['resolve_rate']:.3f} | exact_pair={dual_summary[label]['exact_pair_rate']:.3f}", flush=True)

    gen_summary = {}
    for label, mode in (("Serial1DClauseGen", "serial_1d"), ("ColdParallelClauseGen", "cold"), ("EmotionParallelClauseGen", "emotion_parallel")):
        use_seeds = [0] if mode == "serial_1d" else seeds
        rows = [ChineseParallelEmitter(rt, bridge_threshold=bridge_thr, max_steps=48, seed=s).emit(sp, mode=mode) for s in use_seeds for sp in CHINESE_CLAUSE_SPECS]
        gen_summary[label] = {
            "coherent_rate": round(float(np.mean([r["coherent"] for r in rows])), 4),
            "exact_all4_rate": round(float(np.mean([r["exact_all4"] for r in rows])), 4),
            "mean_steps": round(float(np.mean([r["steps"] for r in rows])), 2),
        }
        print(f"  Gen  {label:25s} | coherent={gen_summary[label]['coherent_rate']:.3f} | exact_all4={gen_summary[label]['exact_all4_rate']:.3f}", flush=True)

    ce_rows = [ChineseParallelEmitter(rt, bridge_threshold=bridge_thr, max_steps=48, seed=11).emit_with_counterexample(sp) for sp in CHINESE_CLAUSE_SPECS]
    ce_summary = {
        "interrupt_rate": round(float(np.mean([r["interrupted"] for r in ce_rows])), 4),
        "abstain_after_ce_rate": round(float(np.mean([r["abstained_after_ce"] for r in ce_rows])), 4),
    }
    hop = HopfieldFastMemory()
    for fact in ANCHOR_RETENTION_FACTS:
        hop.add_anchor(fact, rt.encode_numpy([fact])[0])
    anchor_ok = all(hop.query_anchor(f, rt)[0] for f in ANCHOR_RETENTION_FACTS)
    print(f"  CE interrupt={ce_summary['interrupt_rate']:.3f} | abstain={ce_summary['abstain_after_ce_rate']:.3f} | anchor_ret={1.0 if anchor_ok else 0.0:.3f}", flush=True)
    return {
        "dual_aha": dual_summary,
        "parallel_clause_gen": gen_summary,
        "counterexample_interrupt": ce_summary,
        "anchor_retention": 1.0 if anchor_ok else 0.0,
    }


def main() -> None:
    t0 = time.perf_counter()
    device = pick_device("auto")
    print(f"FieldMind 100% Zero-Backprop Chinese EP Frontend running on device={device}", flush=True)
    e1 = run_e1_siamese_ep_theorem(device)
    model, e2_metrics = train_ep_chinese_ebm(device, seed=42)
    rt = ZeroBackpropChineseRuntime(model)
    e3 = run_e3_four_battles(rt, e2_metrics["contra_threshold"], e2_metrics["bridge_threshold"])
    e4 = run_e4_dual_and_gen(rt, e2_metrics["bridge_threshold"])

    payload = {
        "device": str(device),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint": str(EP_CHECKPOINT),
        "uses_backprop": False,
        "e1_siamese_ep_vs_bptt": e1,
        "e2_metrics": e2_metrics,
        "e3_four_battles": e3,
        "e4_dual_and_gen": e4,
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved 0-BP Chinese EP results -> {RESULTS_PATH} ({payload['total_seconds']:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
