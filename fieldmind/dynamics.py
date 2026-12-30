"""Continuous Langevin gradient-flow dynamics + Modern Hopfield fast-weights + 4-state emotion.

Every step executes REAL `torch.autograd.grad` wrt the continuous thought vector `z ∈ S^{127}`.
No LLMs, no causal masks, no token-by-token generation.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from fieldmind.ebm import ChineseFeaturizer, EnergyThoughtNet


def _frag_id(text: str) -> str:
    return "f_" + hashlib.blake2b(text.strip().encode("utf-8"), digest_size=6).hexdigest()


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


@dataclass
class EmotionState:
    curiosity: float = 0.35
    frustration: float = 0.0
    relief: float = 0.0
    urgency: float = 0.0
    temperature: float = 0.18

    def to_dict(self) -> Dict[str, float]:
        return {
            "curiosity": round(self.curiosity, 4),
            "frustration": round(self.frustration, 4),
            "relief": round(self.relief, 4),
            "urgency": round(self.urgency, 4),
            "temperature": round(self.temperature, 4),
        }


@dataclass
class StepRecord:
    step: int
    energy_conflict: float
    energy_total: float
    grad_norm: float
    temperature: float
    nearest_memory: Optional[str]
    nearest_sim: float
    fatigue_hills: int
    emotions: Dict[str, float]
    events: List[str]


@dataclass
class RelaxResult:
    resolved: bool
    abstained: bool
    detected_contradiction: bool
    aha_count: int
    escape_count: int
    converge_step: int
    peak_conflict: float
    final_conflict: float
    selected_memory: Optional[str]
    readout: List[str]
    trace: List[StepRecord]


@dataclass
class InterruptResult:
    interrupted: bool
    interrupt_step: int
    pre_conflict: float
    spike_conflict: float
    final_conflict: float
    initial_readout: List[str]
    reframed_readout: List[str]
    trace: List[StepRecord]


class EBMRuntime:
    """Thin inference cache wrapping trained EnergyThoughtNet on Apple M1 Pro MPS."""

    def __init__(self, model: EnergyThoughtNet, feat: ChineseFeaturizer):
        self.model = model
        self.feat = feat
        self.device = next(model.parameters()).device
        self.model.eval()
        self._feat_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self._vec_cache: Dict[str, torch.Tensor] = {}
        self._pair_cache: Dict[Tuple[str, str], float] = {}
        self._bridge_cache: Dict[Tuple[str, str, str], float] = {}

    def _feat(self, text: str) -> Dict[str, torch.Tensor]:
        key = text.strip()
        if key not in self._feat_cache:
            self._feat_cache[key] = self.feat.encode_batch([key], self.device)
        return self._feat_cache[key]

    def encode_tensor(self, text: str) -> torch.Tensor:
        key = text.strip()
        if key not in self._vec_cache:
            with torch.no_grad():
                self._vec_cache[key] = self.model.encode(self._feat(key))[0].detach()
        return self._vec_cache[key]

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self.encode_tensor(t).cpu().numpy().astype(np.float32) for t in texts], axis=0)

    def pair_energy(self, text_a: str, text_b: str) -> float:
        a, b = text_a.strip(), text_b.strip()
        if a == b:
            return -1.0
        canon = (min(a, b), max(a, b))
        if canon not in self._pair_cache:
            with torch.no_grad():
                ba, bb = self._feat(canon[0]), self._feat(canon[1])
                st = self.feat.pair_stats_tensor([canon[0]], [canon[1]], self.device)
                val = float(self.model.pair_energy(ba, bb, st)[0].detach().cpu())
            self._pair_cache[canon] = val
        return self._pair_cache[canon]

    def bridge_energy(self, text_a: str, text_b: str, text_k: str) -> float:
        a, b, k = text_a.strip(), text_b.strip(), text_k.strip()
        if k == a or k == b:
            return 1.0
        canon = (min(a, b), max(a, b), k)
        if canon not in self._bridge_cache:
            with torch.no_grad():
                ua = self.encode_tensor(canon[0]).unsqueeze(0)
                ub = self.encode_tensor(canon[1]).unsqueeze(0)
                uk = self.encode_tensor(k).unsqueeze(0)
                e_ka = torch.tensor([self.pair_energy(k, canon[0])], dtype=torch.float32, device=self.device)
                e_kb = torch.tensor([self.pair_energy(k, canon[1])], dtype=torch.float32, device=self.device)
                tri = self.feat.triad_stats_tensor([canon[0]], [canon[1]], [k], self.device)
                val = float(self.model.bridge_energy(ua, ub, uk, tri, e_ka, e_kb)[0].detach().cpu())
            self._bridge_cache[canon] = val
        return self._bridge_cache[canon]


class HopfieldFastMemory:
    """Zero-forgetting Modern Hopfield fast-weight memory (additive slots only)."""

    def __init__(self) -> None:
        self.anchors: Dict[str, str] = {}
        self.anchor_vecs: Dict[str, List[float]] = {}
        self.slots: List[Dict] = []  # {pattern_mid, bridge_vec, bridge_text, strength}

    def add_anchor(self, text: str, vec: Sequence[float]) -> str:
        clean = text.strip()
        fid = _frag_id(clean)
        if fid not in self.anchors:
            self.anchors[fid] = clean
            self.anchor_vecs[fid] = [float(x) for x in vec]
        return fid

    def query_anchor(self, text: str, runtime: EBMRuntime, threshold: float = 0.72) -> Tuple[bool, Optional[str], float]:
        fid = _frag_id(text)
        if fid in self.anchors:
            return True, self.anchors[fid], 1.0
        if not self.anchors:
            return False, None, 0.0
        qv = runtime.encode_numpy([text])[0]
        best_sim, best_txt = -1.0, None
        for aid, avec in self.anchor_vecs.items():
            sim = float(np.dot(qv, np.asarray(avec, dtype=np.float32)))
            if sim > best_sim:
                best_sim, best_txt = sim, self.anchors[aid]
        return best_sim >= threshold, best_txt, round(best_sim, 4)

    def consolidate_slot(
        self,
        pattern_mid: Sequence[float],
        bridge_vec: Sequence[float],
        bridge_text: str,
        strength: float = 1.0,
    ) -> None:
        """Append or reinforce a Modern Hopfield fast-weight slot without touching old anchors."""
        clean = bridge_text.strip()
        b_arr = np.asarray(bridge_vec, dtype=np.float32)
        p_arr = np.asarray(pattern_mid, dtype=np.float32)
        for slot in self.slots:
            if slot["bridge_text"] == clean:
                sim = float(np.dot(p_arr, np.asarray(slot["pattern_mid"], dtype=np.float32)))
                if sim >= 0.75:
                    slot["strength"] = min(3.0, slot["strength"] + max(0.3, strength))
                    return
        self.slots.append(
            {
                "pattern_mid": [float(x) for x in p_arr],
                "bridge_vec": [float(x) for x in b_arr],
                "bridge_text": clean,
                "strength": min(3.0, max(0.6, float(strength))),
            }
        )

    def hopfield_energy(
        self,
        z_norm: torch.Tensor,
        premise_mid: torch.Tensor,
        beta: float = 8.0,
        sim_gate: float = 0.30,
    ) -> torch.Tensor:
        """Exact differentiable Modern Hopfield energy E_fast(z | S) wrt continuous z."""
        if not self.slots:
            return z_norm.sum() * 0.0
        terms = []
        p_mid = F.normalize(premise_mid.detach(), p=2, dim=-1)
        for slot in self.slots:
            pat = torch.tensor(slot["pattern_mid"], dtype=torch.float32, device=z_norm.device)
            bvec = torch.tensor(slot["bridge_vec"], dtype=torch.float32, device=z_norm.device)
            gate = F.relu(torch.dot(p_mid, F.normalize(pat, p=2, dim=-1)) - sim_gate)
            if float(gate.item()) <= 1e-4:
                continue
            w = float(slot["strength"])
            # Deeper well when pattern similarity & strength are high.
            terms.append(beta * (gate * w * 2.20) * torch.dot(z_norm, F.normalize(bvec, p=2, dim=-1)))
        if not terms:
            return z_norm.sum() * 0.0
        stacked = torch.stack(terms)
        return -torch.logsumexp(stacked, dim=0) / beta

    def to_dict(self) -> Dict:
        return {
            "anchors": dict(sorted(self.anchors.items())),
            "anchor_vecs": dict(sorted(self.anchor_vecs.items())),
            "slots": list(self.slots),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "HopfieldFastMemory":
        mem = cls()
        mem.anchors = dict(data.get("anchors", {}))
        mem.anchor_vecs = dict(data.get("anchor_vecs", {}))
        mem.slots = list(data.get("slots", []))
        return mem

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "HopfieldFastMemory":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class NativeEnergyField:
    """Continuous non-ordered thought field evolving via real torch.autograd Langevin dynamics."""

    def __init__(
        self,
        runtime: EBMRuntime,
        memory: Optional[HopfieldFastMemory] = None,
        enable_emotion: bool = True,
        enable_hopfield: bool = True,
        seed: int = 42,
        step_size: float = 0.28,
        contra_threshold: float = 0.78,
        bridge_threshold: float = -0.35,
        curiosity_floor: float = -0.25,
        frustration_threshold: float = 0.50,
        honesty_threshold: float = 0.55,
        max_steps: int = 24,
    ) -> None:
        self.runtime = runtime
        self.device = runtime.device
        self.memory = memory if memory is not None else HopfieldFastMemory()
        self.enable_emotion = enable_emotion
        self.enable_hopfield = enable_hopfield
        self.gen = torch.Generator(device="cpu").manual_seed(seed)

        self.step_size = step_size
        self.contra_threshold = contra_threshold
        self.bridge_threshold = bridge_threshold
        self.curiosity_floor = curiosity_floor
        self.frustration_threshold = frustration_threshold
        self.honesty_threshold = honesty_threshold
        self.max_steps = max_steps

        self.premises: List[Tuple[str, torch.Tensor]] = []
        self.memories: List[Tuple[str, torch.Tensor]] = []
        self.z: Optional[torch.Tensor] = None
        self.fatigue_hills: List[Tuple[torch.Tensor, float]] = []
        self.emotion = EmotionState()
        self.step_idx = 0
        self.aha_count = 0
        self.escape_count = 0
        self.peak_conflict = 0.0
        self.prev_conflict = 0.0
        self.detected_contradiction = False
        self.curiosity_active = False
        self.conflict_pair: Optional[Tuple[str, str, float]] = None
        self.best_bridge: Optional[str] = None
        self.trace: List[StepRecord] = []

    def reset_workspace(self) -> None:
        """Clear workspace state z, premises, and fatigue hills while preserving HopfieldFastMemory."""
        self.premises.clear()
        self.memories.clear()
        self.z = None
        self.fatigue_hills.clear()
        self.emotion = EmotionState()
        self.step_idx = 0
        self.aha_count = 0
        self.escape_count = 0
        self.peak_conflict = 0.0
        self.prev_conflict = 0.0
        self.detected_contradiction = False
        self.curiosity_active = False
        self.conflict_pair = None
        self.best_bridge = None
        self.trace.clear()

    def inject_premise(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        vec = self.runtime.encode_tensor(clean)
        self.premises.append((clean, vec))
        self.emotion.curiosity = _clamp(self.emotion.curiosity + 0.10)
        # Re-initialize z near the new premise superposition if starting fresh.
        if self.z is None:
            self.z = vec.clone().detach()
        else:
            all_v = torch.stack([v for _, v in self.premises])
            self.z = F.normalize(0.55 * self.z.detach() + 0.45 * all_v.mean(dim=0), p=2, dim=-1)

    def add_memory(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        self.memories.append((clean, self.runtime.encode_tensor(clean)))

    def _scan_conflict(self) -> Tuple[Optional[Tuple[str, str, float]], float]:
        best_pair: Optional[Tuple[str, str, float]] = None
        best_e = -999.0
        for i in range(len(self.premises)):
            for j in range(i + 1, len(self.premises)):
                e = self.runtime.pair_energy(self.premises[i][0], self.premises[j][0])
                if e > best_e:
                    best_e = e
                    best_pair = (self.premises[i][0], self.premises[j][0], e)
        if best_pair is None:
            return None, 0.0
        return best_pair, max(0.0, best_e)

    def _nearest_memory(self, z_norm: torch.Tensor) -> Tuple[Optional[str], Optional[torch.Tensor], float]:
        if not self.memories:
            return None, None, 0.0
        m_vecs = torch.stack([v for _, v in self.memories])  # (M, D)
        sims = torch.mv(m_vecs, z_norm.detach())
        idx = int(torch.argmax(sims).item())
        return self.memories[idx][0], self.memories[idx][1], float(sims[idx].item())

    def _effective_conflict(self, base_e: float, mem_text: Optional[str], mem_sim: float) -> Tuple[float, float]:
        """Return (effective_conflict_energy, bridge_energy) for the prototype basin z currently occupies."""
        hard_or_curious = base_e >= self.contra_threshold or (
            base_e > self.curiosity_floor and len(self.memories) > 0
        )
        if self.conflict_pair is None or not hard_or_curious:
            return max(0.0, base_e), 1.0
        if mem_text is None or mem_sim < 0.45:
            return max(0.0, base_e), 1.0
        be = self.runtime.bridge_energy(self.conflict_pair[0], self.conflict_pair[1], mem_text)
        # True reconciling bridge (low negative bridge energy) collapses contradiction tension!
        if be <= self.bridge_threshold:
            depth = min(1.0, (self.bridge_threshold - be) / 0.85 + 0.55)
            return max(0.0, base_e * (1.0 - depth)), be
        return max(0.0, base_e), be

    def _manifold_noise(self, z_unit: torch.Tensor, avoid_centers: Sequence[torch.Tensor]) -> torch.Tensor:
        """Project Langevin thermal noise onto the semantic subspace spanned by active premises & memories."""
        eps = torch.randn(z_unit.shape, generator=self.gen, dtype=torch.float32).to(self.device)
        basis_vecs = [v.detach() for _, v in self.premises] + [v.detach() for _, v in self.memories]
        if len(basis_vecs) >= 2:
            mat = torch.stack(basis_vecs, dim=1).detach().cpu()  # (D, K)
            q_cpu, _ = torch.linalg.qr(mat, mode="reduced")
            q = q_cpu.to(self.device)
            proj = torch.mv(q, torch.mv(q.transpose(0, 1), eps))
            eps = 0.85 * F.normalize(proj, p=2, dim=-1) + 0.15 * F.normalize(eps, p=2, dim=-1)
        # Keep kick tangent to sphere and orthogonal to fatigued distractor centers.
        eps = eps - torch.dot(eps, z_unit) * z_unit
        for c in avoid_centers:
            eps = eps - 0.85 * torch.dot(eps, c) * c
        return F.normalize(eps, p=2, dim=-1)

    def _energy_fn(self, z_var: torch.Tensor, premise_mid: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(z_var, p=2, dim=-1)
        # 1. Native learned smooth continuous harmony landscape E_harm(z; u_a, u_b)
        e_harm = self.runtime.model.harmony_energy(z_norm.unsqueeze(0), u_a.unsqueeze(0), u_b.unsqueeze(0))[0]
        # 2. Local prototype basin attraction (pulls continuous z smoothly into nearby memory basins)
        e_proto = z_norm.sum() * 0.0
        if self.memories:
            m_vecs = torch.stack([v for _, v in self.memories])
            dots = torch.mv(m_vecs, z_norm)
            e_proto = -1.60 * torch.logsumexp(8.0 * dots, dim=0) / 8.0
        # 3. Zero-forgetting differentiable Modern Hopfield fast-weight energy
        e_fast = (
            self.memory.hopfield_energy(z_norm, premise_mid, beta=8.0)
            if self.enable_hopfield
            else z_norm.sum() * 0.0
        )
        # 4. Differentiable repulsive fatigue hills planted at stuck distractor points
        e_fat = z_norm.sum() * 0.0
        for h_vec, h_strength in self.fatigue_hills:
            e_fat = e_fat + h_strength * torch.exp(4.5 * (torch.dot(z_norm, h_vec) - 1.0))
        return 0.25 * e_harm + e_proto + 2.80 * e_fast + e_fat

    def step(self) -> StepRecord:
        self.step_idx += 1
        events: List[str] = []
        if self.z is None:
            self.z = F.normalize(torch.randn(self.runtime.model.emb_dim, generator=self.gen).to(self.device), p=2, dim=-1)

        pair, raw_conflict = self._scan_conflict()
        hard_conflict = pair is not None and raw_conflict >= self.contra_threshold
        curiosity_active = (
            pair is not None and raw_conflict > self.curiosity_floor and len(self.memories) > 0
        )
        self.curiosity_active = curiosity_active
        if hard_conflict:
            if not self.detected_contradiction:
                events.append("CONFLICT_SPIKE")
            self.detected_contradiction = True
            self.conflict_pair = pair
            u_a = self.runtime.encode_tensor(pair[0])
            u_b = self.runtime.encode_tensor(pair[1])
        elif curiosity_active:
            if self.step_idx == 1:
                events.append("CURIOSITY_SEARCH")
            self.conflict_pair = pair
            u_a = self.runtime.encode_tensor(pair[0])
            u_b = self.runtime.encode_tensor(pair[1])
        elif self.premises:
            u_a = self.premises[0][1]
            u_b = self.premises[-1][1]
        else:
            u_a = self.z.detach()
            u_b = self.z.detach()
        premise_mid = F.normalize(0.5 * (u_a + u_b), p=2, dim=-1)

        # Urgency scales linearly with elapsed thinking budget.
        self.emotion.urgency = _clamp(self.step_idx / max(1, self.max_steps))

        # REAL torch.autograd gradient wrt continuous latent state z!
        z_var = self.z.detach().clone().requires_grad_(True)
        e_total_t = self._energy_fn(z_var, premise_mid, u_a, u_b)
        (grad_z,) = torch.autograd.grad(e_total_t, z_var)
        grad_norm = float(torch.linalg.norm(grad_z).detach().cpu())
        e_total = float(e_total_t.detach().cpu())

        # Clip tangent gradient on the unit sphere so high curvature never flings z off-manifold.
        g = grad_z.detach()
        g = g - torch.dot(g, z_var.detach()) * z_var.detach()
        g_norm_val = float(torch.linalg.norm(g).cpu())
        if g_norm_val > 1.5:
            g = g * (1.5 / g_norm_val)

        # Manifold-projected tangent Brownian noise on S^{127} (keeps thermal search inside concept space!).
        if self.enable_emotion:
            temp = self.emotion.temperature
            avoid = [h for h, _ in self.fatigue_hills]
            eps = self._manifold_noise(z_var.detach(), avoid)
            noise_scale = math.sqrt(max(0.0, temp)) * 0.26
            z_next = z_var.detach() - self.step_size * g + noise_scale * eps
        else:
            # Cold deterministic gradient flow ablation (T = 0, no fatigue hills).
            self.emotion.temperature = 0.0
            z_next = z_var.detach() - self.step_size * g
        self.z = F.normalize(z_next, p=2, dim=-1)

        # Inspect prototype basin currently occupied by continuous state z.
        mem_txt, mem_vec, mem_sim = self._nearest_memory(self.z)
        e_conflict, bridge_e = self._effective_conflict(raw_conflict, mem_txt, mem_sim)

        if e_conflict > self.peak_conflict:
            self.peak_conflict = e_conflict

        # Check Aha! collapse into a verified reconciling low-energy basin!
        if (self.detected_contradiction or curiosity_active) and bridge_e <= self.bridge_threshold and e_conflict < self.honesty_threshold:
            self.aha_count += 1
            self.best_bridge = mem_txt
            self.emotion.relief = _clamp(0.82 + 0.18 * (1.0 - e_conflict))
            self.emotion.frustration = 0.0
            self.emotion.temperature = 0.04
            events.append("AHA_COLLAPSE")
            if self.enable_hopfield and mem_vec is not None and mem_txt is not None:
                self.memory.consolidate_slot(
                    pattern_mid=premise_mid.detach().cpu().numpy(),
                    bridge_vec=mem_vec.detach().cpu().numpy(),
                    bridge_text=mem_txt,
                    strength=max(0.8, raw_conflict - e_conflict + 0.4),
                )
        else:
            self.emotion.relief = _clamp(self.emotion.relief * 0.6)
            delta_e = abs(self.prev_conflict - e_conflict)
            stalled_tension = e_conflict >= self.contra_threshold or (
                curiosity_active and bridge_e > self.bridge_threshold
            )
            if stalled_tension and delta_e < 0.10:
                self.emotion.frustration = _clamp(self.emotion.frustration + 0.34)
            if (
                self.enable_emotion
                and self.emotion.frustration >= self.frustration_threshold
                and (e_conflict >= self.contra_threshold or curiosity_active)
            ):
                self.escape_count += 1
                events.append("FRUSTRATION_ESCAPE")
                # Plant a REAL differentiable repulsive hill at the stuck distractor basin!
                hill_center = mem_vec.detach().clone() if (mem_vec is not None and mem_sim >= 0.40) else self.z.detach().clone()
                self.fatigue_hills.append((hill_center, 3.60))
                self.emotion.temperature = 0.90
                self.emotion.curiosity = _clamp(self.emotion.curiosity + 0.25)
                self.emotion.frustration = 0.08
                # Manifold-projected escape kick away from ALL fatigued distractors so z reaches unvisited basins!
                avoid = [h for h, _ in self.fatigue_hills]
                perp = self._manifold_noise(self.z.detach(), avoid)
                self.z = F.normalize(0.15 * self.z - 0.65 * hill_center + 0.95 * perp, p=2, dim=-1)
            elif self.enable_emotion:
                base_t = 0.14 + 0.18 * self.emotion.curiosity - 0.14 * self.emotion.urgency
                self.emotion.temperature = _clamp(0.70 * self.emotion.temperature + 0.30 * base_t, 0.03, 0.95)

        self.prev_conflict = e_conflict
        rec = StepRecord(
            step=self.step_idx,
            energy_conflict=round(e_conflict, 4),
            energy_total=round(e_total, 4),
            grad_norm=round(grad_norm, 4),
            temperature=round(self.emotion.temperature, 4),
            nearest_memory=mem_txt,
            nearest_sim=round(mem_sim, 4),
            fatigue_hills=len(self.fatigue_hills),
            emotions=self.emotion.to_dict(),
            events=list(dict.fromkeys(events)),
        )
        self.trace.append(rec)
        return rec

    def relax(self, max_steps: Optional[int] = None) -> RelaxResult:
        limit = self.max_steps if max_steps is None else max_steps
        converge = limit
        for i in range(limit):
            rec = self.step()
            if self.aha_count > 0:
                converge = rec.step
                break
            if i >= 1 and not self.detected_contradiction and not self.curiosity_active and rec.energy_conflict < self.contra_threshold:
                converge = rec.step
                break

        last = self.trace[-1] if self.trace else None
        final_e = last.energy_conflict if last else 0.0
        resolved = self.aha_count > 0 and final_e < self.honesty_threshold
        abstained = self.detected_contradiction and not resolved

        if abstained and self.conflict_pair is not None:
            readout = [
                f"诚实拒答：能量场未能将矛盾势垒压平（剩余 E={final_e:.2f} >= {self.honesty_threshold:.2f}）。",
                f"冲突双方：「{self.conflict_pair[0]}」 ⚔ 「{self.conflict_pair[1]}」（E_pair={self.conflict_pair[2]:.2f}）。",
            ]
        elif resolved and self.best_bridge is not None:
            readout = [
                f"顿悟收敛（第 {converge} 拍，剩余 E={final_e:.2f}）：连续状态 z 已落入低能桥接吸引子。",
                f"胜出桥接记忆：{self.best_bridge}",
            ]
        else:
            lead = self.premises[0][0] if self.premises else "（空）"
            readout = [f"低张力自洽（E={final_e:.2f}）：围绕「{lead}」保持稳定。"]

        return RelaxResult(
            resolved=resolved,
            abstained=abstained,
            detected_contradiction=self.detected_contradiction,
            aha_count=self.aha_count,
            escape_count=self.escape_count,
            converge_step=converge,
            peak_conflict=round(self.peak_conflict, 4),
            final_conflict=round(final_e, 4),
            selected_memory=self.best_bridge if resolved else (last.nearest_memory if last else None),
            readout=readout,
            trace=list(self.trace),
        )

    def relax_with_async_interrupt(self, interrupt_text: str, pre_steps: int = 2) -> InterruptResult:
        """Emit initial readout from relaxed z*, then shift potential with an async counterexample."""
        pre = self.relax(max_steps=pre_steps)
        pre_e = pre.final_conflict
        self.inject_premise(interrupt_text)
        rec = self.step()
        spike_e = rec.energy_conflict
        interrupted = spike_e >= self.contra_threshold or (spike_e - pre_e) >= 0.45

        if interrupted:
            rec.events = list(dict.fromkeys(rec.events + ["INTERRUPT"]))
            for _ in range(3):
                self.step()
            end_e = self.trace[-1].energy_conflict
            alt_mem = self.memories[0][0] if self.memories else None
            reframed = [
                f"⚡ 势能突变中断（第 {rec.step} 拍，E 从 {pre_e:.2f} 飙升至 {spike_e:.2f}）：立即终止原输出。",
                f"新注入反例：{interrupt_text}",
            ]
            if alt_mem:
                reframed.append(f"候选备选记忆：{alt_mem}")
            return InterruptResult(
                interrupted=True,
                interrupt_step=rec.step,
                pre_conflict=round(pre_e, 4),
                spike_conflict=round(spike_e, 4),
                final_conflict=round(end_e, 4),
                initial_readout=pre.readout[:1],
                reframed_readout=reframed,
                trace=list(self.trace),
            )
        return InterruptResult(
            interrupted=False,
            interrupt_step=rec.step,
            pre_conflict=round(pre_e, 4),
            spike_conflict=round(spike_e, 4),
            final_conflict=round(spike_e, 4),
            initial_readout=pre.readout[:1],
            reframed_readout=pre.readout,
            trace=list(self.trace),
        )
