"""Apple Silicon MPS batched large-population MAP-Elites QD and POET co-evolution.

Executes `B` heterogeneous living cortical fields (`LivingGenome` x 13 continuous biophysical genes)
simultaneously as `(B, N)` / `(B, N, N)` tensors in `torch.float32` on Apple Silicon MPS (graceful
CPU fallback), strictly inside `torch.no_grad()` (`requires_grad=False` everywhere).

Two coupled evolutionary algorithms run natively on the MPS batch engine:
1. **3D MAP-Elites Quality-Diversity (`MPSMAPElitesArchive`)**: 18 niches over
   `(retention, agility, consolidation)` with BLX-alpha/uniform crossover and adaptive mutation.
2. **POET Open-Ended Co-Evolution (`run_mps_poet_arm`)**: co-evolves a frontier of programmatic
   `CognitiveEnvGenome` worlds (pattern count, fake-shock storm intensity, live attractor switching,
   cue sparsity, sensor noise, pattern correlation) with paired `MPSMAPElitesArchive` brain archives
   via Goldilocks Minimal Criterion births, 6D k-NN novelty ranking, and batched cross-niche elite
   transfer, evaluated on an unseen held-out `EXTREME_OOD_ENV` + `E0` & historical retention.

Strictly ZERO PyTorch autograd, ZERO backpropagation, ZERO LLM, ZERO task labels or replay buffers,
and ZERO edits to existing passing modules.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_mps_qd_poet
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.living_attractor import LivingField, LivingParams, LivingState, sample_patterns
from fieldmind.living_mps_batch import BatchedLivingState, _sync, default_device

OUTPUT = Path(__file__).with_name("living_mps_qd_poet_results.json")
OUTPUT_N128 = Path(__file__).with_name("living_mps_n128_b128_results.json")

GENE_NAMES: Tuple[str, ...] = (
    "beta",
    "g_adapt",
    "tau_a",
    "k_adapt_rel",
    "q0_rel",
    "tau_q",
    "eta_tag",
    "tau_tr_tag",
    "tau_tag",
    "lambda_tag",
    "gamma_c",
    "c_floor",
    "tau_theta",
)

GENE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "beta": (1.5, 4.0),
    "g_adapt": (0.05, 0.70),
    "tau_a": (1.8, 14.0),
    "k_adapt_rel": (0.0, 6.5),
    "q0_rel": (0.12, 0.90),
    "tau_q": (0.25, 3.5),
    "eta_tag": (1.0, 6.0),
    "tau_tr_tag": (0.7, 5.5),
    "tau_tag": (1.0, 9.0),
    "lambda_tag": (0.05, 1.40),
    "gamma_c": (0.35, 1.80),
    "c_floor": (0.01, 0.45),
    "tau_theta": (3.5, 30.0),
}


@dataclass(frozen=True)
class LivingGenome:
    beta: float
    g_adapt: float
    tau_a: float
    k_adapt_rel: float
    q0_rel: float
    tau_q: float
    eta_tag: float
    tau_tr_tag: float
    tau_tag: float
    lambda_tag: float
    gamma_c: float
    c_floor: float
    tau_theta: float

    def to_living_params(self) -> LivingParams:
        return replace(
            ADAPTIVE_PARAMS,
            beta=float(self.beta),
            g_adapt=float(self.g_adapt),
            tau_a=float(self.tau_a),
            k_adapt_rel=float(self.k_adapt_rel),
            q0_rel=float(self.q0_rel),
            tau_q=float(self.tau_q),
            eta_tag=float(self.eta_tag),
            tau_tr_tag=float(self.tau_tr_tag),
            tau_tag=float(self.tau_tag),
            lambda_tag=float(self.lambda_tag),
            gamma_c=float(self.gamma_c),
            c_floor=float(self.c_floor),
            tau_theta=float(self.tau_theta),
            rel_hill=True,
            tag_power=4,
        )

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(getattr(self, k)), 4) for k in GENE_NAMES}

    def to_array(self) -> NDArray[np.float64]:
        return np.array([float(getattr(self, k)) for k in GENE_NAMES], dtype=np.float64)

    @classmethod
    def from_array(cls, arr: NDArray[np.float64]) -> "LivingGenome":
        kw: Dict[str, float] = {}
        for idx, name in enumerate(GENE_NAMES):
            lo, hi = GENE_BOUNDS[name]
            kw[name] = float(np.clip(arr[idx], lo, hi))
        return cls(**kw)


GEN0_NAIVE_GENOME = LivingGenome(
    beta=1.8,
    g_adapt=0.12,
    tau_a=8.0,
    k_adapt_rel=0.0,
    q0_rel=0.55,
    tau_q=1.8,
    eta_tag=1.4,
    tau_tr_tag=4.2,
    tau_tag=1.6,
    lambda_tag=0.12,
    gamma_c=0.45,
    c_floor=0.015,
    tau_theta=22.0,
)

DEFAULT_ADAPTIVE_GENOME = LivingGenome(
    beta=float(ADAPTIVE_PARAMS.beta),
    g_adapt=float(ADAPTIVE_PARAMS.g_adapt),
    tau_a=float(ADAPTIVE_PARAMS.tau_a),
    k_adapt_rel=float(ADAPTIVE_PARAMS.k_adapt_rel),
    q0_rel=float(ADAPTIVE_PARAMS.q0_rel),
    tau_q=float(ADAPTIVE_PARAMS.tau_q),
    eta_tag=float(ADAPTIVE_PARAMS.eta_tag),
    tau_tr_tag=float(ADAPTIVE_PARAMS.tau_tr_tag),
    tau_tag=float(ADAPTIVE_PARAMS.tau_tag),
    lambda_tag=float(ADAPTIVE_PARAMS.lambda_tag),
    gamma_c=float(ADAPTIVE_PARAMS.gamma_c),
    c_floor=float(ADAPTIVE_PARAMS.c_floor),
    tau_theta=float(ADAPTIVE_PARAMS.tau_theta),
)


def _norm_genes(genome: LivingGenome) -> NDArray[np.float64]:
    out = np.empty(len(GENE_NAMES), dtype=np.float64)
    for idx, name in enumerate(GENE_NAMES):
        lo, hi = GENE_BOUNDS[name]
        out[idx] = (float(getattr(genome, name)) - lo) / (hi - lo)
    return out


def _denorm_genes(u: NDArray[np.float64]) -> LivingGenome:
    kw: Dict[str, float] = {}
    for idx, name in enumerate(GENE_NAMES):
        lo, hi = GENE_BOUNDS[name]
        kw[name] = float(lo + np.clip(u[idx], 0.0, 1.0) * (hi - lo))
    return LivingGenome(**kw)


def mutate_genome(
    genome: LivingGenome,
    rng: np.random.Generator,
    *,
    sigma: float = 0.16,
) -> LivingGenome:
    u = _norm_genes(genome)
    n_mut = int(rng.integers(2, 6))
    idxs = rng.choice(len(GENE_NAMES), size=n_mut, replace=False)
    for idx in idxs:
        u[int(idx)] = float(np.clip(u[int(idx)] + rng.normal(0.0, sigma), 0.0, 1.0))
    # Give contradiction-gated adaptation release a clean chance to awaken from 0.
    k_idx = GENE_NAMES.index("k_adapt_rel")
    if genome.k_adapt_rel < 0.05 and float(rng.random()) < 0.30:
        u[k_idx] = float(np.clip(abs(rng.normal(0.28, 0.18)), 0.05, 0.90))
    return _denorm_genes(u)


def crossover_genomes(
    g_a: LivingGenome,
    g_b: LivingGenome,
    rng: np.random.Generator,
    *,
    alpha: float = 0.25,
) -> LivingGenome:
    ua = _norm_genes(g_a)
    ub = _norm_genes(g_b)
    if float(rng.random()) < 0.5:
        mask = rng.random(len(GENE_NAMES)) < 0.5
        uc = np.where(mask, ua, ub)
    else:
        lo = np.minimum(ua, ub)
        hi = np.maximum(ua, ub)
        span = hi - lo
        uc = rng.uniform(np.clip(lo - alpha * span, 0.0, 1.0), np.clip(hi + alpha * span, 0.0, 1.0))
    return _denorm_genes(uc)


@dataclass(frozen=True)
class CognitiveEnvGenome:
    env_id: str
    n_patterns: int
    n_fake_shocks: int
    fake_amp: float
    n_switches: int
    cue_frac: float
    noise_sigma: float
    pattern_corr: float
    seed_tag: int
    parent_id: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


SEED_ENV_E0 = CognitiveEnvGenome(
    env_id="E0",
    n_patterns=2,
    n_fake_shocks=0,
    fake_amp=0.0,
    n_switches=0,
    cue_frac=0.50,
    noise_sigma=0.0,
    pattern_corr=0.0,
    seed_tag=11,
)

DIRECT_HARD_ENV = CognitiveEnvGenome(
    env_id="HARD_DIRECT",
    n_patterns=3,
    n_fake_shocks=24,
    fake_amp=1.80,
    n_switches=4,
    cue_frac=0.35,
    noise_sigma=0.25,
    pattern_corr=0.0,
    seed_tag=701,
)

EXTREME_OOD_ENV = CognitiveEnvGenome(
    env_id="OOD_EXTREME",
    n_patterns=3,
    n_fake_shocks=24,
    fake_amp=1.85,
    n_switches=4,
    cue_frac=0.35,
    noise_sigma=0.28,
    pattern_corr=0.0,
    seed_tag=991,
)

DIRECT_HARD_ENV_N128 = CognitiveEnvGenome(
    env_id="HARD_DIRECT_N128",
    n_patterns=5,
    n_fake_shocks=32,
    fake_amp=1.85,
    n_switches=5,
    cue_frac=0.30,
    noise_sigma=0.28,
    pattern_corr=0.0,
    seed_tag=1701,
)

EXTREME_OOD_ENV_N128 = CognitiveEnvGenome(
    env_id="OOD_EXTREME_N128",
    n_patterns=5,
    n_fake_shocks=32,
    fake_amp=1.90,
    n_switches=5,
    cue_frac=0.30,
    noise_sigma=0.30,
    pattern_corr=0.0,
    seed_tag=1991,
)


def env_descriptor(env: CognitiveEnvGenome) -> NDArray[np.float64]:
    """6D structural environment descriptor normalized into `[0, 1]`."""
    return np.array(
        [
            float(env.n_patterns - 2) / 2.0,
            float(env.n_fake_shocks) / 32.0,
            float(env.fake_amp) / 2.00,
            float(env.n_switches) / 4.0,
            float(0.50 - env.cue_frac) / 0.22,
            0.7 * (float(env.noise_sigma) / 0.40) + 0.3 * (float(env.pattern_corr) / 0.25),
        ],
        dtype=np.float64,
    )


def env_difficulty(env: CognitiveEnvGenome) -> float:
    return round(float(np.mean(np.clip(env_descriptor(env), 0.0, 1.0))), 4)


def mutate_env_genome(
    parent: CognitiveEnvGenome,
    rng: np.random.Generator,
    env_id: str,
    *,
    max_patterns: int = 4,
    max_switches: int = 4,
) -> CognitiveEnvGenome:
    n_pat = parent.n_patterns
    n_fake = parent.n_fake_shocks
    fake_amp = parent.fake_amp
    n_sw = parent.n_switches
    cue = parent.cue_frac
    noise = parent.noise_sigma
    corr = parent.pattern_corr

    n_axes = int(rng.integers(1, 3))
    axes = rng.choice(6, size=n_axes, replace=False)
    for ax in axes:
        a = int(ax)
        if a == 0:
            step = 1 if float(rng.random()) < 0.85 else -1
            n_pat = int(np.clip(n_pat + step, 2, int(max_patterns)))
        elif a == 1:
            step = int(rng.integers(6, 13)) if float(rng.random()) < 0.85 else -int(rng.integers(2, 6))
            n_fake = int(np.clip(n_fake + step, 0, 32))
            if n_fake > 0 and fake_amp < 1.0:
                fake_amp = float(np.clip(1.1 + rng.uniform(0.0, 0.45), 1.0, 2.0))
        elif a == 2:
            if n_fake == 0:
                n_fake = int(rng.integers(6, 12))
            step = float(rng.uniform(0.20, 0.45)) if float(rng.random()) < 0.85 else -float(rng.uniform(0.05, 0.18))
            fake_amp = float(np.clip(fake_amp + step, 0.0, 2.0))
        elif a == 3:
            step = int(rng.integers(1, 3)) if float(rng.random()) < 0.85 else -1
            n_sw = int(np.clip(n_sw + step, 0, int(max_switches)))
        elif a == 4:
            step = -float(rng.uniform(0.04, 0.09)) if float(rng.random()) < 0.85 else float(rng.uniform(0.02, 0.05))
            cue = float(np.clip(cue + step, 0.28, 0.50))
        elif a == 5:
            if float(rng.random()) < 0.80:
                noise = float(np.clip(noise + rng.uniform(0.06, 0.16), 0.0, 0.40))
            else:
                corr = float(np.clip(corr + rng.uniform(0.03, 0.08), 0.0, 0.25))

    return CognitiveEnvGenome(
        env_id=env_id,
        n_patterns=n_pat,
        n_fake_shocks=n_fake,
        fake_amp=round(fake_amp, 3),
        n_switches=n_sw,
        cue_frac=round(cue, 3),
        noise_sigma=round(noise, 3),
        pattern_corr=round(corr, 3),
        seed_tag=int(rng.integers(100, 99999)),
        parent_id=parent.env_id,
    )


class _GraphBank:
    """Reusable `(B, N, N)` sparse cortical graph tensors pinned on MPS/CPU."""

    def __init__(self, batch_size: int, size: int, base_seed: int, device: torch.device) -> None:
        self.batch_size = int(batch_size)
        self.size = int(size)
        self.base_seed = int(base_seed)
        self.device = device
        pairs = [
            LivingField.random(base_seed + i, size=size, mode="adaptive_tag", params=ADAPTIVE_PARAMS)
            for i in range(batch_size)
        ]
        fields = [p[0] for p in pairs]
        states = [p[1] for p in pairs]
        with torch.no_grad():
            self.w_base = torch.tensor(np.stack([f.w_base for f in fields]), dtype=torch.float32, device=device)
            self.mask = torch.tensor(np.stack([f.mask for f in fields]), dtype=torch.float32, device=device)
            self.deg = torch.tensor(np.stack([f.deg for f in fields]), dtype=torch.float32, device=device)
            self.response = torch.tensor(
                np.stack([f.traits.response for f in fields]), dtype=torch.float32, device=device
            )
            self.recovery = torch.tensor(
                np.stack([f.traits.recovery for f in fields]), dtype=torch.float32, device=device
            )
            self.plasticity = torch.tensor(
                np.stack([f.traits.plasticity for f in fields]), dtype=torch.float32, device=device
            )
            self.d_sym = torch.sqrt(self.deg.unsqueeze(2) * self.deg.unsqueeze(1))
            self.p_sym_mask = 0.5 * (self.plasticity.unsqueeze(2) + self.plasticity.unsqueeze(1)) * self.mask
            self.mask_over_d_sym = self.mask / self.d_sym
            self.inv_response = 1.0 / self.response
            self.inv_deg = 1.0 / self.deg
            self.init_x = torch.tensor(np.stack([s.x for s in states]), dtype=torch.float32, device=device)
            self.init_a = torch.tensor(np.stack([s.a for s in states]), dtype=torch.float32, device=device)
            self.init_f = torch.tensor(np.stack([s.f for s in states]), dtype=torch.float32, device=device)
            self.init_s = torch.tensor(np.stack([s.s for s in states]), dtype=torch.float32, device=device)
            self.init_c = torch.tensor(
                np.stack([np.zeros((size, size)) if s.c is None else s.c for s in states]),
                dtype=torch.float32,
                device=device,
            )
            self.init_q = torch.tensor(
                np.stack([np.zeros(size) if s.q is None else s.q for s in states]),
                dtype=torch.float32,
                device=device,
            )
            self.init_theta_c = torch.tensor(
                np.stack([np.full(size, ADAPTIVE_PARAMS.theta_init) if s.theta_c is None else s.theta_c for s in states]),
                dtype=torch.float32,
                device=device,
            )

    def fresh_state(self, n: Optional[int] = None) -> BatchedLivingState:
        b = self.batch_size if n is None else int(n)
        with torch.no_grad():
            return BatchedLivingState(
                x=self.init_x[:b].clone(),
                a=self.init_a[:b].clone(),
                f=self.init_f[:b].clone(),
                s=self.init_s[:b].clone(),
                c=self.init_c[:b].clone(),
                q=self.init_q[:b].clone(),
                theta_c=self.init_theta_c[:b].clone(),
            )


_GRAPH_BANK_CACHE: Dict[Tuple[int, int, int, str], _GraphBank] = {}


def _get_graph_bank(batch_size: int, size: int, base_seed: int, device: torch.device) -> _GraphBank:
    key = (int(batch_size), int(size), int(base_seed), device.type)
    bank = _GRAPH_BANK_CACHE.get(key)
    if bank is None:
        bank = _GraphBank(batch_size, size, base_seed, device)
        _GRAPH_BANK_CACHE[key] = bank
    return bank


class HeterogeneousBatchedLivingField:
    """Vectorized `(B, N, N)` adaptive-tag `LivingField` with per-agent biophysical parameters."""

    def __init__(
        self,
        *,
        genomes: Sequence[LivingGenome],
        w_base: torch.Tensor,
        mask: torch.Tensor,
        deg: torch.Tensor,
        response: torch.Tensor,
        recovery: torch.Tensor,
        plasticity: torch.Tensor,
        d_sym: Optional[torch.Tensor] = None,
        p_sym_mask: Optional[torch.Tensor] = None,
        mask_over_d_sym: Optional[torch.Tensor] = None,
        inv_response: Optional[torch.Tensor] = None,
        inv_deg: Optional[torch.Tensor] = None,
    ) -> None:
        self.device = w_base.device
        self.dtype = w_base.dtype
        self.batch_size = int(w_base.shape[0])
        self.size = int(w_base.shape[1])
        if len(genomes) != self.batch_size:
            raise ValueError("len(genomes) must match batch_size")

        with torch.no_grad():
            self.w_base = w_base.detach()
            self.mask = mask.detach()
            self.deg = deg.detach()
            self.response = response.detach()
            self.recovery = recovery.detach()
            self.plasticity = plasticity.detach()
            self.d_sym = torch.sqrt(self.deg.unsqueeze(2) * self.deg.unsqueeze(1)) if d_sym is None else d_sym.detach()
            self.p_sym_mask = (
                0.5 * (self.plasticity.unsqueeze(2) + self.plasticity.unsqueeze(1)) * self.mask
                if p_sym_mask is None
                else p_sym_mask.detach()
            )
            self.mask_over_d_sym = self.mask / self.d_sym if mask_over_d_sym is None else mask_over_d_sym.detach()
            self.inv_response = (1.0 / self.response) if inv_response is None else inv_response.detach()
            self.inv_deg = (1.0 / self.deg) if inv_deg is None else inv_deg.detach()

            arr = np.stack([g.to_array() for g in genomes]).astype(np.float32)  # (B, 13)
            gt = torch.tensor(arr, dtype=torch.float32, device=self.device)
            col = {name: gt[:, idx] for idx, name in enumerate(GENE_NAMES)}
            self.beta = col["beta"].unsqueeze(1)
            self.g_adapt = col["g_adapt"].unsqueeze(1)
            self.tau_a = col["tau_a"].unsqueeze(1)
            self.inv_tau_a_rec = 1.0 / (self.tau_a * self.recovery)
            self.k_adapt_rel = col["k_adapt_rel"].unsqueeze(1)
            self.q0_rel_sq = (col["q0_rel"] * col["q0_rel"]).unsqueeze(1)
            self.inv_tau_q = (1.0 / col["tau_q"]).unsqueeze(1)
            self.eta_tag_m = col["eta_tag"].view(self.batch_size, 1, 1) * self.mask_over_d_sym
            self.inv_tau_tr_tag = (1.0 / col["tau_tr_tag"]).view(self.batch_size, 1, 1)
            self.inv_tau_tag = (1.0 / col["tau_tag"]).view(self.batch_size, 1, 1)
            self.lambda_tag = col["lambda_tag"].view(self.batch_size, 1, 1)
            self.gamma_c = col["gamma_c"].view(self.batch_size, 1, 1)
            self.c_floor = col["c_floor"].view(self.batch_size, 1, 1)
            self.inv_tau_theta = (1.0 / col["tau_theta"]).unsqueeze(1)

    @classmethod
    def from_graph_bank(
        cls,
        genomes: Sequence[LivingGenome],
        bank: _GraphBank,
    ) -> "HeterogeneousBatchedLivingField":
        b = len(genomes)
        if b > bank.batch_size:
            raise ValueError(f"Requested {b} > bank.batch_size {bank.batch_size}")
        return cls(
            genomes=genomes,
            w_base=bank.w_base[:b],
            mask=bank.mask[:b],
            deg=bank.deg[:b],
            response=bank.response[:b],
            recovery=bank.recovery[:b],
            plasticity=bank.plasticity[:b],
            d_sym=bank.d_sym[:b],
            p_sym_mask=bank.p_sym_mask[:b],
            mask_over_d_sym=bank.mask_over_d_sym[:b],
            inv_response=bank.inv_response[:b],
            inv_deg=bank.inv_deg[:b],
        )

    @classmethod
    def from_cpu_fields(
        cls,
        fields: Sequence[LivingField],
        genomes: Sequence[LivingGenome],
        device: Optional[torch.device | str] = None,
    ) -> "HeterogeneousBatchedLivingField":
        dev = default_device() if device is None else torch.device(device)
        with torch.no_grad():
            return cls(
                genomes=genomes,
                w_base=torch.tensor(np.stack([f.w_base for f in fields]), dtype=torch.float32, device=dev),
                mask=torch.tensor(np.stack([f.mask for f in fields]), dtype=torch.float32, device=dev),
                deg=torch.tensor(np.stack([f.deg for f in fields]), dtype=torch.float32, device=dev),
                response=torch.tensor(np.stack([f.traits.response for f in fields]), dtype=torch.float32, device=dev),
                recovery=torch.tensor(np.stack([f.traits.recovery for f in fields]), dtype=torch.float32, device=dev),
                plasticity=torch.tensor(np.stack([f.traits.plasticity for f in fields]), dtype=torch.float32, device=dev),
            )

    def _rate_frozen_vec(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        q: torch.Tensor,
        w_eff: torch.Tensor,
        drive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1)
        e = x - h
        dq = (e * e - q) * self.inv_tau_q
        q2 = q * q
        gate = q2 / (q2 + self.q0_rel_sq)
        g_eff = self.g_adapt + self.k_adapt_rel * gate
        dx = (torch.tanh(self.beta * (h + drive) - g_eff * a) - x) * self.inv_response
        da = (x - a) * self.inv_tau_a_rec
        return dx, da, dq

    def _rate_learn(
        self,
        st: BatchedLivingState,
        drive: torch.Tensor,
    ) -> BatchedLivingState:
        x, a, f, s = st.x, st.a, st.f, st.s
        c_cur = st.c
        q_cur = st.q
        th_cur = st.theta_c
        assert c_cur is not None and q_cur is not None and th_cur is not None
        xu = x.unsqueeze(-1)
        h = (torch.bmm(self.w_base, xu) + torch.bmm(s, xu) + torch.bmm(f, xu)).squeeze(-1)
        e = x - h
        dq = (e * e - q_cur) * self.inv_tau_q
        q2 = q_cur * q_cur
        gate = q2 / (q2 + self.q0_rel_sq)
        g_eff = self.g_adapt + self.k_adapt_rel * gate
        dx = (torch.tanh(self.beta * (h + drive) - g_eff * a) - x) * self.inv_response
        da = (x - a) * self.inv_tau_a_rec

        ee = e.unsqueeze(2) * e.unsqueeze(1)
        u = self.d_sym * f
        u_rms = torch.sqrt(torch.sum((u * u) * self.mask, dim=2) * self.inv_deg + 1e-12)
        dth = (u_rms - th_cur) * self.inv_tau_theta
        th_sym = 0.5 * (th_cur.unsqueeze(2) + th_cur.unsqueeze(1))
        c0_loc = self.gamma_c * th_sym + self.c_floor
        dc = ((u - c_cur) * self.inv_tau_tag) * self.mask
        c2 = c_cur * c_cur
        cp = c2 * c2
        c02 = c0_loc * c0_loc
        c0p = c02 * c02
        phi = cp / (cp + c0p)
        write = self.eta_tag_m * ee
        transfer = (phi * self.inv_tau_tr_tag) * f
        leak = self.lambda_tag * (1.0 - phi) * f
        df = self.p_sym_mask * (write - transfer - leak)
        ds = self.p_sym_mask * transfer
        return BatchedLivingState(dx, da, df, ds, dc, dq, dth)

    def advance(
        self,
        start: BatchedLivingState,
        duration: float,
        *,
        dt: float = 0.1,
        drive: Optional[torch.Tensor] = None,
        learn: bool = True,
    ) -> BatchedLivingState:
        """Exact midpoint RK2 integration on MPS/CPU strictly inside `torch.no_grad()`."""
        steps = round(duration / dt)
        if steps <= 0:
            return start.clone()
        half_dt = 0.5 * float(dt)
        fdt = float(dt)
        with torch.no_grad():
            drv = (
                torch.zeros((self.batch_size, self.size), dtype=self.dtype, device=self.device)
                if drive is None
                else drive.detach()
            )
            if not learn:
                w_eff = self.w_base + start.s + start.f
                x = start.x
                a = start.a
                q = torch.zeros_like(x) if start.q is None else start.q
                for _ in range(steps):
                    dx1, da1, dq1 = self._rate_frozen_vec(x, a, q, w_eff, drv)
                    dx2, da2, dq2 = self._rate_frozen_vec(
                        x + half_dt * dx1,
                        a + half_dt * da1,
                        q + half_dt * dq1,
                        w_eff,
                        drv,
                    )
                    x = x + fdt * dx2
                    a = a + fdt * da2
                    q = q + fdt * dq2
                return BatchedLivingState(x, a, start.f, start.s, start.c, q, start.theta_c)

            st = start
            for _ in range(steps):
                k1 = self._rate_learn(st, drv)
                mid = BatchedLivingState(
                    x=st.x + half_dt * k1.x,
                    a=st.a + half_dt * k1.a,
                    f=st.f + half_dt * k1.f,
                    s=st.s + half_dt * k1.s,
                    c=st.c + half_dt * k1.c,  # type: ignore[operator]
                    q=st.q + half_dt * k1.q,  # type: ignore[operator]
                    theta_c=st.theta_c + half_dt * k1.theta_c,  # type: ignore[operator]
                )
                k2 = self._rate_learn(mid, drv)
                st = BatchedLivingState(
                    x=st.x + fdt * k2.x,
                    a=st.a + fdt * k2.a,
                    f=st.f + fdt * k2.f,
                    s=st.s + fdt * k2.s,
                    c=st.c + fdt * k2.c,  # type: ignore[operator]
                    q=st.q + fdt * k2.q,  # type: ignore[operator]
                    theta_c=st.theta_c + fdt * k2.theta_c,  # type: ignore[operator]
                )
            return st


def _build_env_episode_data(
    env: CognitiveEnvGenome,
    size: int,
    eval_seed: int,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
    """Generate deterministic orthogonal patterns, realistic fake shocks, cues & noise."""
    pat_seed = int(env.seed_tag) * 1009 + int(eval_seed) * 31 + size
    pats = sample_patterns(size, env.n_patterns, seed=pat_seed, max_abs_cos=0.35)
    rng = np.random.default_rng(pat_seed + 17)
    if env.pattern_corr > 0.0:
        tmpl = rng.choice((-1.0, 1.0), size=size)
        n_shared = max(0, min(size // 4, int(round(env.pattern_corr * size * 0.5))))
        if n_shared > 0:
            pats = pats.copy()
            pats[:, :n_shared] = tmpl[:n_shared]
    n_reps = 3
    train_noise = rng.normal(0.0, env.noise_sigma, size=(env.n_patterns, n_reps, size))
    cue_n = max(2, int(round(env.cue_frac * size)))
    cue_idx = np.arange(cue_n, dtype=np.int64)
    cue_noise = rng.normal(0.0, 0.35 * env.noise_sigma, size=(env.n_patterns, cue_n))
    fakes = sample_patterns(size, max(env.n_fake_shocks, 1), seed=pat_seed + 88000, max_abs_cos=0.65)
    return pats, train_noise, fakes, cue_idx, cue_noise


def evaluate_population_mps(
    genomes: Sequence[LivingGenome],
    env: CognitiveEnvGenome,
    *,
    size: int = 64,
    device: Optional[torch.device | str] = None,
    eval_seed: int = 0,
    bank_seed: int = 4000,
) -> Dict[str, NDArray[np.float64]]:
    """Evaluate `B` heterogeneous `LivingGenome`s simultaneously on MPS/CPU inside `torch.no_grad()`."""
    b = len(genomes)
    assert b >= 1
    dev = default_device() if device is None else torch.device(device)
    cap = max(b, 64) if b <= 64 else b
    bank = _get_graph_bank(cap, size, bank_seed, dev)
    bf = HeterogeneousBatchedLivingField.from_graph_bank(genomes, bank)
    st = bank.fresh_state(b)
    pats, train_noise, fakes, cue_idx, cue_noise = _build_env_episode_data(env, size, eval_seed)
    unc_idx = np.arange(cue_idx.size, size, dtype=np.int64)
    n_reps = int(train_noise.shape[1])

    with torch.no_grad():
        pats_t = torch.tensor(pats, dtype=torch.float32, device=dev)
        tr_noise_t = torch.tensor(train_noise, dtype=torch.float32, device=dev)
        fakes_t = torch.tensor(fakes, dtype=torch.float32, device=dev)
        cue_noise_t = torch.tensor(cue_noise, dtype=torch.float32, device=dev)

        # 1. Sustained continual learning per pattern (real experience crossing tag threshold).
        for k in range(env.n_patterns):
            for rep in range(n_reps):
                drv = (1.3 * pats_t[k] + tr_noise_t[k, rep]).unsqueeze(0).expand(b, -1)
                st = bf.advance(st, 0.6, dt=0.1, drive=drv, learn=True)
                st = bf.advance(st, 0.3, dt=0.1, drive=None, learn=True)

        # 2. Fake-shock storm filtering test (0.3s distractors matching noise_filter_bench).
        for fi in range(env.n_fake_shocks):
            drv = (float(env.fake_amp) * fakes_t[fi]).unsqueeze(0).expand(b, -1)
            st = bf.advance(st, 0.3, dt=0.1, drive=drv, learn=True)
            st = bf.advance(st, 0.2, dt=0.1, drive=None, learn=True)

        # Consolidation efficiency behavioral descriptor: ||s||_F / (||s||_F + ||f||_F).
        s_norm = torch.sqrt(torch.sum(st.s * st.s, dim=(1, 2)) + 1e-12)
        f_norm = torch.sqrt(torch.sum(st.f * st.f, dim=(1, 2)) + 1e-12)
        bd_cons = (s_norm / (s_norm + f_norm + 1e-8)).cpu().numpy().astype(np.float64)

        finite_ok = (
            torch.isfinite(st.x).all(dim=1)
            & torch.isfinite(st.s).all(dim=(1, 2))
            & torch.isfinite(st.f).all(dim=(1, 2))
        ).cpu().numpy()

        # 3. Partial-cue free recall measured by true physical Hopfield overlap on uncued units.
        recalls = np.zeros((b, env.n_patterns), dtype=np.float64)
        quick_align = np.zeros((b, env.n_patterns), dtype=np.float64)
        z_n = torch.zeros((b, size), dtype=torch.float32, device=dev)
        for k in range(env.n_patterns):
            cue_drv = torch.zeros((b, size), dtype=torch.float32, device=dev)
            cue_drv[:, cue_idx] = (1.2 * pats_t[k, cue_idx] + cue_noise_t[k]).unsqueeze(0).expand(b, -1)
            pr = BatchedLivingState(x=z_n, a=z_n, f=st.f, s=st.s, c=st.c, q=z_n, theta_c=st.theta_c)
            pr = bf.advance(pr, 1.0, dt=0.1, drive=cue_drv, learn=False)
            tv = pats_t[k, unc_idx].unsqueeze(0)
            q_ov = torch.mean(pr.x[:, unc_idx] * tv, dim=1)
            quick_align[:, k] = np.clip(q_ov.cpu().numpy(), 0.0, 1.0)
            pr = bf.advance(pr, 3.0, dt=0.1, drive=None, learn=False)
            ov = torch.mean(pr.x[:, unc_idx] * tv, dim=1)
            recalls[:, k] = np.clip(ov.cpu().numpy(), 0.0, 1.0)

        mean_recall = np.mean(recalls, axis=1)
        min_recall = np.min(recalls, axis=1)

        # 4. Live multi-hop partial-cue attractor switching (NO neural reset between hops!).
        if env.n_switches > 0:
            sw_state = BatchedLivingState(x=z_n, a=z_n, f=st.f, s=st.s, c=st.c, q=z_n, theta_c=st.theta_c)
            d0 = (1.2 * pats_t[0]).unsqueeze(0).expand(b, -1)
            sw_state = bf.advance(sw_state, 1.0, dt=0.1, drive=d0, learn=False)
            sw_state = bf.advance(sw_state, 2.0, dt=0.1, drive=None, learn=False)
            hop_ov = np.zeros((b, env.n_switches), dtype=np.float64)
            for h in range(env.n_switches):
                tgt_k = (h + 1) % env.n_patterns
                cd = torch.zeros((b, size), dtype=torch.float32, device=dev)
                cd[:, cue_idx] = (1.2 * pats_t[tgt_k, cue_idx]).unsqueeze(0).expand(b, -1)
                sw_state = bf.advance(sw_state, 1.0, dt=0.1, drive=cd, learn=False)
                sw_state = bf.advance(sw_state, 3.0, dt=0.1, drive=None, learn=False)
                tv = pats_t[tgt_k, unc_idx].unsqueeze(0)
                ho = torch.mean(sw_state.x[:, unc_idx] * tv, dim=1)
                hop_ov[:, h] = np.clip(ho.cpu().numpy(), 0.0, 1.0)
            switch_score = np.mean(hop_ov, axis=1)
            agility = switch_score
            fitness = 0.25 * mean_recall + 0.20 * min_recall + 0.55 * switch_score
        else:
            switch_score = np.mean(quick_align, axis=1)
            agility = switch_score
            fitness = 0.65 * mean_recall + 0.35 * min_recall

        assert st.all_no_grad()

    fitness = np.where(finite_ok & np.isfinite(fitness), fitness, 0.0)
    mean_recall = np.where(finite_ok & np.isfinite(mean_recall), mean_recall, 0.0)
    min_recall = np.where(finite_ok & np.isfinite(min_recall), min_recall, 0.0)
    switch_score = np.where(finite_ok & np.isfinite(switch_score), switch_score, 0.0)
    agility = np.where(finite_ok & np.isfinite(agility), agility, 0.0)
    bd_cons = np.where(finite_ok & np.isfinite(bd_cons), bd_cons, 0.0)

    return {
        "fitness": fitness,
        "mean_recall": mean_recall,
        "min_recall": min_recall,
        "switch_score": switch_score,
        "bd_retention": mean_recall,
        "bd_agility": agility,
        "bd_consolidation": bd_cons,
    }


def evaluate_population_cpu_reference(
    genomes: Sequence[LivingGenome],
    env: CognitiveEnvGenome,
    *,
    size: int = 64,
    eval_seed: int = 0,
    bank_seed: int = 4000,
) -> Dict[str, NDArray[np.float64]]:
    """Serial CPU `float64` `LivingField` reference implementation for exact parity & speedup tests."""
    b = len(genomes)
    pats, train_noise, fakes, cue_idx, cue_noise = _build_env_episode_data(env, size, eval_seed)
    unc_idx = np.arange(cue_idx.size, size, dtype=np.int64)
    n_reps = int(train_noise.shape[1])
    fitness = np.zeros(b, dtype=np.float64)
    mean_rec = np.zeros(b, dtype=np.float64)
    min_rec = np.zeros(b, dtype=np.float64)
    sw_out = np.zeros(b, dtype=np.float64)
    bd_cons = np.zeros(b, dtype=np.float64)

    for i, g in enumerate(genomes):
        cf, cs = LivingField.random(bank_seed + i, size=size, mode="adaptive_tag", params=g.to_living_params())
        for k in range(env.n_patterns):
            for rep in range(n_reps):
                cs, _, _ = cf.advance(cs, 0.6, dt=0.1, drive=1.3 * pats[k] + train_noise[k, rep], learn=True)
                cs, _, _ = cf.advance(cs, 0.3, dt=0.1, drive=None, learn=True)
        for fi in range(env.n_fake_shocks):
            cs, _, _ = cf.advance(cs, 0.3, dt=0.1, drive=float(env.fake_amp) * fakes[fi], learn=True)
            cs, _, _ = cf.advance(cs, 0.2, dt=0.1, drive=None, learn=True)
        sn = float(np.linalg.norm(cs.s))
        fn = float(np.linalg.norm(cs.f))
        bd_cons[i] = sn / (sn + fn + 1e-8)

        recs = np.zeros(env.n_patterns, dtype=np.float64)
        qa = np.zeros(env.n_patterns, dtype=np.float64)
        for k in range(env.n_patterns):
            drv = np.zeros(size, dtype=np.float64)
            drv[cue_idx] = 1.2 * pats[k, cue_idx] + cue_noise[k]
            pr = LivingState(
                x=np.zeros(size, dtype=np.float64),
                a=np.zeros(size, dtype=np.float64),
                f=cs.f,
                s=cs.s,
                c=cs.c,
                q=np.zeros(size, dtype=np.float64),
                theta_c=cs.theta_c,
            )
            pr, _, _ = cf.advance(pr, 1.0, dt=0.1, drive=drv, learn=False)
            tv = pats[k, unc_idx]
            qa[k] = float(np.clip(np.mean(pr.x[unc_idx] * tv), 0.0, 1.0))
            pr, _, _ = cf.advance(pr, 3.0, dt=0.1, drive=None, learn=False)
            recs[k] = float(np.clip(np.mean(pr.x[unc_idx] * tv), 0.0, 1.0))

        mean_rec[i] = float(np.mean(recs))
        min_rec[i] = float(np.min(recs))
        if env.n_switches > 0:
            sw = LivingState(
                x=np.zeros(size, dtype=np.float64),
                a=np.zeros(size, dtype=np.float64),
                f=cs.f,
                s=cs.s,
                c=cs.c,
                q=np.zeros(size, dtype=np.float64),
                theta_c=cs.theta_c,
            )
            sw, _, _ = cf.advance(sw, 1.0, dt=0.1, drive=1.2 * pats[0], learn=False)
            sw, _, _ = cf.advance(sw, 2.0, dt=0.1, drive=None, learn=False)
            hc = np.zeros(env.n_switches, dtype=np.float64)
            for h in range(env.n_switches):
                tgt_k = (h + 1) % env.n_patterns
                cd = np.zeros(size, dtype=np.float64)
                cd[cue_idx] = 1.2 * pats[tgt_k, cue_idx]
                sw, _, _ = cf.advance(sw, 1.0, dt=0.1, drive=cd, learn=False)
                sw, _, _ = cf.advance(sw, 3.0, dt=0.1, drive=None, learn=False)
                hc[h] = float(np.clip(np.mean(sw.x[unc_idx] * pats[tgt_k, unc_idx]), 0.0, 1.0))
            sw_out[i] = float(np.mean(hc))
            fitness[i] = 0.25 * mean_rec[i] + 0.20 * min_rec[i] + 0.55 * sw_out[i]
        else:
            sw_out[i] = float(np.mean(qa))
            fitness[i] = 0.65 * mean_rec[i] + 0.35 * min_rec[i]

    return {
        "fitness": fitness,
        "mean_recall": mean_rec,
        "min_recall": min_rec,
        "switch_score": sw_out,
        "bd_retention": mean_rec,
        "bd_agility": sw_out,
        "bd_consolidation": bd_cons,
    }


def check_heterogeneous_mps_parity_and_speedup(
    batch_size: int = 64,
    size: int = 64,
    device: Optional[torch.device | str] = None,
    *,
    env: CognitiveEnvGenome = DIRECT_HARD_ENV,
) -> Dict[str, object]:
    """Verify exact state & fitness parity vs CPU float64 and measure real MPS speedup."""
    dev = default_device() if device is None else torch.device(device)
    rng = np.random.default_rng(314)

    # 1. Exact RK2 state parity on 12 diverse heterogeneous genomes (`learn=True` and `learn=False`).
    b_eq, n_eq = 12, 32
    eq_genomes = [mutate_genome(DEFAULT_ADAPTIVE_GENOME, rng, sigma=0.30) for _ in range(b_eq)]
    eq_pairs = [
        LivingField.random(900 + i, size=n_eq, mode="adaptive_tag", params=eq_genomes[i].to_living_params())
        for i in range(b_eq)
    ]
    eq_fields = [p[0] for p in eq_pairs]
    eq_states = [
        LivingState(
            x=rng.normal(0.0, 0.3, n_eq),
            a=rng.normal(0.0, 0.1, n_eq),
            f=rng.normal(0.0, 0.04, (n_eq, n_eq)) * eq_fields[i].mask,
            s=rng.normal(0.0, 0.04, (n_eq, n_eq)) * eq_fields[i].mask,
            c=rng.normal(0.0, 0.04, (n_eq, n_eq)) * eq_fields[i].mask,
            q=np.abs(rng.normal(0.0, 0.15, n_eq)),
            theta_c=np.full(n_eq, 0.15),
        )
        for i in range(b_eq)
    ]
    drives = rng.normal(0.0, 0.8, size=(b_eq, n_eq))
    state_diffs: Dict[str, float] = {}
    bf_eq = HeterogeneousBatchedLivingField.from_cpu_fields(eq_fields, eq_genomes, device=dev)
    with torch.no_grad():
        drv_t = torch.tensor(drives, dtype=torch.float32, device=dev)
        for label, learn in (("learn", True), ("frozen", False)):
            cpu_end = [eq_fields[i].advance(eq_states[i], 1.0, dt=0.1, drive=drives[i], learn=learn)[0] for i in range(b_eq)]
            bs0 = BatchedLivingState(
                x=torch.tensor(np.stack([s.x for s in eq_states]), dtype=torch.float32, device=dev),
                a=torch.tensor(np.stack([s.a for s in eq_states]), dtype=torch.float32, device=dev),
                f=torch.tensor(np.stack([s.f for s in eq_states]), dtype=torch.float32, device=dev),
                s=torch.tensor(np.stack([s.s for s in eq_states]), dtype=torch.float32, device=dev),
                c=torch.tensor(np.stack([s.c for s in eq_states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
                q=torch.tensor(np.stack([s.q for s in eq_states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
                theta_c=torch.tensor(np.stack([s.theta_c for s in eq_states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
            )
            bs_end = bf_eq.advance(bs0, 1.0, dt=0.1, drive=drv_t, learn=learn)
            assert bs_end.all_no_grad()
            _sync(dev)
            state_diffs[label] = max(
                float(np.max(np.abs(np.stack([s.x for s in cpu_end]) - bs_end.x.cpu().numpy()))),
                float(np.max(np.abs(np.stack([s.f for s in cpu_end]) - bs_end.f.cpu().numpy()))),
                float(np.max(np.abs(np.stack([s.s for s in cpu_end]) - bs_end.s.cpu().numpy()))),
            )

    # 2. Full evaluator parity & real wall-clock speedup on `env`.
    pop = [mutate_genome(DEFAULT_ADAPTIVE_GENOME, rng, sigma=0.25) for _ in range(batch_size)]
    # Warm up MPS kernels & graph bank once before timing.
    _ = evaluate_population_mps(pop, env, size=size, device=dev, eval_seed=0)
    _sync(dev)

    t0 = time.perf_counter()
    mps_out = evaluate_population_mps(pop, env, size=size, device=dev, eval_seed=0)
    _sync(dev)
    mps_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    cpu_out = evaluate_population_cpu_reference(pop, env, size=size, eval_seed=0)
    cpu_sec = time.perf_counter() - t1

    fit_mae = float(np.mean(np.abs(mps_out["fitness"] - cpu_out["fitness"])))
    fit_max = float(np.max(np.abs(mps_out["fitness"] - cpu_out["fitness"])))
    return {
        "device": dev.type,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "batch_size": int(batch_size),
        "size": int(size),
        "total_synapses_per_batch": int(batch_size * size * size),
        "max_state_diff_learn": state_diffs["learn"],
        "max_state_diff_frozen": state_diffs["frozen"],
        "max_state_diff": max(state_diffs.values()),
        "fitness_mae": round(fit_mae, 7),
        "fitness_max_diff": round(fit_max, 7),
        "mps_sec": round(mps_sec, 4),
        "cpu_sec": round(cpu_sec, 4),
        "speedup": round(cpu_sec / max(mps_sec, 1e-6), 2),
        "all_no_grad": True,
    }


def _niche_key(bd_ret: float, bd_agi: float, bd_cons: float) -> Tuple[int, int, int]:
    r_bin = 0 if bd_ret < 0.45 else (1 if bd_ret < 0.78 else 2)
    a_bin = 0 if bd_agi < 0.45 else (1 if bd_agi < 0.78 else 2)
    c_bin = 0 if bd_cons < 0.55 else 1
    return (r_bin, a_bin, c_bin)


class MPSMAPElitesArchive:
    """3D (3 x 3 x 2 = 18 niches) MAP-Elites archive for `LivingGenome` populations."""

    def __init__(self) -> None:
        self.niches: Dict[Tuple[int, int, int], Dict[str, object]] = {}
        self.expansions: Dict[Tuple[int, int, int], int] = {}
        self.admissions = 0
        self.crossover_admissions = 0

    @property
    def best_entry(self) -> Optional[Dict[str, object]]:
        if not self.niches:
            return None
        return max(self.niches.values(), key=lambda e: float(e["fitness"]))  # type: ignore[arg-type]

    @property
    def best_fitness(self) -> float:
        be = self.best_entry
        return 0.0 if be is None else float(be["fitness"])  # type: ignore[arg-type]

    @property
    def best_genome(self) -> Optional[LivingGenome]:
        be = self.best_entry
        return None if be is None else be["genome"]  # type: ignore[return-value]

    @property
    def qd_score(self) -> float:
        return float(sum(float(e["fitness"]) for e in self.niches.values()))  # type: ignore[arg-type]

    def try_admit(
        self,
        genome: LivingGenome,
        fitness: float,
        bd_ret: float,
        bd_agi: float,
        bd_cons: float,
        *,
        is_crossover: bool = False,
    ) -> bool:
        key = _niche_key(bd_ret, bd_agi, bd_cons)
        cur = self.niches.get(key)
        if cur is None or float(fitness) > float(cur["fitness"]) + 1e-6:  # type: ignore[arg-type]
            self.niches[key] = {
                "genome": genome,
                "fitness": float(fitness),
                "bd": (float(bd_ret), float(bd_agi), float(bd_cons)),
                "is_crossover": bool(is_crossover),
            }
            self.admissions += 1
            if is_crossover:
                self.crossover_admissions += 1
            return True
        return False

    def admit_batch(
        self,
        genomes: Sequence[LivingGenome],
        metrics: Dict[str, NDArray[np.float64]],
        is_xover: Sequence[bool],
    ) -> int:
        cnt = 0
        fit = metrics["fitness"]
        br = metrics["bd_retention"]
        ba = metrics["bd_agility"]
        bc = metrics["bd_consolidation"]
        for i, g in enumerate(genomes):
            if self.try_admit(
                g,
                float(fit[i]),
                float(br[i]),
                float(ba[i]),
                float(bc[i]),
                is_crossover=bool(is_xover[i]),
            ):
                cnt += 1
        return cnt

    def propose_batch(
        self,
        rng: np.random.Generator,
        batch_size: int = 64,
        *,
        crossover_frac: float = 0.35,
        sigma: float = 0.16,
    ) -> Tuple[List[LivingGenome], List[bool]]:
        keys = list(self.niches.keys())
        elites = [self.niches[k] for k in keys]
        weights = np.array(
            [
                max(float(elites[i]["fitness"]), 0.05)  # type: ignore[arg-type]
                + 0.35 / (1.0 + float(self.expansions.get(keys[i], 0)))
                for i in range(len(keys))
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        genomes: List[LivingGenome] = []
        is_xover: List[bool] = []
        for i in range(batch_size):
            # Preserve one slight elitist exploration slice while evolving freely.
            ia = int(rng.choice(len(keys), p=weights))
            ga = elites[ia]["genome"]
            assert isinstance(ga, LivingGenome)
            self.expansions[keys[ia]] = self.expansions.get(keys[ia], 0) + 1
            if len(keys) >= 2 and float(rng.random()) < crossover_frac:
                ib = int(rng.choice(len(keys), p=weights))
                if ib == ia:
                    ib = (ia + 1) % len(keys)
                gb = elites[ib]["genome"]
                assert isinstance(gb, LivingGenome)
                child = crossover_genomes(ga, gb, rng)
                if float(rng.random()) < 0.70:
                    child = mutate_genome(child, rng, sigma=sigma * 0.85)
                genomes.append(child)
                is_xover.append(True)
            else:
                local_sigma = sigma * (0.65 if i < batch_size // 4 else 1.25)
                genomes.append(mutate_genome(ga, rng, sigma=local_sigma))
                is_xover.append(False)
        return genomes, is_xover


def _evaluate_genome_scalar(
    genome: LivingGenome,
    env: CognitiveEnvGenome,
    *,
    size: int = 64,
    device: Optional[torch.device | str] = None,
    eval_seeds: Sequence[int] = (0, 1, 2),
) -> Dict[str, float]:
    outs = [evaluate_population_mps([genome], env, size=size, device=device, eval_seed=s) for s in eval_seeds]
    return {
        "fitness": round(float(np.mean([float(o["fitness"][0]) for o in outs])), 4),
        "mean_recall": round(float(np.mean([float(o["mean_recall"][0]) for o in outs])), 4),
        "min_recall": round(float(np.mean([float(o["min_recall"][0]) for o in outs])), 4),
        "switch_score": round(float(np.mean([float(o["switch_score"][0]) for o in outs])), 4),
    }


def _seed_initial_population(base: LivingGenome, rng: np.random.Generator, batch_size: int) -> List[LivingGenome]:
    out = [base]
    for i in range(1, batch_size):
        out.append(mutate_genome(base, rng, sigma=0.22 if i < batch_size // 2 else 0.35))
    return out


def run_mps_qd_vs_greedy(
    *,
    seed: int = 0,
    batch_size: int = 64,
    size: int = 64,
    n_gens: int = 18,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """Compare 3D MAP-Elites QD (`B=64` on MPS) against single-lineage Greedy (`B=64` on MPS)."""
    dev = default_device() if device is None else torch.device(device)

    def _run(use_qd: bool) -> Dict[str, object]:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + (101 if use_qd else 202))
        archive = MPSMAPElitesArchive()
        pop = _seed_initial_population(GEN0_NAIVE_GENOME, rng, batch_size)
        is_x = [False] * batch_size
        best_g = GEN0_NAIVE_GENOME
        best_fit = -1.0

        for gen in range(n_gens):
            metrics = evaluate_population_mps(pop, DIRECT_HARD_ENV, size=size, device=dev, eval_seed=gen % 3)
            archive.admit_batch(pop, metrics, is_x)
            idx_b = int(np.argmax(metrics["fitness"]))
            if float(metrics["fitness"][idx_b]) > best_fit:
                best_fit = float(metrics["fitness"][idx_b])
                best_g = pop[idx_b]
            if gen < n_gens - 1:
                if use_qd:
                    pop, is_x = archive.propose_batch(rng, batch_size=batch_size, crossover_frac=0.35, sigma=0.16)
                else:
                    pop = [best_g] + [mutate_genome(best_g, rng, sigma=0.16) for _ in range(batch_size - 1)]
                    is_x = [False] * batch_size

        _sync(dev)
        chosen = archive.best_genome if (use_qd and archive.best_genome is not None) else best_g
        ood = _evaluate_genome_scalar(chosen, EXTREME_OOD_ENV, size=size, device=dev, eval_seeds=(0, 1, 2))
        return {
            "mode": "mps_map_elites_qd" if use_qd else "mps_greedy_single_lineage",
            "niches_filled": len(archive.niches),
            "qd_score": round(archive.qd_score, 4),
            "crossover_admissions": archive.crossover_admissions,
            "train_best_fitness": round(archive.best_fitness if use_qd else best_fit, 4),
            "ood_fitness": ood["fitness"],
            "ood_recall": ood["mean_recall"],
            "ood_switch": ood["switch_score"],
            "total_agent_evals": int(n_gens * batch_size),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "best_genome": chosen.to_dict(),
        }

    return {
        "seed": seed,
        "batch_size": batch_size,
        "n_gens": n_gens,
        "device": dev.type,
        "qd": _run(True),
        "greedy": _run(False),
    }


def _env_novelty(cand: CognitiveEnvGenome, existing: Sequence[CognitiveEnvGenome], k: int = 3) -> float:
    cd = env_descriptor(cand)
    dists = sorted(float(np.linalg.norm(cd - env_descriptor(e))) for e in existing)
    if not dists:
        return 1.0
    return float(np.mean(dists[: min(k, len(dists))]))


def run_mps_poet_arm(
    arm_name: str,
    *,
    seed: int = 0,
    batch_size: int = 64,
    size: int = 64,
    n_gens: int = 24,
    max_active_envs: int = 5,
    device: Optional[torch.device | str] = None,
    direct_env: CognitiveEnvGenome = DIRECT_HARD_ENV,
    ood_env: CognitiveEnvGenome = EXTREME_OOD_ENV,
    max_patterns: int = 4,
    max_switches: int = 4,
) -> Dict[str, object]:
    """Run one controlled MPS POET+QD arm and evaluate on unseen `ood_env` & retention."""
    dev = default_device() if device is None else torch.device(device)
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed + 7001)
    n_transfers = 0
    all_born_envs: List[CognitiveEnvGenome] = []
    total_agent_evals = 0

    if arm_name == "frozen_default_baseline":
        def_ood = _evaluate_genome_scalar(DEFAULT_ADAPTIVE_GENOME, ood_env, size=size, device=dev)
        naive_ood = _evaluate_genome_scalar(GEN0_NAIVE_GENOME, ood_env, size=size, device=dev)
        e0_ret = _evaluate_genome_scalar(DEFAULT_ADAPTIVE_GENOME, SEED_ENV_E0, size=size, device=dev)["fitness"]
        return {
            "arm": arm_name,
            "seed": seed,
            "envs_born": 1,
            "max_difficulty": env_difficulty(SEED_ENV_E0),
            "n_transfers": 0,
            "niches_total": 0,
            "total_agent_evals": 0,
            "ood_fitness": def_ood["fitness"],
            "ood_recall": def_ood["mean_recall"],
            "ood_switch": def_ood["switch_score"],
            "naive_ood_fitness": naive_ood["fitness"],
            "e0_retention": e0_ret,
            "hist_retention": e0_ret,
            "best_genome": DEFAULT_ADAPTIVE_GENOME.to_dict(),
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    if arm_name in ("mps_qd_static_e0", "mps_qd_direct_extreme"):
        target_env = SEED_ENV_E0 if arm_name == "mps_qd_static_e0" else direct_env
        archive = MPSMAPElitesArchive()
        pop = _seed_initial_population(GEN0_NAIVE_GENOME, rng, batch_size)
        is_x = [False] * batch_size
        for gen in range(n_gens):
            metrics = evaluate_population_mps(pop, target_env, size=size, device=dev, eval_seed=gen % 3)
            total_agent_evals += batch_size
            archive.admit_batch(pop, metrics, is_x)
            if gen < n_gens - 1:
                pop, is_x = archive.propose_batch(rng, batch_size=batch_size, crossover_frac=0.35, sigma=0.16)
        chosen = archive.best_genome or GEN0_NAIVE_GENOME
        all_born_envs = [target_env]
        niches_total = len(archive.niches)
    elif arm_name == "mps_poet_qd_coevolve":
        e0_arch = MPSMAPElitesArchive()
        pop0 = _seed_initial_population(GEN0_NAIVE_GENOME, rng, batch_size)
        m0 = evaluate_population_mps(pop0, SEED_ENV_E0, size=size, device=dev, eval_seed=0)
        total_agent_evals += batch_size
        e0_arch.admit_batch(pop0, m0, [False] * batch_size)

        active: List[Tuple[CognitiveEnvGenome, MPSMAPElitesArchive]] = [(SEED_ENV_E0, e0_arch)]
        all_born_envs = [SEED_ENV_E0]
        next_id = 1

        for gen in range(1, n_gens):
            # 1. Parallel MPS MAP-Elites QD evolution step inside each active niche.
            for env, arch in active:
                pop, is_x = arch.propose_batch(rng, batch_size=batch_size, crossover_frac=0.35, sigma=0.17)
                metrics = evaluate_population_mps(pop, env, size=size, device=dev, eval_seed=gen % 3)
                total_agent_evals += batch_size
                arch.admit_batch(pop, metrics, is_x)

            # 2. Periodically spawn a novel Goldilocks environment & run batched cross-niche transfer.
            if gen % 2 == 0:
                elites = [a.best_genome or GEN0_NAIVE_GENOME for _, a in active]
                # Spawn child env from random active parent with Goldilocks Minimal Criterion.
                cands: List[Tuple[float, CognitiveEnvGenome, LivingGenome, Dict[str, NDArray[np.float64]]]] = []
                for ci in range(6):
                    parent_env = active[int(rng.integers(0, len(active)))][0]
                    c_env = mutate_env_genome(
                        parent_env,
                        rng,
                        env_id=f"E{next_id + ci}",
                        max_patterns=max_patterns,
                        max_switches=max_switches,
                    )
                    mc = evaluate_population_mps(elites, c_env, size=size, device=dev, eval_seed=0)
                    total_agent_evals += len(elites)
                    best_i = int(np.argmax(mc["fitness"]))
                    best_s = float(mc["fitness"][best_i])
                    if 0.20 <= best_s <= 0.88:
                        nov = _env_novelty(c_env, all_born_envs)
                        score_rank = nov + 0.85 * max(0.0, env_difficulty(c_env) - env_difficulty(parent_env))
                        cands.append((score_rank, c_env, elites[best_i], mc))

                if cands:
                    cands.sort(key=lambda t: t[0], reverse=True)
                    _, win_env, seed_g, win_m = cands[0]
                    win_env = replace(win_env, env_id=f"E{next_id}")
                    next_id += 1
                    new_arch = MPSMAPElitesArchive()
                    new_arch.admit_batch(elites, win_m, [False] * len(elites))
                    seed_pop = [seed_g] + [mutate_genome(seed_g, rng, sigma=0.14) for _ in range(batch_size - 1)]
                    seed_m = evaluate_population_mps(seed_pop, win_env, size=size, device=dev, eval_seed=gen % 3)
                    total_agent_evals += batch_size
                    new_arch.admit_batch(seed_pop, seed_m, [False] * batch_size)
                    active.append((win_env, new_arch))
                    all_born_envs.append(win_env)
                    if len(active) > max_active_envs:
                        # Keep E0 and the highest-difficulty frontier niches.
                        e0_pair = active[0]
                        rest = sorted(active[1:], key=lambda p: env_difficulty(p[0]), reverse=True)
                        active = [e0_pair] + rest[: max_active_envs - 1]

                # Cross-niche elite transfer evaluated in one MPS batch per host niche.
                if len(active) >= 2:
                    all_elites = [a.best_genome or GEN0_NAIVE_GENOME for _, a in active]
                    for hi, (h_env, h_arch) in enumerate(active):
                        tm = evaluate_population_mps(all_elites, h_env, size=size, device=dev, eval_seed=gen % 3)
                        total_agent_evals += len(all_elites)
                        prev_best = h_arch.best_fitness
                        for gi, g in enumerate(all_elites):
                            if gi == hi:
                                continue
                            if h_arch.try_admit(
                                g,
                                float(tm["fitness"][gi]),
                                float(tm["bd_retention"][gi]),
                                float(tm["bd_agility"][gi]),
                                float(tm["bd_consolidation"][gi]),
                                is_crossover=False,
                            ) and float(tm["fitness"][gi]) > prev_best + 0.01:
                                n_transfers += 1
                                prev_best = float(tm["fitness"][gi])

        # Pick strongest generalist across the top-2 hardest frontier environments.
        cand_elites = list({(a.best_genome or GEN0_NAIVE_GENOME) for _, a in active})
        hardest_envs = [p[0] for p in sorted(active, key=lambda p: env_difficulty(p[0]), reverse=True)[:2]]
        score_mat = np.stack(
            [evaluate_population_mps(cand_elites, he, size=size, device=dev, eval_seed=0)["fitness"] for he in hardest_envs]
        )
        chosen = cand_elites[int(np.argmax(np.mean(score_mat, axis=0)))]
        niches_total = int(sum(len(a.niches) for _, a in active))
    else:
        raise ValueError(f"Unknown arm {arm_name!r}")

    _sync(dev)
    ood = _evaluate_genome_scalar(chosen, ood_env, size=size, device=dev, eval_seeds=(0, 1, 2))
    e0_ret = _evaluate_genome_scalar(chosen, SEED_ENV_E0, size=size, device=dev, eval_seeds=(0, 1))["fitness"]
    hist_scores = [
        _evaluate_genome_scalar(chosen, e, size=size, device=dev, eval_seeds=(0,))["fitness"]
        for e in all_born_envs
    ]
    return {
        "arm": arm_name,
        "seed": seed,
        "envs_born": len(all_born_envs),
        "max_difficulty": max(env_difficulty(e) for e in all_born_envs),
        "born_env_ids": [e.env_id for e in all_born_envs],
        "born_env_difficulties": [env_difficulty(e) for e in all_born_envs],
        "n_transfers": n_transfers,
        "niches_total": niches_total,
        "total_agent_evals": total_agent_evals,
        "ood_fitness": ood["fitness"],
        "ood_recall": ood["mean_recall"],
        "ood_switch": ood["switch_score"],
        "e0_retention": e0_ret,
        "hist_retention": round(float(np.mean(hist_scores)), 4),
        "best_genome": chosen.to_dict(),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_mps_poet_benchmark(
    seeds: Sequence[int] = (0, 1, 2),
    *,
    batch_size: int = 64,
    size: int = 64,
    n_gens: int = 24,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    dev = default_device() if device is None else torch.device(device)
    arms = (
        "mps_poet_qd_coevolve",
        "mps_qd_direct_extreme",
        "mps_qd_static_e0",
        "frozen_default_baseline",
    )
    results: Dict[str, Dict[str, object]] = {}
    for arm in arms:
        per_seed = [
            run_mps_poet_arm(arm, seed=int(s), batch_size=batch_size, size=size, n_gens=n_gens, device=dev)
            for s in seeds
        ]
        keys = (
            "envs_born",
            "max_difficulty",
            "n_transfers",
            "niches_total",
            "total_agent_evals",
            "ood_fitness",
            "ood_recall",
            "ood_switch",
            "e0_retention",
            "hist_retention",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in keys}
        results[arm] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm:24s}] envs={mean_m['envs_born']:4.1f} diff={mean_m['max_difficulty']:.3f} "
            f"xfer={mean_m['n_transfers']:4.1f} | OOD={mean_m['ood_fitness']:.3f} "
            f"(rec={mean_m['ood_recall']:.3f} sw={mean_m['ood_switch']:.3f}) | "
            f"E0_ret={mean_m['e0_retention']:.3f} hist={mean_m['hist_retention']:.3f} "
            f"({mean_m['elapsed_sec']:.2f}s)",
            flush=True,
        )
    return results


def run_full_mps_qd_poet_benchmark() -> Dict[str, object]:
    t0 = time.perf_counter()
    dev = default_device()
    print(f"=== MPS Batched QD + POET Co-Evolution | device={dev.type} PyTorch={torch.__version__} ===", flush=True)
    parity = check_heterogeneous_mps_parity_and_speedup(batch_size=64, size=64, device=dev)
    print(
        f"[Parity & Speedup B=64 N=64] state_diff={parity['max_state_diff']:.2e} "
        f"fit_mae={parity['fitness_mae']:.2e} | {dev.type}={parity['mps_sec']:.3f}s "
        f"vs CPU={parity['cpu_sec']:.3f}s -> speedup={parity['speedup']:.2f}x",
        flush=True,
    )
    qd_runs = [run_mps_qd_vs_greedy(seed=s, batch_size=64, size=64, n_gens=24, device=dev) for s in (0, 1, 2)]
    q_list = [r["qd"] for r in qd_runs]
    g_list = [r["greedy"] for r in qd_runs]
    assert all(isinstance(q, dict) and isinstance(g, dict) for q, g in zip(q_list, g_list))
    qd_summary = {
        "seeds": [0, 1, 2],
        "n_gens": 24,
        "qd_mean": {
            "niches_filled": round(float(np.mean([float(q["niches_filled"]) for q in q_list])), 4),  # type: ignore[index]
            "qd_score": round(float(np.mean([float(q["qd_score"]) for q in q_list])), 4),  # type: ignore[index]
            "crossover_admissions": round(float(np.mean([float(q["crossover_admissions"]) for q in q_list])), 4),  # type: ignore[index]
            "ood_fitness": round(float(np.mean([float(q["ood_fitness"]) for q in q_list])), 4),  # type: ignore[index]
        },
        "greedy_mean": {
            "niches_filled": round(float(np.mean([float(g["niches_filled"]) for g in g_list])), 4),  # type: ignore[index]
            "qd_score": round(float(np.mean([float(g["qd_score"]) for g in g_list])), 4),  # type: ignore[index]
            "crossover_admissions": round(float(np.mean([float(g["crossover_admissions"]) for g in g_list])), 4),  # type: ignore[index]
            "ood_fitness": round(float(np.mean([float(g["ood_fitness"]) for g in g_list])), 4),  # type: ignore[index]
        },
        "per_seed": qd_runs,
    }
    qm = qd_summary["qd_mean"]
    gm = qd_summary["greedy_mean"]
    print(
        f"[QD vs Greedy 3-seed B=64 N=64 n_gens=24] "
        f"QD niches={qm['niches_filled']:.1f}/18 qd_score={qm['qd_score']:.3f} xover={qm['crossover_admissions']:.1f} OOD={qm['ood_fitness']:.3f} | "
        f"Greedy niches={gm['niches_filled']:.1f}/18 qd_score={gm['qd_score']:.3f} OOD={gm['ood_fitness']:.3f}",
        flush=True,
    )
    qd_cmp = qd_summary
    poet = run_mps_poet_benchmark(seeds=(0, 1, 2), batch_size=64, size=64, n_gens=20, device=dev)
    payload: Dict[str, object] = {
        "device": dev.type,
        "torch_version": torch.__version__,
        "parity_and_speedup": parity,
        "qd_vs_greedy": qd_cmp,
        "poet_3seed": poet,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({payload['elapsed_sec']}s)", flush=True)
    return payload


def run_mps_n128_b128_challenge(
    seeds: Sequence[int] = (0, 1),
    *,
    batch_size: int = 128,
    size: int = 128,
    n_gens: int = 16,
    device: Optional[torch.device | str] = None,
) -> Dict[str, object]:
    """High-capacity `N=128, B=128` (2,097,152 plastic synapses/batch) MPS GPU vs CPU & POET+QD."""
    t0 = time.perf_counter()
    dev = default_device() if device is None else torch.device(device)
    print(
        f"=== MPS High-Capacity Challenge N={size} B={batch_size} "
        f"({batch_size * size * size:,} synapses/batch) | device={dev.type} PyTorch={torch.__version__} ===",
        flush=True,
    )
    parity = check_heterogeneous_mps_parity_and_speedup(
        batch_size=batch_size,
        size=size,
        device=dev,
        env=DIRECT_HARD_ENV_N128,
    )
    print(
        f"[Parity & Speedup B={batch_size} N={size}] state_diff={parity['max_state_diff']:.2e} "
        f"fit_mae={parity['fitness_mae']:.2e} | {dev.type}={parity['mps_sec']:.3f}s "
        f"vs CPU={parity['cpu_sec']:.3f}s -> speedup={parity['speedup']:.2f}x",
        flush=True,
    )
    arms = (
        "mps_poet_qd_coevolve",
        "mps_qd_direct_extreme",
        "mps_qd_static_e0",
        "frozen_default_baseline",
    )
    results: Dict[str, Dict[str, object]] = {}
    for arm in arms:
        per_seed = [
            run_mps_poet_arm(
                arm,
                seed=int(s),
                batch_size=batch_size,
                size=size,
                n_gens=n_gens,
                device=dev,
                direct_env=DIRECT_HARD_ENV_N128,
                ood_env=EXTREME_OOD_ENV_N128,
                max_patterns=5,
                max_switches=5,
            )
            for s in seeds
        ]
        keys = (
            "envs_born",
            "max_difficulty",
            "n_transfers",
            "niches_total",
            "total_agent_evals",
            "ood_fitness",
            "ood_recall",
            "ood_switch",
            "e0_retention",
            "hist_retention",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in keys}
        results[arm] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm:24s}] envs={mean_m['envs_born']:4.1f} diff={mean_m['max_difficulty']:.3f} "
            f"xfer={mean_m['n_transfers']:4.1f} | OOD={mean_m['ood_fitness']:.3f} "
            f"(rec={mean_m['ood_recall']:.3f} sw={mean_m['ood_switch']:.3f}) | "
            f"E0_ret={mean_m['e0_retention']:.3f} hist={mean_m['hist_retention']:.3f} "
            f"({mean_m['elapsed_sec']:.2f}s)",
            flush=True,
        )
    payload: Dict[str, object] = {
        "device": dev.type,
        "torch_version": torch.__version__,
        "batch_size": int(batch_size),
        "size": int(size),
        "total_synapses_per_batch": int(batch_size * size * size),
        "n_gens": int(n_gens),
        "seeds": list(seeds),
        "direct_env": DIRECT_HARD_ENV_N128.to_dict(),
        "ood_env": EXTREME_OOD_ENV_N128.to_dict(),
        "parity_and_speedup": parity,
        "poet_n128_b128": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUTPUT_N128.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT_N128} ({payload['elapsed_sec']}s)", flush=True)
    return payload


if __name__ == "__main__":
    import sys

    if "--scale128" in sys.argv:
        run_mps_n128_b128_challenge()
    else:
        run_full_mps_qd_poet_benchmark()
