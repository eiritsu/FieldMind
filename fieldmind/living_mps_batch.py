"""Apple Silicon MPS batched large-population LivingField engine (strictly zero autograd).

Executes `B` independent living cortical fields (`mode in ("adaptive_tag", "living", "frozen")`)
and batched error-orthogonal plastic bridges simultaneously as `(B, N)` / `(B, N, N)` tensors
in `torch.float32` on Apple Silicon MPS (with graceful CPU fallback when MPS is unavailable).

Strictly ZERO PyTorch autograd (`with torch.no_grad():`, `requires_grad=False` everywhere),
ZERO backpropagation, ZERO optimizer, and ZERO task labels or replay buffers.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_mps_batch
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.living_attractor import LivingField, LivingParams, LivingState, sample_patterns

OUTPUT = Path(__file__).with_name("living_mps_batch_results.json")


def default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _tag_pow_t(arr: torch.Tensor, power: int) -> torch.Tensor:
    if power == 4:
        a2 = arr * arr
        return a2 * a2
    if power == 2:
        return arr * arr
    return torch.abs(arr) ** power


@dataclass
class BatchedLivingState:
    x: torch.Tensor
    a: torch.Tensor
    f: torch.Tensor
    s: torch.Tensor
    c: Optional[torch.Tensor] = None
    q: Optional[torch.Tensor] = None
    theta_c: Optional[torch.Tensor] = None

    def all_no_grad(self) -> bool:
        for t in (self.x, self.a, self.f, self.s, self.c, self.q, self.theta_c):
            if t is not None and t.requires_grad:
                return False
        return True

    def clone(self) -> "BatchedLivingState":
        return BatchedLivingState(
            x=self.x.clone(),
            a=self.a.clone(),
            f=self.f.clone(),
            s=self.s.clone(),
            c=None if self.c is None else self.c.clone(),
            q=None if self.q is None else self.q.clone(),
            theta_c=None if self.theta_c is None else self.theta_c.clone(),
        )


class BatchedLivingField:
    """Vectorized `(B, N, N)` continuous-time `LivingField` on MPS/CPU with zero autograd."""

    def __init__(
        self,
        *,
        w_base: torch.Tensor,
        mask: torch.Tensor,
        deg: torch.Tensor,
        response: torch.Tensor,
        recovery: torch.Tensor,
        plasticity: torch.Tensor,
        params: LivingParams,
        mode: str = "adaptive_tag",
    ) -> None:
        if mode not in ("adaptive_tag", "living", "frozen"):
            raise ValueError(f"Unsupported batched mode {mode!r}")
        self.device = w_base.device
        self.dtype = w_base.dtype
        self.batch_size = int(w_base.shape[0])
        self.size = int(w_base.shape[1])
        self.params = params
        self.mode = mode

        with torch.no_grad():
            self.w_base = w_base.detach()
            self.mask = mask.detach()
            self.deg = deg.detach()
            self.response = response.detach()
            self.recovery = recovery.detach()
            self.plasticity = plasticity.detach()
            self.d_sym = torch.sqrt(self.deg.unsqueeze(2) * self.deg.unsqueeze(1))
            self.p_sym = 0.5 * (self.plasticity.unsqueeze(2) + self.plasticity.unsqueeze(1))
            self.p_sym_mask = self.p_sym * self.mask
            self.mask_over_d_sym = self.mask / self.d_sym
            self.inv_response = 1.0 / self.response
            self.inv_tau_a_rec = 1.0 / (float(params.tau_a) * self.recovery)
            self.inv_deg = 1.0 / self.deg

    @classmethod
    def from_cpu_fields(
        cls,
        fields: Sequence[LivingField],
        device: Optional[torch.device | str] = None,
    ) -> "BatchedLivingField":
        if not fields:
            raise ValueError("fields must be non-empty")
        dev = default_device() if device is None else torch.device(device)
        ref = fields[0]
        with torch.no_grad():
            w_base = torch.tensor(np.stack([f.w_base for f in fields]), dtype=torch.float32, device=dev)
            mask = torch.tensor(np.stack([f.mask for f in fields]), dtype=torch.float32, device=dev)
            deg = torch.tensor(np.stack([f.deg for f in fields]), dtype=torch.float32, device=dev)
            resp = torch.tensor(np.stack([f.traits.response for f in fields]), dtype=torch.float32, device=dev)
            rec = torch.tensor(np.stack([f.traits.recovery for f in fields]), dtype=torch.float32, device=dev)
            plast = torch.tensor(np.stack([f.traits.plasticity for f in fields]), dtype=torch.float32, device=dev)
        return cls(
            w_base=w_base,
            mask=mask,
            deg=deg,
            response=resp,
            recovery=rec,
            plasticity=plast,
            params=ref.params,
            mode=ref.mode,
        )

    @classmethod
    def from_cpu_states(
        cls,
        states: Sequence[LivingState],
        device: Optional[torch.device | str] = None,
    ) -> BatchedLivingState:
        dev = default_device() if device is None else torch.device(device)
        ref = states[0]
        with torch.no_grad():
            return BatchedLivingState(
                x=torch.tensor(np.stack([s.x for s in states]), dtype=torch.float32, device=dev),
                a=torch.tensor(np.stack([s.a for s in states]), dtype=torch.float32, device=dev),
                f=torch.tensor(np.stack([s.f for s in states]), dtype=torch.float32, device=dev),
                s=torch.tensor(np.stack([s.s for s in states]), dtype=torch.float32, device=dev),
                c=None if ref.c is None else torch.tensor(np.stack([s.c for s in states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
                q=None if ref.q is None else torch.tensor(np.stack([s.q for s in states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
                theta_c=None if ref.theta_c is None else torch.tensor(np.stack([s.theta_c for s in states]), dtype=torch.float32, device=dev),  # type: ignore[arg-type]
            )

    @classmethod
    def from_seeds(
        cls,
        seeds: Sequence[int],
        size: int = 64,
        *,
        mode: str = "adaptive_tag",
        params: LivingParams = ADAPTIVE_PARAMS,
        device: Optional[torch.device | str] = None,
    ) -> Tuple["BatchedLivingField", BatchedLivingState]:
        pairs = [LivingField.random(int(s), size=size, mode=mode, params=params) for s in seeds]
        bf = cls.from_cpu_fields([p[0] for p in pairs], device=device)
        bs = cls.from_cpu_states([p[1] for p in pairs], device=device)
        return bf, bs

    def _rate_frozen_vec(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        q: Optional[torch.Tensor],
        w_eff: torch.Tensor,
        drive: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        p = self.params
        h = torch.bmm(w_eff, x.unsqueeze(-1)).squeeze(-1)
        e = x - h
        if p.k_adapt_rel > 0.0:
            q_cur = torch.zeros_like(x) if q is None else q
            dq: Optional[torch.Tensor] = (e * e - q_cur) / float(p.tau_q)
            if p.rel_hill:
                q2 = q_cur * q_cur
                gate = q2 / (q2 + float(p.q0_rel * p.q0_rel))
            else:
                gate = q_cur
            g_eff = float(p.g_adapt) + float(p.k_adapt_rel) * gate
        else:
            dq = torch.zeros_like(x) if q is not None else None
            g_eff = float(p.g_adapt)  # type: ignore[assignment]
        dx = (torch.tanh(float(p.beta) * (h + drive) - g_eff * a) - x) * self.inv_response
        da = (x - a) * self.inv_tau_a_rec
        return dx, da, dq

    def _rate(
        self,
        state: BatchedLivingState,
        drive: torch.Tensor,
        *,
        learn: bool,
    ) -> BatchedLivingState:
        p = self.params
        x, a, f, s = state.x, state.a, state.f, state.s
        xu = x.unsqueeze(-1)
        h = (torch.bmm(self.w_base, xu) + torch.bmm(s, xu) + torch.bmm(f, xu)).squeeze(-1)
        e = x - h
        if p.k_adapt_rel > 0.0:
            q_cur = torch.zeros_like(x) if state.q is None else state.q
            dq: Optional[torch.Tensor] = (e * e - q_cur) / float(p.tau_q)
            if p.rel_hill:
                q2 = q_cur * q_cur
                gate = q2 / (q2 + float(p.q0_rel * p.q0_rel))
            else:
                gate = q_cur
            g_eff = float(p.g_adapt) + float(p.k_adapt_rel) * gate
        else:
            dq = torch.zeros_like(x) if state.q is not None else None
            g_eff = float(p.g_adapt)  # type: ignore[assignment]

        dx = (torch.tanh(float(p.beta) * (h + drive) - g_eff * a) - x) * self.inv_response
        da = (x - a) * self.inv_tau_a_rec

        if not (learn and self.mode != "frozen"):
            dc0 = None if state.c is None else torch.zeros_like(f)
            dth0 = None if state.theta_c is None else torch.zeros_like(x)
            return BatchedLivingState(dx, da, torch.zeros_like(f), torch.zeros_like(s), dc0, dq, dth0)

        ee = e.unsqueeze(2) * e.unsqueeze(1)
        if self.mode == "adaptive_tag":
            u = self.d_sym * f
            u_rms = torch.sqrt(torch.sum((u * u) * self.mask, dim=2) * self.inv_deg + 1e-12)
            th_cur = (
                torch.full_like(x, float(p.theta_init)) if state.theta_c is None else state.theta_c
            )
            dth = (u_rms - th_cur) / float(p.tau_theta)
            th_sym = 0.5 * (th_cur.unsqueeze(2) + th_cur.unsqueeze(1))
            c0_loc = float(p.gamma_c) * th_sym + float(p.c_floor)
            c_cur = torch.zeros_like(f) if state.c is None else state.c
            dc = ((u - c_cur) / float(p.tau_tag)) * self.mask
            cp = _tag_pow_t(c_cur, int(p.tag_power))
            c0p = _tag_pow_t(c0_loc, int(p.tag_power))
            phi = cp / (cp + c0p)
            write = (float(p.eta_tag) * self.mask_over_d_sym) * ee
            transfer = (phi / float(p.tau_tr_tag)) * f
            leak = float(p.lambda_tag) * (1.0 - phi) * f
            df = self.p_sym_mask * (write - transfer - leak)
            ds = self.p_sym_mask * transfer
            return BatchedLivingState(dx, da, df, ds, dc, dq, dth)

        e2 = e * e
        r = e2 / (e2 + float(p.sigma_e * p.sigma_e))
        r_sym = 0.5 * (r.unsqueeze(2) + r.unsqueeze(1))
        write = (float(p.eta_f) * self.mask_over_d_sym) * ee
        transfer = f / float(p.tau_tr)
        idle_leak = float(p.lambda_idle) * (1.0 - r_sym) * f
        df = self.p_sym_mask * (write - transfer - idle_leak)
        ds = self.p_sym_mask * transfer
        return BatchedLivingState(dx, da, df, ds, None, dq, None)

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
        if steps < 0:
            raise ValueError("duration must be non-negative")
        if steps == 0:
            return start.clone()
        half_dt = 0.5 * float(dt)
        fdt = float(dt)
        with torch.no_grad():
            drv = (
                torch.zeros((self.batch_size, self.size), dtype=self.dtype, device=self.device)
                if drive is None
                else drive.detach()
            )
            if not (learn and self.mode != "frozen"):
                w_eff = self.w_base + start.s + start.f
                x = start.x
                a = start.a
                q = start.q
                for _ in range(steps):
                    dx1, da1, dq1 = self._rate_frozen_vec(x, a, q, w_eff, drv)
                    xm = x + half_dt * dx1
                    am = a + half_dt * da1
                    qm = None if q is None else (q + half_dt * dq1)  # type: ignore[operator]
                    dx2, da2, dq2 = self._rate_frozen_vec(xm, am, qm, w_eff, drv)
                    x = x + fdt * dx2
                    a = a + fdt * da2
                    q = None if q is None else (q + fdt * dq2)  # type: ignore[operator]
                return BatchedLivingState(x, a, start.f, start.s, start.c, q, start.theta_c)

            st = start
            for _ in range(steps):
                k1 = self._rate(st, drv, learn=True)
                mid = BatchedLivingState(
                    x=st.x + half_dt * k1.x,
                    a=st.a + half_dt * k1.a,
                    f=st.f + half_dt * k1.f,
                    s=st.s + half_dt * k1.s,
                    c=None if st.c is None else st.c + half_dt * k1.c,  # type: ignore[operator]
                    q=None if st.q is None else st.q + half_dt * k1.q,  # type: ignore[operator]
                    theta_c=None if st.theta_c is None else st.theta_c + half_dt * k1.theta_c,  # type: ignore[operator]
                )
                k2 = self._rate(mid, drv, learn=True)
                st = BatchedLivingState(
                    x=st.x + fdt * k2.x,
                    a=st.a + fdt * k2.a,
                    f=st.f + fdt * k2.f,
                    s=st.s + fdt * k2.s,
                    c=None if st.c is None else st.c + fdt * k2.c,  # type: ignore[operator]
                    q=None if st.q is None else st.q + fdt * k2.q,  # type: ignore[operator]
                    theta_c=None if st.theta_c is None else st.theta_c + fdt * k2.theta_c,  # type: ignore[operator]
                )
            return st


class BatchedPlasticBridge:
    """Zero-autograd batched `(B, D, N)` error-orthogonal adaptive-tag plastic bridge."""

    def __init__(
        self,
        batch_size: int,
        d_out: int,
        n_in: int,
        *,
        theta_init: float = 0.25,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.d_out = int(d_out)
        self.n_in = int(n_in)
        self.device = default_device() if device is None else torch.device(device)
        with torch.no_grad():
            self.f = torch.zeros((batch_size, d_out, n_in), dtype=torch.float32, device=self.device)
            self.s = torch.zeros((batch_size, d_out, n_in), dtype=torch.float32, device=self.device)
            self.c = torch.zeros((batch_size, d_out, n_in), dtype=torch.float32, device=self.device)
            self.theta_c = torch.full((batch_size, d_out), float(theta_init), dtype=torch.float32, device=self.device)

    def effective(self) -> torch.Tensor:
        with torch.no_grad():
            return self.s + self.f

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.bmm(self.s + self.f, x.unsqueeze(-1)).squeeze(-1) / float(self.n_in)

    def step(
        self,
        pre: torch.Tensor,
        err: torch.Tensor,
        *,
        dt: float = 0.1,
        eta: float = 3.6,
        c_floor: float = 0.80,
        gamma_c: float = 0.90,
        tau_tag: float = 3.5,
        tau_tr: float = 2.0,
        lam: float = 0.45,
        tau_theta: float = 14.0,
    ) -> None:
        """Strictly local batched error-orthogonal update inside `torch.no_grad()`."""
        with torch.no_grad():
            fdt = float(dt)
            u = self.f
            u_rms = torch.sqrt(torch.mean(u * u, dim=2) + 1e-12)
            self.theta_c = self.theta_c + (fdt / float(tau_theta)) * (u_rms - self.theta_c)
            c0_loc = float(gamma_c) * self.theta_c.unsqueeze(2) + float(c_floor)
            self.c = self.c + (fdt / float(tau_tag)) * (u - self.c)
            c2 = self.c * self.c
            cp = c2 * c2
            c02 = c0_loc * c0_loc
            c0p = c02 * c02
            phi = cp / (cp + c0p)
            write = float(eta) * (err.unsqueeze(2) * pre.unsqueeze(1))
            transfer = (phi / float(tau_tr)) * u
            leak = float(lam) * (1.0 - phi) * u
            self.f = torch.clamp(u + fdt * (write - transfer - leak), -20.0, 20.0)
            self.s = torch.clamp(self.s + fdt * transfer, -20.0, 20.0)


def check_cpu_equivalence(device: Optional[torch.device | str] = None) -> Dict[str, float]:
    """Compare MPS/CPU float32 `BatchedLivingField` against CPU float64 `LivingField`."""
    rng = np.random.default_rng(123)
    b, n = 8, 32
    out: Dict[str, float] = {}
    for label, mode, learn in (
        ("adaptive_tag_learn", "adaptive_tag", True),
        ("adaptive_tag_frozen", "adaptive_tag", False),
        ("living_learn", "living", True),
    ):
        pairs = [LivingField.random(10 + i, size=n, mode=mode, params=ADAPTIVE_PARAMS) for i in range(b)]
        fields = [p[0] for p in pairs]
        states: List[LivingState] = []
        drives: List[NDArray[np.float64]] = []
        for fi, st in pairs:
            states.append(
                LivingState(
                    x=rng.normal(0, 0.3, n),
                    a=rng.normal(0, 0.1, n),
                    f=rng.normal(0, 0.04, (n, n)) * fi.mask,
                    s=rng.normal(0, 0.04, (n, n)) * fi.mask,
                    c=rng.normal(0, 0.04, (n, n)) * fi.mask if st.c is not None else None,
                    q=np.abs(rng.normal(0, 0.1, n)) if st.q is not None else None,
                    theta_c=np.full(n, 0.15) if st.theta_c is not None else None,
                )
            )
            drives.append(rng.normal(0, 0.8, n))
        cpu_end = [fi.advance(st, 1.0, dt=0.1, drive=dr, learn=learn)[0] for fi, st, dr in zip(fields, states, drives)]
        bf = BatchedLivingField.from_cpu_fields(fields, device=device)
        bs = BatchedLivingField.from_cpu_states(states, device=bf.device)
        drv_t = torch.tensor(np.stack(drives), dtype=torch.float32, device=bf.device)
        bs_end = bf.advance(bs, 1.0, dt=0.1, drive=drv_t, learn=learn)
        assert bs_end.all_no_grad()
        _sync(bf.device)
        mx = max(
            float(np.max(np.abs(np.stack([s.x for s in cpu_end]) - bs_end.x.cpu().numpy()))),
            float(np.max(np.abs(np.stack([s.f for s in cpu_end]) - bs_end.f.cpu().numpy()))),
            float(np.max(np.abs(np.stack([s.s for s in cpu_end]) - bs_end.s.cpu().numpy()))),
        )
        out[label] = float(mx)
    return out


def run_population_workload(
    batch_size: int,
    size: int,
    *,
    device: Optional[torch.device | str] = None,
    compare_cpu: bool = True,
) -> Dict[str, object]:
    """Run real continual learning + fake-shock storm + partial-cue free recall across `B` agents."""
    seeds = [2000 + i for i in range(batch_size)]
    bf, bs = BatchedLivingField.from_seeds(seeds, size=size, mode="adaptive_tag", params=ADAPTIVE_PARAMS, device=device)
    pats = np.stack([sample_patterns(size, 2, 5000 + i) for i in range(batch_size)])  # (B, 2, N)
    rng = np.random.default_rng(777)
    fakes = rng.choice((-1.0, 1.0), size=(batch_size, 12, size))
    cue_idx = np.arange(max(1, int(round(0.35 * size))))
    unc_idx = np.arange(cue_idx.size, size)

    with torch.no_grad():
        pats_t = torch.tensor(pats, dtype=torch.float32, device=bf.device)
        fakes_t = torch.tensor(fakes, dtype=torch.float32, device=bf.device)
        cue_t = torch.zeros((batch_size, size), dtype=torch.float32, device=bf.device)
        cue_t[:, cue_idx] = 1.2 * pats_t[:, 0, cue_idx]

        # Warmup kernel compilation once (excluded from timing).
        _ = bf.advance(bs, 0.2, dt=0.1, drive=1.2 * pats_t[:, 0], learn=True)
        _sync(bf.device)

        t0 = time.perf_counter()
        st = bs.clone()
        for pi in range(2):
            for _ in range(3):
                st = bf.advance(st, 0.6, dt=0.1, drive=1.2 * pats_t[:, pi], learn=True)
                st = bf.advance(st, 0.3, dt=0.1, drive=None, learn=True)
        for fi in range(12):
            st = bf.advance(st, 0.1, dt=0.1, drive=0.9 * fakes_t[:, fi], learn=True)
            st = bf.advance(st, 0.2, dt=0.1, drive=None, learn=True)
        # Partial-cue free recall of Pattern 0.
        probe = BatchedLivingState(
            x=torch.zeros_like(st.x),
            a=torch.zeros_like(st.a),
            f=st.f,
            s=st.s,
            c=st.c,
            q=torch.zeros_like(st.x),
            theta_c=st.theta_c,
        )
        probe = bf.advance(probe, 0.6, dt=0.1, drive=cue_t, learn=False)
        probe = bf.advance(probe, 2.4, dt=0.1, drive=None, learn=False)
        _sync(bf.device)
        mps_sec = time.perf_counter() - t0
        x_end = probe.x.cpu().numpy()
        assert probe.all_no_grad() and st.all_no_grad()

    u = x_end[:, unc_idx]
    v = pats[:, 0, unc_idx]
    mps_cos = float(np.mean(np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12)))

    result: Dict[str, object] = {
        "device": bf.device.type,
        "B": int(batch_size),
        "N": int(size),
        "mps_sec": round(mps_sec, 4),
        "mps_mean_uncued_cos": round(mps_cos, 4),
    }

    if compare_cpu:
        t1 = time.perf_counter()
        cpu_cos_list: List[float] = []
        for i, s_id in enumerate(seeds):
            cf, cs = LivingField.random(s_id, size=size, mode="adaptive_tag", params=ADAPTIVE_PARAMS)
            for pi in range(2):
                for _ in range(3):
                    cs, _, _ = cf.advance(cs, 0.6, dt=0.1, drive=1.2 * pats[i, pi], learn=True)
                    cs, _, _ = cf.advance(cs, 0.3, dt=0.1, drive=None, learn=True)
            for fi in range(12):
                cs, _, _ = cf.advance(cs, 0.1, dt=0.1, drive=0.9 * fakes[i, fi], learn=True)
                cs, _, _ = cf.advance(cs, 0.2, dt=0.1, drive=None, learn=True)
            c_drv = np.zeros(size, dtype=np.float64)
            c_drv[cue_idx] = 1.2 * pats[i, 0, cue_idx]
            cp = LivingState(
                x=np.zeros(size, dtype=np.float64),
                a=np.zeros(size, dtype=np.float64),
                f=cs.f,
                s=cs.s,
                c=cs.c,
                q=np.zeros(size, dtype=np.float64),
                theta_c=cs.theta_c,
            )
            cp, _, _ = cf.advance(cp, 0.6, dt=0.1, drive=c_drv, learn=False)
            cp, _, _ = cf.advance(cp, 2.4, dt=0.1, drive=None, learn=False)
            cu = cp.x[unc_idx]
            cv = pats[i, 0, unc_idx]
            cpu_cos_list.append(float(np.dot(cu, cv) / (np.linalg.norm(cu) * np.linalg.norm(cv) + 1e-12)))
        cpu_sec = time.perf_counter() - t1
        cpu_cos = float(np.mean(cpu_cos_list))
        result["cpu_sec"] = round(cpu_sec, 4)
        result["speedup"] = round(cpu_sec / max(mps_sec, 1e-6), 2)
        result["cpu_mean_uncued_cos"] = round(cpu_cos, 4)
        result["recall_diff"] = round(abs(mps_cos - cpu_cos), 4)
    return result


def run_mps_benchmark() -> Dict[str, object]:
    dev = default_device()
    eq = check_cpu_equivalence(dev)
    print(f"Device: {dev.type} | PyTorch {torch.__version__} | CPU float64 parity: {eq}", flush=True)
    rows: List[Dict[str, object]] = []
    for n in (64, 128):
        for b in (1, 16, 64, 128):
            row = run_population_workload(b, n, device=dev, compare_cpu=True)
            rows.append(row)
            print(
                f"  N={n:3d} B={b:3d} | {dev.type}={row['mps_sec']:6.3f}s "
                f"CPU={row['cpu_sec']:6.3f}s | speedup={row['speedup']:5.2f}x | "
                f"cos={row['mps_mean_uncued_cos']:.3f} (cpu={row['cpu_mean_uncued_cos']:.3f})",
                flush=True,
            )
    payload: Dict[str, object] = {
        "device": dev.type,
        "torch_version": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cpu_float64_equivalence": eq,
        "scaling_rows": rows,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT}", flush=True)
    return payload


if __name__ == "__main__":
    run_mps_benchmark()
