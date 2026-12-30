"""Purely local, continuous-time Living Attractor Field prototype.

No task labels, clocks, phase switches, replay buffers, or backpropagation.
Past experiences are carved as self-sustaining symmetric attractors via the
strictly local, naturally symmetric error-orthogonal update (e_i * e_j) and
mass-conserving fast-to-slow synaptic consolidation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from fieldmind.heterogeneity import Traits

Vector = NDArray[np.float64]
Matrix = NDArray[np.float64]

VALID_MODES = (
    "living",               # v1 linear f->s cascade + surprise-gated idle leak
    "gated_cascade",        # 2-var nonlinear f-gated cascade: phi = u^2 / (u^2 + u0^2)
    "tag_capture",          # 3-var Synaptic Tagging & Capture: slow local tag c + quartic capture gate
    "adaptive_tag",         # Scale-invariant local dendritic RMS adaptive threshold theta_c(t) + tag_capture
    "single_layer_ee",      # Ablation: direct single-layer e_i*e_j into s (no cascade)
    "sym_delta_ex",         # Ablation: symmetric predictive delta 0.5*(e_i*x_j + x_i*e_j) + cascade
    "plain_hebb_attractor", # Fair-gain (hebb_gain=2.5) single-layer leaky Hebbian attractor
    "passive_hebb",         # Astra-style passive damped Hebbian network (no attractor)
    "frozen",               # Frozen living network after Early World (proves living is genuinely learning)
)


@dataclass(frozen=True)
class LivingParams:
    beta: float = 2.6
    g_adapt: float = 0.25
    tau_a: float = 6.0
    eta_f: float = 2.5
    eta_delta: float = 1.6
    tau_tr: float = 6.0
    lambda_idle: float = 0.04
    sigma_e: float = 0.25
    tau_hebb: float = 16.0
    hebb_gain: float = 2.5
    # Nonlinear f-gated cascade parameters (gated_cascade)
    u0_gated: float = 0.45
    tau_tr_gated: float = 3.0
    lambda_gated: float = 0.25
    # Synaptic Tagging & Capture parameters (tag_capture)
    eta_tag: float = 3.0
    tau_tr_tag: float = 2.0
    tau_tag: float = 3.5
    lambda_tag: float = 0.45
    c0_tag: float = 0.30
    tag_power: int = 4
    # Adaptive local capture threshold parameters (adaptive_tag)
    gamma_c: float = 0.95
    c_floor: float = 0.04
    tau_theta: float = 14.0
    theta_init: float = 0.15
    # Contradiction-gated local adaptation release (q_i)
    k_adapt_rel: float = 0.0
    tau_q: float = 1.0
    q0_rel: float = 0.40
    rel_hill: bool = True
    # Passive damped baseline parameters (matching collective.py style)
    passive_self_gain: float = 1.4
    passive_coupling: float = 1.0
    passive_adaptation: float = 1.15
    passive_tau_a: float = 4.0
    passive_edge_gain: float = 2.4

    def __post_init__(self) -> None:
        for k, v in vars(self).items():
            if isinstance(v, bool):
                continue
            if not math.isfinite(v):
                raise ValueError(f"Parameter {k} must be finite")
        if (
            min(
                self.tau_a,
                self.tau_tr,
                self.tau_hebb,
                self.sigma_e,
                self.passive_tau_a,
                self.u0_gated,
                self.tau_tr_gated,
                self.tau_tr_tag,
                self.tau_tag,
                self.c0_tag,
                self.c_floor,
                self.tau_theta,
                self.tau_q,
                self.q0_rel,
            )
            <= 0
        ):
            raise ValueError("Time scales and gate scales must be positive")
        if (
            min(
                self.beta,
                self.eta_f,
                self.eta_delta,
                self.lambda_idle,
                self.hebb_gain,
                self.lambda_gated,
                self.eta_tag,
                self.lambda_tag,
                self.gamma_c,
                self.theta_init,
                self.k_adapt_rel,
            )
            < 0
        ):
            raise ValueError("Gain and rate parameters must be non-negative")
        if self.tag_power < 1:
            raise ValueError("tag_power must be >= 1")


@dataclass(frozen=True)
class LivingState:
    x: Vector   # instantaneous activity (N,)
    a: Vector   # local adaptation trace (N,)
    f: Matrix   # fast plastic synaptic weights (N, N)
    s: Matrix   # slow consolidated synaptic skeleton (N, N)
    c: Matrix | None = None      # optional slow synaptic tag (N, N) for tag_capture / adaptive_tag
    q: Vector | None = None      # optional local mismatch tension (N,) for contradiction release
    theta_c: Vector | None = None  # optional dendritic RMS adaptive capture threshold (N,) for adaptive_tag


@dataclass(frozen=True)
class LivingField:
    w_base: Matrix
    mask: Matrix
    deg: Vector
    traits: Traits
    params: LivingParams = LivingParams()
    mode: str = "living"
    _d_sym: Matrix = field(init=False, repr=False, compare=False)
    _p_sym: Matrix = field(init=False, repr=False, compare=False)
    _p_sym_mask: Matrix = field(init=False, repr=False, compare=False)
    _mask_over_d_sym: Matrix = field(init=False, repr=False, compare=False)
    _inv_response: Vector = field(init=False, repr=False, compare=False)
    _inv_tau_a_rec: Vector = field(init=False, repr=False, compare=False)
    _inv_pass_tau_a_rec: Vector = field(init=False, repr=False, compare=False)
    _inv_deg: Vector = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {VALID_MODES}")
        n = self.w_base.shape[0]
        if self.w_base.shape != (n, n) or self.mask.shape != (n, n):
            raise ValueError("w_base and mask must be square matrices of identical shape")
        if self.deg.shape != (n,) or (self.deg <= 0).any():
            raise ValueError("deg must be a positive vector of length N")
        if np.any(np.diag(self.mask) != 0):
            raise ValueError("mask must have zero diagonal")
        for k, v in vars(self.traits).items():
            if v.shape != (n,) or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError(f"Invalid trait {k}")
        d_sym = np.sqrt(np.outer(self.deg, self.deg))
        p_sym = 0.5 * (self.traits.plasticity[:, None] + self.traits.plasticity[None, :])
        object.__setattr__(self, "_d_sym", d_sym)
        object.__setattr__(self, "_p_sym", p_sym)
        object.__setattr__(self, "_p_sym_mask", p_sym * self.mask)
        object.__setattr__(self, "_mask_over_d_sym", self.mask / d_sym)
        object.__setattr__(self, "_inv_response", 1.0 / self.traits.response)
        object.__setattr__(self, "_inv_tau_a_rec", 1.0 / (self.params.tau_a * self.traits.recovery))
        object.__setattr__(self, "_inv_pass_tau_a_rec", 1.0 / (self.params.passive_tau_a * self.traits.recovery))
        object.__setattr__(self, "_inv_deg", 1.0 / self.deg)

    @classmethod
    def random(
        cls,
        seed: int,
        size: int = 32,
        *,
        mode: str = "living",
        spectral_radius: float = 0.25,
        density: float = 1.0,
        trait_width: float = 0.4,
        params: LivingParams = LivingParams(),
    ) -> tuple[LivingField, LivingState]:
        """Create a paired heterogeneous zero-diagonal random scaffold and blank state."""
        if size < 2 or not 0 < density <= 1 or spectral_radius < 0:
            raise ValueError("Invalid size, density, or spectral_radius")
        rng = np.random.default_rng(seed)
        if density >= 1.0:
            mask = 1.0 - np.eye(size, dtype=np.float64)
        else:
            upper = np.triu(rng.random((size, size)) < density, 1)
            mask = (upper | upper.T).astype(np.float64)
        isolated = np.flatnonzero(mask.sum(axis=1) == 0)
        for i in isolated:
            j = (i + 1) % size
            mask[i, j] = 1.0
            mask[j, i] = 1.0

        raw = rng.normal(size=(size, size))
        sym = 0.5 * (raw + raw.T) * mask
        eigvals = np.linalg.eigvalsh(sym)
        rho = float(np.max(np.abs(eigvals)))
        if rho > 1e-12:
            w_base = sym * (spectral_radius / rho)
        else:
            w_base = np.zeros_like(sym)
        np.fill_diagonal(w_base, 0.0)

        deg = np.maximum(mask.sum(axis=1), 1.0)
        traits = Traits.draw(size, seed + 200000, width=trait_width)
        field = cls(w_base=w_base, mask=mask, deg=deg, traits=traits, params=params, mode=mode)
        blank = LivingState(
            x=np.zeros(size, dtype=np.float64),
            a=np.zeros(size, dtype=np.float64),
            f=np.zeros((size, size), dtype=np.float64),
            s=np.zeros((size, size), dtype=np.float64),
            c=np.zeros((size, size), dtype=np.float64) if mode in ("tag_capture", "adaptive_tag") else None,
            q=np.zeros(size, dtype=np.float64) if params.k_adapt_rel > 0.0 else None,
            theta_c=np.full(size, params.theta_init, dtype=np.float64) if mode == "adaptive_tag" else None,
        )
        return field, blank

    def with_mode(self, mode: str) -> LivingField:
        return LivingField(
            w_base=self.w_base,
            mask=self.mask,
            deg=self.deg,
            traits=self.traits,
            params=self.params,
            mode=mode,
        )

    def _edge_helpers(self) -> tuple[Matrix, Matrix]:
        return self._d_sym, self._p_sym

    @staticmethod
    def _tag_pow(arr: Matrix, power: int) -> Matrix:
        if power == 4:
            a2 = arr * arr
            return a2 * a2
        if power == 2:
            return arr * arr
        return np.abs(arr) ** power

    def _rate_frozen_vec(
        self,
        x: Vector,
        a: Vector,
        q: Vector | None,
        w_eff: Matrix,
        drive: Vector,
    ) -> tuple[Vector, Vector, Vector | None]:
        p = self.params
        if self.mode == "passive_hebb":
            recur = w_eff @ x
            field_in = (
                p.passive_self_gain * x
                + p.passive_coupling * recur
                - p.passive_adaptation * a
                + drive
            )
            dx = (np.tanh(field_in) - x) * self._inv_response
            da = (x - a) * self._inv_pass_tau_a_rec
            return dx, da, None

        if self.mode == "plain_hebb_attractor":
            h = w_eff @ x
            dx = (np.tanh(p.beta * (h + drive) - p.g_adapt * a) - x) * self._inv_response
            da = (x - a) * self._inv_tau_a_rec
            return dx, da, None

        h = w_eff @ x
        e = x - h
        if p.k_adapt_rel > 0.0:
            q_cur = np.zeros_like(x) if q is None else q
            dq: Vector | None = (e * e - q_cur) / p.tau_q
            if p.rel_hill:
                q2 = q_cur * q_cur
                gate = q2 / (q2 + p.q0_rel * p.q0_rel)
            else:
                gate = q_cur
            g_eff = p.g_adapt + p.k_adapt_rel * gate
        else:
            dq = np.zeros_like(x) if q is not None else None
            g_eff = p.g_adapt

        dx = (np.tanh(p.beta * (h + drive) - g_eff * a) - x) * self._inv_response
        da = (x - a) * self._inv_tau_a_rec
        return dx, da, dq

    def effective_weights(self, state: LivingState) -> Matrix:
        if self.mode == "passive_hebb":
            return self.w_base + self.params.passive_edge_gain * state.f
        if self.mode == "plain_hebb_attractor":
            return self.w_base + self.params.hebb_gain * state.f
        return self.w_base + state.s + state.f

    def prediction_error(self, state: LivingState) -> Vector:
        h = self.effective_weights(state) @ state.x
        return state.x - h

    def rate(self, state: LivingState, drive: Vector, *, learn: bool = True) -> LivingState:
        p = self.params
        x, a, f, s = state.x, state.a, state.f, state.s
        active_learn = learn and (self.mode != "frozen")
        d_sym = self._d_sym
        p_sym_mask = self._p_sym_mask
        mask_over_d_sym = self._mask_over_d_sym

        if self.mode == "passive_hebb":
            recur = (self.w_base @ x) + p.passive_edge_gain * (f @ x)
            field_in = (
                p.passive_self_gain * x
                + p.passive_coupling * recur
                - p.passive_adaptation * a
                + drive
            )
            dx = (np.tanh(field_in) - x) * self._inv_response
            da = (x - a) * self._inv_pass_tau_a_rec
            if active_learn:
                target = mask_over_d_sym * np.outer(x, x)
                df = p_sym_mask * ((target - f) / p.tau_hebb)
            else:
                df = np.zeros_like(f)
            ds = np.zeros_like(s)
            return LivingState(dx, da, df, ds)

        if self.mode == "plain_hebb_attractor":
            h = (self.w_base @ x) + p.hebb_gain * (f @ x)
            dx = (np.tanh(p.beta * (h + drive) - p.g_adapt * a) - x) * self._inv_response
            da = (x - a) * self._inv_tau_a_rec
            if active_learn:
                target = mask_over_d_sym * np.outer(x, x)
                df = p_sym_mask * ((target - f) / p.tau_hebb)
            else:
                df = np.zeros_like(f)
            ds = np.zeros_like(s)
            return LivingState(dx, da, df, ds)

        # living / gated_cascade / tag_capture / single_layer_ee / sym_delta_ex / frozen
        h = (self.w_base @ x) + (s @ x) + (f @ x)
        e = x - h
        if p.k_adapt_rel > 0.0:
            q_cur = np.zeros_like(x) if state.q is None else state.q
            dq: Vector | None = (e * e - q_cur) / p.tau_q
            if p.rel_hill:
                q2 = q_cur * q_cur
                gate = q2 / (q2 + p.q0_rel * p.q0_rel)
            else:
                gate = q_cur
            g_eff = p.g_adapt + p.k_adapt_rel * gate
        else:
            dq = np.zeros_like(x) if state.q is not None else None
            g_eff = p.g_adapt

        dx = (np.tanh(p.beta * (h + drive) - g_eff * a) - x) * self._inv_response
        da = (x - a) * self._inv_tau_a_rec

        if not active_learn:
            dc_zero = np.zeros_like(f) if state.c is not None else None
            dth_zero = np.zeros_like(x) if state.theta_c is not None else None
            return LivingState(dx, da, np.zeros_like(f), np.zeros_like(s), dc_zero, dq, dth_zero)

        if self.mode == "single_layer_ee":
            write = (p.eta_f * mask_over_d_sym) * np.outer(e, e)
            df = np.zeros_like(f)
            ds = p_sym_mask * write
            return LivingState(dx, da, df, ds, None, dq)

        if self.mode == "gated_cascade":
            write = (p.eta_f * mask_over_d_sym) * np.outer(e, e)
            u = d_sym * f
            u2 = u * u
            phi = u2 / (u2 + p.u0_gated * p.u0_gated)
            transfer = (phi / p.tau_tr_gated) * f
            leak = p.lambda_gated * (1.0 - phi) * f
            df = p_sym_mask * (write - transfer - leak)
            ds = p_sym_mask * transfer
            return LivingState(dx, da, df, ds, None, dq)

        if self.mode == "tag_capture":
            write = (p.eta_tag * mask_over_d_sym) * np.outer(e, e)
            c_cur = np.zeros_like(f) if state.c is None else state.c
            dc = ((d_sym * f - c_cur) / p.tau_tag) * self.mask
            cp = self._tag_pow(c_cur, p.tag_power)
            phi = cp / (cp + p.c0_tag ** p.tag_power)
            transfer = (phi / p.tau_tr_tag) * f
            leak = p.lambda_tag * (1.0 - phi) * f
            df = p_sym_mask * (write - transfer - leak)
            ds = p_sym_mask * transfer
            return LivingState(dx, da, df, ds, dc, dq)

        if self.mode == "adaptive_tag":
            u = d_sym * f
            u_rms = np.sqrt(np.sum((u * u) * self.mask, axis=1) * self._inv_deg + 1e-12)
            th_cur = np.full_like(x, p.theta_init) if state.theta_c is None else state.theta_c
            dth = (u_rms - th_cur) / p.tau_theta
            th_sym = 0.5 * (th_cur[:, None] + th_cur[None, :])
            c0_loc = p.gamma_c * th_sym + p.c_floor
            c_cur = np.zeros_like(f) if state.c is None else state.c
            dc = ((u - c_cur) / p.tau_tag) * self.mask
            cp = self._tag_pow(c_cur, p.tag_power)
            c0p = self._tag_pow(c0_loc, p.tag_power)
            phi = cp / (cp + c0p)
            write = (p.eta_tag * mask_over_d_sym) * np.outer(e, e)
            transfer = (phi / p.tau_tr_tag) * f
            leak = p.lambda_tag * (1.0 - phi) * f
            df = p_sym_mask * (write - transfer - leak)
            ds = p_sym_mask * transfer
            return LivingState(dx, da, df, ds, dc, dq, dth)

        e2 = e * e
        r = e2 / (e2 + p.sigma_e * p.sigma_e)
        r_sym = 0.5 * (r[:, None] + r[None, :])

        if self.mode == "sym_delta_ex":
            write = (0.5 * p.eta_delta * mask_over_d_sym) * (np.outer(e, x) + np.outer(x, e))
        else:
            # living: pure local symmetric error-orthogonal update e_i * e_j
            write = (p.eta_f * mask_over_d_sym) * np.outer(e, e)

        transfer = f / p.tau_tr
        idle_leak = p.lambda_idle * (1.0 - r_sym) * f
        df = p_sym_mask * (write - transfer - idle_leak)
        ds = p_sym_mask * transfer
        return LivingState(dx, da, df, ds, None, dq)

    def advance(
        self,
        start: LivingState,
        duration: float,
        *,
        dt: float,
        drive: Vector | None = None,
        learn: bool = True,
        record_trace: bool = False,
    ) -> tuple[LivingState, Vector, Vector]:
        """Explicit midpoint (RK2) integration. Returns (end_state, x_traj, err_rms_traj)."""
        if not (math.isfinite(dt) and math.isfinite(duration) and dt > 0 and duration >= 0):
            raise ValueError("Positive finite dt and non-negative finite duration required")
        n = self.w_base.shape[0]
        if drive is None:
            drive = np.zeros(n, dtype=np.float64)
        if drive.shape != (n,) or not np.isfinite(drive).all():
            raise ValueError("drive must be a finite vector of length N")
        if duration == 0.0:
            e0 = float(np.sqrt(np.mean(self.prediction_error(start) ** 2)))
            return start, start.x[None, :].copy(), np.array([e0], dtype=np.float64)

        steps = round(duration / dt)
        if steps < 1 or not math.isclose(steps * dt, duration, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"dt={dt} must evenly divide duration={duration}")

        s = start
        if record_trace:
            x_traj = np.empty((steps + 1, n), dtype=np.float64)
            err_traj = np.empty(steps + 1, dtype=np.float64)
            x_traj[0] = s.x
            err_traj[0] = float(np.sqrt(np.mean(self.prediction_error(s) ** 2)))
        else:
            x_traj = np.empty((0, n), dtype=np.float64)
            err_traj = np.empty(0, dtype=np.float64)

        half_dt = 0.5 * dt
        if not (learn and self.mode != "frozen"):
            if not (np.isfinite(start.f).all() and np.isfinite(start.s).all()):
                raise FloatingPointError(f"Divergent field in mode={self.mode!r}")
            if start.c is not None and not np.isfinite(start.c).all():
                raise FloatingPointError(f"Divergent field in mode={self.mode!r}")
            if start.theta_c is not None and not np.isfinite(start.theta_c).all():
                raise FloatingPointError(f"Divergent field in mode={self.mode!r}")
            w_eff = self.effective_weights(start)
            x = start.x
            a = start.a
            q = start.q
            for k in range(steps):
                dx1, da1, dq1 = self._rate_frozen_vec(x, a, q, w_eff, drive)
                xm = x + half_dt * dx1
                am = a + half_dt * da1
                qm = _opt_shift(q, dq1, half_dt)
                dx2, da2, dq2 = self._rate_frozen_vec(xm, am, qm, w_eff, drive)
                x = x + dt * dx2
                a = a + dt * da2
                q = _opt_shift(q, dq2, dt)
                if record_trace:
                    x_traj[k + 1] = x
                    err_k = x - w_eff @ x
                    err_traj[k + 1] = float(np.sqrt(np.mean(err_k * err_k)))
            if not (
                np.isfinite(x).all()
                and np.isfinite(a).all()
                and (q is None or np.isfinite(q).all())
            ):
                raise FloatingPointError(f"Divergent field in mode={self.mode!r}")
            return LivingState(x, a, start.f, start.s, start.c, q, start.theta_c), x_traj, err_traj

        for k in range(steps):
            k1 = self.rate(s, drive, learn=learn)
            mid = _shift(s, k1, half_dt)
            k2 = self.rate(mid, drive, learn=learn)
            s = _shift(s, k2, dt)
            if record_trace:
                x_traj[k + 1] = s.x
                err_traj[k + 1] = float(np.sqrt(np.mean(self.prediction_error(s) ** 2)))

        arrays = [s.x, s.a, s.f, s.s]
        if s.c is not None:
            arrays.append(s.c)
        if s.q is not None:
            arrays.append(s.q)
        if s.theta_c is not None:
            arrays.append(s.theta_c)
        if not all(np.isfinite(v).all() for v in arrays):
            raise FloatingPointError(f"Divergent field in mode={self.mode!r}")
        return s, x_traj, err_traj

    def run_episode(
        self,
        start: LivingState,
        drives: Sequence[Vector],
        durations: Sequence[float],
        *,
        dt: float,
        learn: bool = True,
    ) -> LivingState:
        """Integrate a piecewise-constant sequence of drives without mutating start."""
        if len(drives) != len(durations):
            raise ValueError("drives and durations must have equal length")
        s = start
        for d, dur in zip(drives, durations):
            if dur > 0:
                s, _, _ = self.advance(s, dur, dt=dt, drive=d, learn=learn, record_trace=False)
        return s

    def recall_probe(
        self,
        state: LivingState,
        pattern: Vector,
        *,
        cue_frac: float = 0.35,
        cue_amp: float = 1.2,
        cue_dur: float = 1.0,
        free_dur: float = 8.0,
        dt: float = 0.1,
        rng: np.random.Generator | None = None,
        live: bool = False,
        return_trace: bool = False,
    ) -> dict[str, object]:
        """Apply a partial cue to cue_frac of units, then remove input and observe free recall."""
        n = self.w_base.shape[0]
        if rng is None:
            rng = np.random.default_rng(0)
        n_cue = max(1, min(n - 1, int(round(n * cue_frac))))
        perm = rng.permutation(n)
        cue_idx = perm[:n_cue]
        uncued_idx = perm[n_cue:]

        cue_drive = np.zeros(n, dtype=np.float64)
        cue_drive[cue_idx] = cue_amp * pattern[cue_idx]

        init_x = state.x.copy() if live else np.zeros(n, dtype=np.float64)
        init_a = state.a.copy() if live else np.zeros(n, dtype=np.float64)
        if live:
            init_q: Vector | None = (
                state.q.copy()
                if state.q is not None
                else (np.zeros(n, dtype=np.float64) if self.params.k_adapt_rel > 0.0 else None)
            )
        else:
            init_q = (
                np.zeros(n, dtype=np.float64)
                if (state.q is not None or self.params.k_adapt_rel > 0.0)
                else None
            )
        probe_state = LivingState(
            init_x,
            init_a,
            state.f.copy(),
            state.s.copy(),
            state.c.copy() if state.c is not None else None,
            init_q,
            state.theta_c.copy() if state.theta_c is not None else None,
        )

        after_cue, x_cue, _ = self.advance(
            probe_state, cue_dur, dt=dt, drive=cue_drive, learn=False, record_trace=return_trace
        )
        after_free, x_free, _ = self.advance(
            after_cue, free_dur, dt=dt, drive=None, learn=False, record_trace=return_trace
        )

        x_end = after_free.x
        alive_norm = float(np.sqrt(np.mean(x_end * x_end)))
        full_cos = _cosine(x_end, pattern)
        uncued_cos = _cosine(x_end[uncued_idx], pattern[uncued_idx])
        uncued_sign_acc = float(
            np.mean(np.sign(x_end[uncued_idx]) == np.sign(pattern[uncued_idx]))
        )

        result: dict[str, object] = {
            "alive_norm": alive_norm,
            "full_cos": full_cos,
            "uncued_cos": uncued_cos,
            "uncued_sign_acc": uncued_sign_acc,
            "x_end": x_end,
            "cue_idx": cue_idx,
            "uncued_idx": uncued_idx,
        }
        if return_trace:
            x_all = np.vstack((x_cue, x_free[1:]))
            t_all = np.arange(len(x_all), dtype=np.float64) * dt
            result["t"] = t_all
            result["x_traj"] = x_all
            result["full_cos_traj"] = np.array([_cosine(xt, pattern) for xt in x_all])
            result["uncued_cos_traj"] = np.array(
                [_cosine(xt[uncued_idx], pattern[uncued_idx]) for xt in x_all]
            )
            result["alive_norm_traj"] = np.sqrt(np.mean(x_all * x_all, axis=1))
        return result


def _opt_shift(arr: NDArray[np.float64] | None, darr: NDArray[np.float64] | None, h: float) -> NDArray[np.float64] | None:
    if arr is None and darr is None:
        return None
    if arr is None:
        assert darr is not None
        return h * darr
    if darr is None:
        return arr
    return arr + h * darr


def _shift(state: LivingState, d: LivingState, h: float) -> LivingState:
    return LivingState(
        x=state.x + h * d.x,
        a=state.a + h * d.a,
        f=state.f + h * d.f,
        s=state.s + h * d.s,
        c=_opt_shift(state.c, d.c, h),
        q=_opt_shift(state.q, d.q, h),
        theta_c=_opt_shift(state.theta_c, d.theta_c, h),
    )


def _cosine(u: Vector, v: Vector) -> float:
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-12 or nv < 1e-12:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))


def cosine(u: Vector, v: Vector) -> float:
    return _cosine(u, v)


def sample_patterns(
    n_units: int,
    count: int,
    seed: int,
    *,
    max_abs_cos: float = 0.35,
    max_tries: int = 50000,
) -> NDArray[np.float64]:
    """Sample realistic bipolar patterns in {-1, +1}^N with bounded pairwise overlap."""
    rng = np.random.default_rng(seed)
    chosen: list[Vector] = []
    for _ in range(max_tries):
        cand = rng.choice((-1.0, 1.0), size=n_units)
        if all(abs(_cosine(cand, prev)) <= max_abs_cos for prev in chosen):
            chosen.append(cand)
            if len(chosen) == count:
                return np.stack(chosen, axis=0)
    raise RuntimeError(
        f"Failed to sample {count} patterns (n={n_units}, max_abs_cos={max_abs_cos}) in {max_tries} tries"
    )
