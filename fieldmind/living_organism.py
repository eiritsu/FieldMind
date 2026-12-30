"""First-Generation Closed-Loop Living Organism: zero reward, zero prompts, zero backprop.

Powered by `LivingField(mode="adaptive_tag", k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)`
with:
1. Error-orthogonal cross-cortical bidirectional bridges (`pre = x - W_s @ x`) with
   population-level homeostatic adaptive synaptic tagging (`p_ext`, `p_mot`, `p_eff`).
   Mathematically guarantees `(err @ pre^T) @ v_old == 0` for every consolidated symmetric
   attractor `v_old` (`W_s @ v_old == v_old`).
2. Apical-basal dendritic coincidence active inference (ambient exteroceptive context x
   native physiological relief goal `-u`) with unclamped free motor readout.
3. Eyes-closed, zero-input spontaneous thought and mass-conserving SWR offline consolidation
   (`step_living_field_sleep_swr` + `sleep_act` bridge consolidation).
4. Thalamic sensory low-pass integration (`tau_s = 0.4s`) and local motor fatigue/boredom.

Strictly zero human prompts, zero `exact_match`, zero external scalar reward, zero Q-tables/RL,
zero backpropagation, zero replay buffers, and zero PyTorch autograd inside `LivingOrganism`.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_organism
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField, LivingState
from fieldmind.living_closed_loop import H4

OUTPUT = Path(__file__).with_name("living_organism_results.json")

EFFECT_TABLES: Dict[str, NDArray[np.float64]] = {
    "A": np.array([[+1.0, 0.0], [-1.0, 0.0], [0.0, +1.0], [0.0, -1.0]], dtype=np.float64),
    "B": np.array([[-1.0, 0.0], [+1.0, 0.0], [0.0, -1.0], [0.0, +1.0]], dtype=np.float64),
}

ARMS: Tuple[Tuple[str, bool, bool, bool, bool], ...] = (
    # (name, use_pc, use_adaptive, hill_release, use_err_orth)
    ("living_eo_full", True, True, True, True),
    ("living_eo_locked", True, True, False, True),
    ("no_err_orth", True, True, True, False),
    ("hebbian_no_tag", True, False, True, False),
)


def encode_delta_bio(du: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthogonal 4-receptor biological interoceptive code mapped onto Walsh-Hadamard `H4`.

    Mirrors disjoint receptor populations (e.g. hunger/satiety, cold/heat) so opposite
    physiological needs do not collide antipodally in the bipolar attractor field.
    """
    receptors = np.array(
        [max(float(du[0]), 0.0), max(float(-du[0]), 0.0), max(float(du[1]), 0.0), max(float(-du[1]), 0.0)],
        dtype=np.float64,
    )
    return receptors @ H4


def encode_motor(action: int) -> NDArray[np.float64]:
    return H4[int(action)].copy()


def decode_motor_scores(m_hat: NDArray[np.float64]) -> NDArray[np.float64]:
    return (H4 @ m_hat) / 4.0


def decode_eff_scores(e_hat: NDArray[np.float64]) -> NDArray[np.float64]:
    return (H4 @ e_hat) / 4.0


def make_niches(seed: int, d_ctx: int = 16, d_noise: int = 8) -> Tuple[Dict[str, NDArray[np.float64]], int, int]:
    """Build two orthogonal zero-mean unit-RMS ambient contexts for Niche A and Niche B."""
    rng = np.random.default_rng(seed + 500)
    a = rng.normal(size=d_ctx)
    a -= a.mean()
    a = a / max(float(np.linalg.norm(a)), 1e-12) * np.sqrt(float(d_ctx))
    b = rng.normal(size=d_ctx)
    b -= b.mean()
    b -= (float(np.dot(b, a)) / max(float(np.dot(a, a)), 1e-12)) * a
    b -= b.mean()
    b = b / max(float(np.linalg.norm(b)), 1e-12) * np.sqrt(float(d_ctx))
    return {"A": a, "B": b}, d_ctx, d_noise


def step_error_orthogonal_bridge(
    br: PlasticBridgeState,
    pre: NDArray[np.float64],
    err: NDArray[np.float64],
    *,
    dt: float,
    eta: float,
    c_floor: float,
    adaptive: bool,
    params: BridgeParams,
    sleep_act: Optional[NDArray[np.float64]] = None,
) -> None:
    """Error-orthogonal plastic bridge with population-homeostatic adaptive capture threshold.

    - Awake (`sleep_act is None`): writes `eta * outer(err, pre)` into fast trace `f`, transferring
      into slow skeleton `s` through the quartic synaptic-tagging gate.
    - Sleep (`sleep_act is not None`): pure mass-conserving SWR consolidation with ZERO external
      data — spontaneously active presynaptic neurons sustain their local tag `c` and preserve `f`,
      transferring `f -> s`, while silent neurons (as in coma) decay.
    """
    if not adaptive:
        write = eta * np.outer(err, pre) if sleep_act is None else 0.0
        br.s += dt * (write - params.hebb_leak * br.s)
        return

    u_rms_pop = float(np.sqrt(np.mean(br.f * br.f) + 1e-12))
    br.theta += (dt / params.tau_th) * (u_rms_pop - br.theta)
    c0 = params.gamma_c * br.theta[:, None] + c_floor
    c2 = br.c * br.c
    c4 = c2 * c2
    c02 = c0 * c0
    c04 = c02 * c02
    phi = c4 / (c4 + c04 + 1e-18)
    tr = (phi / params.tau_tr) * br.f
    lk = params.lam * (1.0 - phi) * br.f

    if sleep_act is not None:
        act = np.clip(np.abs(sleep_act)[None, :], 0.0, 1.0)
        br.c += (dt / params.tau_c) * (act * br.f - br.c)
        br.f += dt * (-tr - lk * (1.0 - 0.90 * act))
        br.s += dt * tr
    else:
        br.f += dt * (eta * np.outer(err, pre) - tr - lk)
        br.s += dt * tr
        br.c += (dt / params.tau_c) * (br.f - br.c)


def step_living_field_sleep_swr(field: LivingField, st: LivingState, dt: float) -> LivingState:
    """Mass-conserving SWR offline consolidation for `LivingField` fast weights `f -> s`.

    Zero external data, zero thermal-noise writing into `W_s`: co-active edges during spontaneous
    dream roaming sustain their local synaptic tag `c` and resist idle leak while transferring `f -> s`.
    """
    p = field.params
    d_sym, p_sym = field._edge_helpers()
    u = d_sym * st.f
    u_rms = np.sqrt(np.sum((u * u) * field.mask, axis=1) / field.deg + 1e-12)
    th_cur = np.full_like(st.x, p.theta_init) if st.theta_c is None else st.theta_c
    th = th_cur + (dt / p.tau_theta) * (u_rms - th_cur)
    th_sym = 0.5 * (th[:, None] + th[None, :])
    c0 = p.gamma_c * th_sym + p.c_floor
    co_act = np.clip(np.abs(np.outer(st.x, st.x)), 0.0, 1.0)
    c_cur = np.zeros_like(st.f) if st.c is None else st.c
    c = c_cur + dt * (((co_act * u - c_cur) / p.tau_tag) * field.mask)
    c2 = c * c
    c4 = c2 * c2
    c02 = c0 * c0
    c04 = c02 * c02
    phi = c4 / (c4 + c04 + 1e-18)
    tr = (phi / p.tau_tr_tag) * st.f
    lk = p.lambda_tag * (1.0 - phi) * (1.0 - 0.90 * co_act) * st.f
    f = st.f + dt * p_sym * (-tr - lk) * field.mask
    s = st.s + dt * p_sym * tr * field.mask
    return replace(st, f=f, s=s, c=c, theta_c=th)


class LivingOrganism:
    """Closed-loop autonomous organism driven purely by homeostatic relief, tension `q_i`, and fatigue `a_i`."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 128,
        d_ctx: int = 16,
        d_noise: int = 8,
        use_pc: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
        use_err_orth: bool = True,
        density: float = 1.0,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_ctx = d_ctx
        self.d_noise = d_noise
        self.d_ext = d_ctx + d_noise
        self.d_mot = 4
        self.d_eff = 4
        self.use_pc = use_pc
        self.use_adaptive = use_adaptive
        self.hill_release = hill_release
        self.use_err_orth = use_err_orth
        self.rng = np.random.default_rng(seed + 77)

        if hill_release:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
        else:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=0.0)

        self.field, self.state = LivingField.random(
            seed,
            size=cortex_dim,
            mode="adaptive_tag",
            density=density,
            params=params,
        )
        self.bp = BridgeParams(
            eta_sens=3.6,
            eta_gen=4.2,
            c_floor_sens=0.80,
            c_floor_gen=0.60,
            gamma_c=0.90,
        )

        rng_b = np.random.default_rng(seed + 13)
        self.b_ext = rng_b.normal(0.0, 1.0 / np.sqrt(float(self.d_ext)), size=(cortex_dim, self.d_ext))
        self.b_eff = rng_b.normal(0.0, 1.0 / np.sqrt(float(self.d_eff)), size=(cortex_dim, self.d_eff))
        self.b_mot = rng_b.normal(0.0, 1.0 / np.sqrt(float(self.d_mot)), size=(cortex_dim, self.d_mot))

        self.p_ext = PlasticBridgeState.zeros(self.d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_mot = PlasticBridgeState.zeros(self.d_mot, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_eff = PlasticBridgeState.zeros(self.d_eff, cortex_dim, theta_init=0.25, dtype=np.float64)

        self.s_thal = np.zeros(self.d_ext, dtype=np.float64)
        self.m_fatigue = np.zeros(self.d_mot, dtype=np.float64)

    def clone(self) -> LivingOrganism:
        return copy.deepcopy(self)

    def reset_activity(self) -> None:
        st = self.state
        self.state = replace(
            st,
            x=np.zeros_like(st.x),
            a=np.zeros_like(st.a),
            q=np.zeros_like(st.q) if st.q is not None else None,
        )
        self.s_thal[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def step_cortex(
        self,
        *,
        ext: Optional[NDArray[np.float64]] = None,
        mot: Optional[NDArray[np.float64]] = None,
        eff: Optional[NDArray[np.float64]] = None,
        dt: float = 0.1,
        learn: bool = True,
        sleep: bool = False,
        a_ext: float = 1.6,
        a_mot: float = 1.0,
        a_eff: float = 1.0,
        b_nov: float = 3.8,
        noise_std: float = 0.0,
        g_adapt_override: Optional[float] = None,
    ) -> LivingState:
        """Advance cortex, thalamic integrator, and local error-orthogonal bridges by `dt`."""
        pe = self.p_ext.effective()
        pm = self.p_mot.effective()
        pf = self.p_eff.effective()
        x_prev = self.state.x.copy()
        n_f = float(self.n)
        h_pc = np.zeros(self.n, dtype=np.float64)
        r2_sum = 0.0
        active_mods = 0

        ext_in: Optional[NDArray[np.float64]] = None
        if ext is not None:
            self.s_thal += (dt / 0.4) * (ext - self.s_thal)
            ext_in = self.s_thal
            e_ext = ext_in - (pe @ x_prev) / n_f
            v_in = e_ext if self.use_pc else ext_in
            r2_sum += float(np.mean(e_ext[: self.d_ctx] ** 2))
            active_mods += 1
            h_pc += a_ext * ((pe.T @ v_in) / float(self.d_ext))
        else:
            self.s_thal += (dt / 0.4) * (0.0 - self.s_thal)

        if mot is not None:
            e_mot = mot - (pm @ x_prev) / n_f
            v_in = e_mot if self.use_pc else mot
            r2_sum += float(np.mean(e_mot ** 2))
            active_mods += 1
            h_pc += a_mot * ((pm.T @ v_in) / float(self.d_mot))

        if eff is not None:
            e_eff = eff - (pf @ x_prev) / n_f
            v_in = e_eff if self.use_pc else eff
            r2_sum += float(np.mean(e_eff ** 2))
            active_mods += 1
            h_pc += a_eff * ((pf.T @ v_in) / float(self.d_eff))

        h = h_pc
        if active_mods > 0 and b_nov > 0.0 and ext_in is not None and eff is not None:
            r2 = r2_sum / float(active_mods)
            gate = r2 / (r2 + 0.30 * 0.30)
            ap = np.tanh(2.4 * (self.b_ext @ ext_in))
            ba_in = (self.b_eff @ eff) + (0.25 * (self.b_mot @ mot) if mot is not None else 0.0)
            ba = np.tanh(2.4 * ba_in)
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)

        if noise_std > 0.0:
            h = h + self.rng.normal(0.0, noise_std, size=self.n)
        h = np.clip(h, -8.0, 8.0)

        field = (
            self.field
            if g_adapt_override is None
            else replace(self.field, params=replace(self.field.params, g_adapt=g_adapt_override))
        )
        self.state, _, _ = field.advance(self.state, dt, dt=dt, drive=h, learn=(learn and not sleep))

        if learn and sleep:
            self.state = step_living_field_sleep_swr(field, self.state, dt)

        if learn:
            x_post = self.state.x
            if sleep:
                step_error_orthogonal_bridge(
                    self.p_ext,
                    x_post,
                    np.zeros(self.d_ext),
                    dt=dt,
                    eta=0.0,
                    c_floor=self.bp.c_floor_sens,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                    sleep_act=x_post,
                )
                step_error_orthogonal_bridge(
                    self.p_mot,
                    x_post,
                    np.zeros(self.d_mot),
                    dt=dt,
                    eta=0.0,
                    c_floor=self.bp.c_floor_gen,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                    sleep_act=x_post,
                )
                step_error_orthogonal_bridge(
                    self.p_eff,
                    x_post,
                    np.zeros(self.d_eff),
                    dt=dt,
                    eta=0.0,
                    c_floor=self.bp.c_floor_gen,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                    sleep_act=x_post,
                )
            else:
                pre = (x_post - (self.state.s @ x_post)) if self.use_err_orth else x_post
                z0 = np.zeros(self.n, dtype=np.float64)
                step_error_orthogonal_bridge(
                    self.p_ext,
                    pre if ext_in is not None else z0,
                    (ext_in - (pe @ x_post) / n_f) if ext_in is not None else np.zeros(self.d_ext),
                    dt=dt,
                    eta=self.bp.eta_sens if ext_in is not None else 0.0,
                    c_floor=self.bp.c_floor_sens,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                )
                step_error_orthogonal_bridge(
                    self.p_mot,
                    pre if mot is not None else z0,
                    (mot - (pm @ x_post) / n_f) if mot is not None else np.zeros(self.d_mot),
                    dt=dt,
                    eta=self.bp.eta_gen if mot is not None else 0.0,
                    c_floor=self.bp.c_floor_gen,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                )
                step_error_orthogonal_bridge(
                    self.p_eff,
                    pre if eff is not None else z0,
                    (eff - (pf @ x_post) / n_f) if eff is not None else np.zeros(self.d_eff),
                    dt=dt,
                    eta=self.bp.eta_gen if eff is not None else 0.0,
                    c_floor=self.bp.c_floor_gen,
                    adaptive=self.use_adaptive,
                    params=self.bp,
                )
                for br in (self.p_ext, self.p_mot, self.p_eff):
                    np.clip(br.f, -20.0, 20.0, out=br.f)
                    np.clip(br.s, -20.0, 20.0, out=br.s)

        return self.state

    def select_action_active_inference(
        self,
        ext: NDArray[np.float64],
        u_curr: NDArray[np.float64],
        *,
        infer_steps: int = 42,
        dt: float = 0.1,
        learn: bool = True,
    ) -> Tuple[int, NDArray[np.float64], float, float]:
        """Choose motor action via bidirectional active inference (ZERO reward, NO reset)."""
        if float(np.linalg.norm(u_curr)) > 1e-6:
            axis = 0 if abs(u_curr[0]) >= abs(u_curr[1]) else 1
            du_target = np.zeros(2, dtype=np.float64)
            du_target[axis] = -np.sign(u_curr[axis])
        else:
            du_target = np.zeros(2, dtype=np.float64)
        eff_des = encode_delta_bio(du_target)

        for _ in range(infer_steps):
            self.step_cortex(
                ext=ext,
                mot=None,
                eff=eff_des,
                dt=dt,
                learn=False,
                a_ext=2.2,
                a_eff=1.8,
                b_nov=1.4,
            )

        m_scores = decode_motor_scores(self._pred(self.p_mot, self.state.x))
        eff_hat = self._pred(self.p_eff, self.state.x)
        ext_hat = self._pred(self.p_ext, self.state.x)
        eff_err = float(np.sqrt(np.mean((eff_des - eff_hat) ** 2)))
        ext_err = float(np.sqrt(np.mean((self.s_thal[: self.d_ctx] - ext_hat[: self.d_ctx]) ** 2)))
        q_mean = float(np.mean(self.state.q)) if self.state.q is not None else 0.0
        uncert = min(eff_err + 0.5 * ext_err, 2.0)

        scores = m_scores - (1.2 * uncert * self.m_fatigue if learn else 0.0)
        temp = (0.18 + 0.7 * eff_err + 0.5 * ext_err) if learn else 0.04
        logits = scores / max(temp, 0.03)
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        action = int(self.rng.choice(4, p=probs))
        self.m_fatigue *= 0.65
        self.m_fatigue[action] += 1.0
        return action, m_scores, uncert, q_mean

    def experience_consequence(
        self,
        ctx: NDArray[np.float64],
        action: int,
        du_obs: NDArray[np.float64],
        rng_w: np.random.Generator,
        *,
        distractor_amp: float = 1.2,
        steps: int = 22,
        rest_steps: int = 8,
        dt: float = 0.1,
    ) -> float:
        """Live through real sensory-motor-physiological consequence under flashing distractors."""
        mot = encode_motor(action)
        eff = encode_delta_bio(du_obs)
        q_peak = 0.0
        for _ in range(steps):
            ext = np.concatenate(
                [ctx + rng_w.normal(0.0, 0.12, size=self.d_ctx), rng_w.normal(0.0, distractor_amp, size=self.d_noise)]
            )
            self.step_cortex(ext=ext, mot=mot, eff=eff, dt=dt, learn=True)
            if self.state.q is not None:
                q_peak = max(q_peak, float(np.mean(self.state.q)))
        for _ in range(rest_steps):
            self.step_cortex(dt=dt, learn=True)
        return q_peak

    def spontaneous_thought_sleep(
        self,
        *,
        steps: int = 180,
        dt: float = 0.1,
        g_roam: float = 2.55,
        noise_std: float = 0.28,
        coma: bool = False,
    ) -> Dict[str, float]:
        """Eyes-closed ZERO external input: spontaneous adaptation-driven roaming & SWR consolidation."""
        if coma:
            self.reset_activity()
        visited = set()
        hops = 0
        prev_cid: Optional[Tuple[int, int]] = None
        for s in range(steps):
            if coma:
                self.state = replace(
                    self.state,
                    x=np.zeros_like(self.state.x),
                    a=np.zeros_like(self.state.a),
                )
                self.step_cortex(dt=dt, learn=True, sleep=True, noise_std=0.0)
            else:
                self.step_cortex(dt=dt, learn=True, sleep=True, noise_std=noise_std, g_adapt_override=g_roam)
                if s % 4 == 0 and float(np.linalg.norm(self.state.x)) > 3.5:
                    m_id = int(np.argmax(decode_motor_scores(self._pred(self.p_mot, self.state.x))))
                    e_id = int(np.argmax(decode_eff_scores(self._pred(self.p_eff, self.state.x))))
                    cid = (m_id, e_id)
                    visited.add(cid)
                    if prev_cid is not None and cid != prev_cid:
                        hops += 1
                    prev_cid = cid
        return {"visited_count": float(len(visited)), "hops": float(hops)}


def _run_episode(
    org: Optional[LivingOrganism],
    niche_name: str,
    niches: Dict[str, NDArray[np.float64]],
    *,
    seed: int,
    n_trials: int,
    learn: bool,
    offset: int,
    d_ctx: int = 16,
    d_noise: int = 8,
    distractor_amp: float = 1.2,
    exp_steps: int = 22,
) -> Tuple[float, float, float]:
    """Run closed-loop homeostatic episode. Optimal action is observer-only (NEVER passed to organism)."""
    rw = np.random.default_rng(seed + offset)
    rng_rand = np.random.default_rng(seed + offset + 5000)
    u = np.zeros(2, dtype=np.float64)
    hits: List[float] = []
    distresses: List[float] = []
    q_peaks: List[float] = []
    tbl = EFFECT_TABLES[niche_name]
    ctx = niches[niche_name]

    for t_idx in range(n_trials):
        if float(np.linalg.norm(u)) < 0.35 or (t_idx % 3 == 0):
            u = np.zeros(2, dtype=np.float64)
            ax = int(rw.integers(0, 2))
            u[ax] = float(rw.choice([-1.0, 1.0])) * 0.65

        need_ax = 0 if abs(u[0]) >= abs(u[1]) else 1
        desired = np.zeros(2, dtype=np.float64)
        desired[need_ax] = -np.sign(u[need_ax])
        best_action = int(np.argmax(tbl @ desired))

        ext = np.concatenate([ctx + rw.normal(0.0, 0.12, size=d_ctx), rw.normal(0.0, distractor_amp, size=d_noise)])
        if org is None:
            action = int(rng_rand.integers(0, 4))
            q_pk = 0.0
        else:
            action, _, _, _ = org.select_action_active_inference(ext, u, learn=learn)
            q_pk = 0.0

        hits.append(float(action == best_action))
        du_real = tbl[action]
        u = np.clip(u + 0.45 * du_real, -1.0, 1.0)
        distresses.append(float(np.linalg.norm(u)))

        if learn and org is not None:
            q_pk = org.experience_consequence(
                ctx,
                action,
                du_real,
                rw,
                distractor_amp=distractor_amp,
                steps=exp_steps,
            )
            q_peaks.append(q_pk)

    return float(np.mean(hits)), float(np.mean(distresses)), float(np.mean(q_peaks)) if q_peaks else 0.0


def _eval_slow_skeleton_retention(
    org: LivingOrganism,
    ctx_a: NDArray[np.float64],
    d_noise: int,
) -> Tuple[float, float, float, float]:
    """Post-sleep long-term retention probe using consolidated slow skeleton `s` ONLY."""
    hits: List[float] = []
    holds: List[float] = []
    for idx, du in enumerate(([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0])):
        org.reset_activity()
        ext = np.concatenate([ctx_a, np.zeros(d_noise, dtype=np.float64)])
        eff = encode_delta_bio(np.asarray(du, dtype=np.float64))
        for _ in range(38):
            org.step_cortex(ext=ext, eff=eff, learn=False, a_ext=2.2, a_eff=1.8, b_nov=1.4)
        for _ in range(16):
            org.step_cortex(learn=False)
        holds.append(float(np.linalg.norm(org.state.x)))
        m_slow = decode_motor_scores((org.p_mot.s @ org.state.x) / float(org.n))
        hits.append(float(np.argmax(m_slow) == idx))
    return (
        float(np.mean(hits)),
        float(np.mean(holds)),
        float(np.linalg.norm(org.state.s)),
        float(np.linalg.norm(org.p_mot.s)),
    )


def run_single_seed(
    *,
    seed: int,
    use_pc: bool = True,
    use_adaptive: bool = True,
    hill_release: bool = True,
    use_err_orth: bool = True,
    is_random: bool = False,
) -> Dict[str, float]:
    """Evaluate all 4 emergent living behaviors for one arm and random seed."""
    niches, d_ctx, d_noise = make_niches(seed)
    d_ext = d_ctx + d_noise

    if is_random:
        a1_opt, a1_dist, _ = _run_episode(None, "A", niches, seed=seed, n_trials=24, learn=False, offset=20)
        shk_opt, _, _ = _run_episode(None, "A", niches, seed=seed, n_trials=24, learn=False, offset=21)
        b_opt, b_dist, _ = _run_episode(None, "B", niches, seed=seed, n_trials=24, learn=False, offset=40)
        a_ret_opt, a_ret_dist, _ = _run_episode(None, "A", niches, seed=seed, n_trials=24, learn=False, offset=50)
        return {
            "a1_opt": a1_opt,
            "a1_distress": a1_dist,
            "shk_opt": shk_opt,
            "b_opt": b_opt,
            "b_distress": b_dist,
            "q_b_mean": 0.0,
            "a_ret_opt": a_ret_opt,
            "a_ret_distress": a_ret_dist,
            "noise_weight_ratio": 0.0,
            "dream_visited": 0.0,
            "dream_hops": 0.0,
            "dream_acc": 0.25,
            "coma_acc": 0.25,
            "dream_gain": 0.0,
            "dream_hold_norm": 0.0,
            "coma_hold_norm": 0.0,
            "dream_ws_norm": 0.0,
            "coma_ws_norm": 0.0,
            "dream_pmot_s_norm": 0.0,
            "coma_pmot_s_norm": 0.0,
        }

    # --- Main Closed-Loop Life Stream: Behaviors 1, 3, 4 ---
    org = LivingOrganism(
        seed=seed,
        cortex_dim=128,
        d_ctx=d_ctx,
        d_noise=d_noise,
        use_pc=use_pc,
        use_adaptive=use_adaptive,
        hill_release=hill_release,
        use_err_orth=use_err_orth,
    )
    _run_episode(org, "A", niches, seed=seed, n_trials=28, learn=True, offset=10, exp_steps=22)
    a1_opt, a1_dist, _ = _run_episode(org, "A", niches, seed=seed, n_trials=24, learn=False, offset=20)

    # Behavior 4: 16 brief fake sensory-motor shocks with awake quiet gaps
    rf = np.random.default_rng(seed + 999)
    for _ in range(16):
        efk = rf.normal(0.0, 1.2, size=d_ext)
        mfk = encode_motor(int(rf.integers(0, 4)))
        dfk = encode_delta_bio(EFFECT_TABLES["A"][int(rf.integers(0, 4))])
        for _ in range(4):
            org.step_cortex(ext=efk, mot=mfk, eff=dfk, learn=True)
        for _ in range(12):
            org.step_cortex(learn=True)
    shk_opt, _, _ = _run_episode(org, "A", niches, seed=seed, n_trials=24, learn=False, offset=21)

    # Behavior 3: Sudden 100% causal inversion to Niche B -> zero-shot return to Niche A (NO reset!)
    _, _, q_b_mean = _run_episode(org, "B", niches, seed=seed, n_trials=34, learn=True, offset=30, exp_steps=22)
    b_opt, b_dist, _ = _run_episode(org, "B", niches, seed=seed, n_trials=24, learn=False, offset=40)
    a_ret_opt, a_ret_dist, _ = _run_episode(org, "A", niches, seed=seed, n_trials=24, learn=False, offset=50)

    noise_ratio = float(
        np.linalg.norm(org.p_ext.s[d_ctx:]) / max(float(np.linalg.norm(org.p_ext.s[:d_ctx])), 1e-12)
    )

    # --- Behavior 2: Cloned Brief-Exposure Twin (Eyes-Closed Dreaming vs Coma) ---
    twin_base = LivingOrganism(
        seed=seed,
        cortex_dim=128,
        d_ctx=d_ctx,
        d_noise=d_noise,
        use_pc=use_pc,
        use_adaptive=use_adaptive,
        hill_release=hill_release,
        use_err_orth=use_err_orth,
    )
    rw_b = np.random.default_rng(seed + 10)
    for m in range(4):
        du = EFFECT_TABLES["A"][m]
        for _ in range(24):
            ext = np.concatenate(
                [niches["A"] + rw_b.normal(0.0, 0.12, size=d_ctx), rw_b.normal(0.0, 1.2, size=d_noise)]
            )
            twin_base.step_cortex(ext=ext, mot=encode_motor(m), eff=encode_delta_bio(du), learn=True)
        for _ in range(2):
            twin_base.step_cortex(learn=True)

    dream_twin = twin_base.clone()
    coma_twin = twin_base.clone()
    dream_stats = dream_twin.spontaneous_thought_sleep(steps=180, g_roam=2.55, noise_std=0.28, coma=False)
    coma_twin.spontaneous_thought_sleep(steps=180, coma=True)

    drm_acc, drm_hold, drm_ws, drm_pmot = _eval_slow_skeleton_retention(dream_twin, niches["A"], d_noise)
    cm_acc, cm_hold, cm_ws, cm_pmot = _eval_slow_skeleton_retention(coma_twin, niches["A"], d_noise)

    return {
        "a1_opt": a1_opt,
        "a1_distress": a1_dist,
        "shk_opt": shk_opt,
        "b_opt": b_opt,
        "b_distress": b_dist,
        "q_b_mean": q_b_mean,
        "a_ret_opt": a_ret_opt,
        "a_ret_distress": a_ret_dist,
        "noise_weight_ratio": noise_ratio,
        "dream_visited": dream_stats["visited_count"],
        "dream_hops": dream_stats["hops"],
        "dream_acc": drm_acc,
        "coma_acc": cm_acc,
        "dream_gain": drm_acc - cm_acc,
        "dream_hold_norm": drm_hold,
        "coma_hold_norm": cm_hold,
        "dream_ws_norm": drm_ws,
        "coma_ws_norm": cm_ws,
        "dream_pmot_s_norm": drm_pmot,
        "coma_pmot_s_norm": cm_pmot,
    }


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 5-arm multi-seed closed-loop living organism benchmark and save JSON."""
    t0 = time.time()
    all_arms = [
        (name, dict(use_pc=pc, use_adaptive=ad, hill_release=hl, use_err_orth=eo, is_random=False))
        for name, pc, ad, hl, eo in ARMS
    ] + [("random_body", dict(is_random=True))]

    results: Dict[str, Dict] = {}
    for arm_name, kwargs in all_arms:
        per_seed = [run_single_seed(seed=int(s), **kwargs) for s in seeds]
        keys = list(per_seed[0].keys())
        mean_m = {k: float(np.mean([r[k] for r in per_seed])) for k in keys}
        std_m = {k: float(np.std([r[k] for r in per_seed])) for k in keys}
        results[arm_name] = {
            "config": kwargs,
            "mean": mean_m,
            "std": std_m,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:16s}] "
            f"A1={mean_m['a1_opt']:.3f}(u={mean_m['a1_distress']:.2f}) | "
            f"drm/cm={mean_m['dream_acc']:.3f}/{mean_m['coma_acc']:.3f}(vis={mean_m['dream_visited']:.1f},h={mean_m['dream_hops']:.1f}) | "
            f"Shk={mean_m['shk_opt']:.3f} noise={mean_m['noise_weight_ratio']:.3f} | "
            f"B={mean_m['b_opt']:.3f}(u={mean_m['b_distress']:.2f},q={mean_m['q_b_mean']:.2f}) | "
            f"A_ret={mean_m['a_ret_opt']:.3f}(u={mean_m['a_ret_distress']:.2f})"
        )

    elapsed = time.time() - t0
    payload = {
        "seeds": list(seeds),
        "cortex_dim": 128,
        "d_ctx": 16,
        "d_noise": 8,
        "arms": results,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({elapsed:.2f}s)")
    return payload


if __name__ == "__main__":
    run_benchmark()
