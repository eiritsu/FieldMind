"""2-Layer Hierarchical Living Tool-Sandbox Agent: zero reward, zero backprop, zero hard-coded DAG.

Combines:
- Lower Layer: `LivingField(mode="adaptive_tag", k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)`
  + Error-Orthogonal Cross-Cortical Bridges (`pre = x - W_s @ x`) + Apical-Basal Dendritic Coincidence
  active inference for continual sensorimotor tool grounding across mutated CLI clusters.
- Upper Layer: Prefrontal Subgoal Field + Strictly Local STDP Precondition Plasticity (`w_pre`)
  using short-term blocked/cleared eligibility traces to discover hidden causal precondition chains
  (`unlock -> patch_config -> build -> restart`) purely from blocked-then-unblocked sandbox experience.

Strictly ZERO human prompts, ZERO external scalar reward, ZERO Q-tables/RL, ZERO backpropagation,
ZERO replay buffers, ZERO hard-coded dependency graph, and ZERO LLM.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_tool_sandbox
"""

from __future__ import annotations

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
from fieldmind.living_organism import (
    decode_motor_scores,
    encode_motor,
    make_niches,
    step_error_orthogonal_bridge,
)

OUTPUT = Path(__file__).with_name("living_tool_sandbox_results.json")

FAULT_NAMES: Tuple[str, ...] = ("LOCK_HELD", "CONFIG_CORRUPT", "STALE_BUILD", "SERVICE_DOWN")
OP_NAMES: Tuple[str, ...] = ("unlock", "patch_config", "build", "restart")

# Hidden physical precondition DAG inside the sandbox (NEVER exposed to the agent):
#   0: LOCK_HELD       <- none
#   1: CONFIG_CORRUPT  <- LOCK_HELD
#   2: STALE_BUILD     <- LOCK_HELD, CONFIG_CORRUPT
#   3: SERVICE_DOWN    <- CONFIG_CORRUPT, STALE_BUILD
TRUE_PRECONDS: Dict[int, Tuple[int, ...]] = {
    0: (),
    1: (0,),
    2: (0, 1),
    3: (1, 2),
}

# Tool ID -> canonical operation mapping in Cluster A vs API-mutated Cluster B
TOOL_MAPS: Dict[str, Tuple[int, ...]] = {
    "A": (0, 1, 2, 3),
    "B": (1, 0, 3, 2),
}

EVAL_INCIDENTS: Tuple[NDArray[np.float64], ...] = (
    np.array([1, 1, 1, 1], dtype=np.float64),  # full 4-step chain: 0->1->2->3
    np.array([0, 1, 1, 1], dtype=np.float64),  # 3-step chain: 1->2->3
    np.array([1, 0, 1, 1], dtype=np.float64),  # 3-step chain: 0->2->3
    np.array([1, 1, 0, 1], dtype=np.float64),  # 3-step chain: 0->1->3
    np.array([0, 1, 0, 1], dtype=np.float64),  # 2-step chain: 1->3
    np.array([1, 0, 1, 0], dtype=np.float64),  # 2-step chain: 0->2
)

ARMS: Tuple[Tuple[str, bool, bool, bool, bool], ...] = (
    # (name, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_hier_full", True, True, True, True),
    ("flat_no_pfc", False, True, True, True),
    ("no_err_orth", True, False, True, True),
    ("hebbian_no_tag", True, False, False, True),
)


def encode_fault_ch(k: int) -> NDArray[np.float64]:
    """Orthogonal H4 bipolar encoding for fault alarm / subgoal channel `k`."""
    return H4[int(k)].copy()


class ToolSandbox:
    """Deterministic multi-step virtual service/CLI sandbox with real precondition blocking."""

    def __init__(self, cluster: str, init_faults: NDArray[np.float64]) -> None:
        if cluster not in TOOL_MAPS:
            raise ValueError(f"Unknown cluster {cluster!r}")
        self.cluster = cluster
        self.faults = np.asarray(init_faults, dtype=np.float64).copy()
        if self.faults.shape != (4,):
            raise ValueError(f"init_faults must have shape (4,), got {self.faults.shape}")
        self.tool_map = TOOL_MAPS[cluster]

    def healthy(self) -> bool:
        return bool(np.sum(self.faults) < 0.5)

    def execute_tool(self, tool_id: int) -> Tuple[Optional[int], bool, NDArray[np.float64], str]:
        """Execute a tool command.

        Returns `(cleared_op_or_None, blocked_flag, new_faults, status_str)`.
        The agent receives ONLY `(cleared_op, blocked_flag)`; `status_str` is strictly for human logs.
        """
        op = self.tool_map[int(tool_id)]
        if self.faults[op] < 0.5:
            return None, False, self.faults.copy(), "NOOP_ALREADY_CLEAN"
        for req in TRUE_PRECONDS[op]:
            if self.faults[req] > 0.5:
                return None, True, self.faults.copy(), f"ERR_BLOCKED_BY_{FAULT_NAMES[req]}"
        self.faults[op] = 0.0
        return op, False, self.faults.copy(), f"OK_CLEARED_{FAULT_NAMES[op]}"


class HierarchicalLivingToolAgent:
    """2-layer zero-reward, zero-backprop living tool agent."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 128,
        d_ctx: int = 16,
        d_noise: int = 8,
        use_prefrontal: bool = True,
        use_err_orth: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
        density: float = 1.0,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_ctx = d_ctx
        self.d_noise = d_noise
        self.d_ext = d_ctx + d_noise
        self.use_prefrontal = use_prefrontal
        self.use_err_orth = use_err_orth
        self.use_adaptive = use_adaptive
        self.hill_release = hill_release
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
        self.b_eff = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))
        self.b_mot = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))

        self.p_ext = PlasticBridgeState.zeros(self.d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_mot = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_eff = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.s_thal = np.zeros(self.d_ext, dtype=np.float64)

        # Upper layer: Prefrontal subgoal field + strictly local STDP precondition matrix W_pre
        self.w_pre = np.zeros((4, 4), dtype=np.float64)
        self.goal_fatigue = np.zeros(4, dtype=np.float64)
        self.m_fatigue = np.zeros((4, 4), dtype=np.float64)
        self.blocked_trace = np.zeros(4, dtype=np.float64)
        self.cleared_trace = np.zeros(4, dtype=np.float64)

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def reset_incident_wm(self) -> None:
        """Reset short-term working memory traces while keeping all long-term synapses intact."""
        self.goal_fatigue[:] = 0.0
        self.m_fatigue[:] = 0.0
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def step_cortex(
        self,
        *,
        ext: Optional[NDArray[np.float64]] = None,
        mot: Optional[NDArray[np.float64]] = None,
        eff: Optional[NDArray[np.float64]] = None,
        dt: float = 0.1,
        learn: bool = True,
        a_ext: float = 1.6,
        a_mot: float = 1.0,
        a_eff: float = 1.0,
        b_nov: float = 3.8,
    ) -> LivingState:
        """Advance lower-layer LivingField, thalamic integrator, and error-orthogonal bridges."""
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
            ee = ext_in - (pe @ x_prev) / n_f
            r2_sum += float(np.mean(ee[: self.d_ctx] ** 2))
            active_mods += 1
            h_pc += a_ext * ((pe.T @ ee) / float(self.d_ext))
        else:
            self.s_thal += (dt / 0.4) * (0.0 - self.s_thal)

        if mot is not None:
            em = mot - (pm @ x_prev) / n_f
            r2_sum += float(np.mean(em ** 2))
            active_mods += 1
            h_pc += a_mot * ((pm.T @ em) / 4.0)

        if eff is not None:
            ef = eff - (pf @ x_prev) / n_f
            r2_sum += float(np.mean(ef ** 2))
            active_mods += 1
            h_pc += a_eff * ((pf.T @ ef) / 4.0)

        h = h_pc
        if active_mods > 0 and b_nov > 0.0 and ext_in is not None and eff is not None:
            r2 = r2_sum / float(active_mods)
            gate = r2 / (r2 + 0.30 * 0.30)
            ap = np.tanh(2.4 * (self.b_ext @ ext_in))
            ba = np.tanh(2.4 * ((self.b_eff @ eff) + (0.25 * (self.b_mot @ mot) if mot is not None else 0.0)))
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)

        self.state, _, _ = self.field.advance(self.state, dt, dt=dt, drive=np.clip(h, -8.0, 8.0), learn=learn)

        if learn:
            x_post = self.state.x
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
                (mot - (pm @ x_post) / n_f) if mot is not None else np.zeros(4),
                dt=dt,
                eta=self.bp.eta_gen if mot is not None else 0.0,
                c_floor=self.bp.c_floor_gen,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_eff,
                pre if eff is not None else z0,
                (eff - (pf @ x_post) / n_f) if eff is not None else np.zeros(4),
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

    def select_subgoal_prefrontal(self, faults: NDArray[np.float64], *, learn: bool) -> int:
        """Parallel non-ordered prefrontal lateral-inhibition subgoal selection using learned `w_pre`."""
        active = np.flatnonzero(faults > 0.5)
        if len(active) == 1:
            return int(active[0])
        drive = faults.copy() - 1.4 * self.goal_fatigue
        if self.use_prefrontal:
            unresolved_blockers = self.w_pre @ faults
            prereq_boost = self.w_pre.T @ faults
            drive = drive + 1.8 * prereq_boost - 3.5 * unresolved_blockers
        scores = np.full(4, -1e9, dtype=np.float64)
        scores[active] = drive[active]
        if not learn:
            return int(np.argmax(scores + self.rng.normal(0.0, 1e-4, size=4)))
        lg = (scores - scores.max()) / 0.20
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        return int(self.rng.choice(4, p=pr))

    def select_tool(
        self,
        ext: NDArray[np.float64],
        goal_k: int,
        *,
        learn: bool,
        infer_steps: int = 38,
    ) -> int:
        """Lower-layer active inference: clamp `(Cluster ext, subgoal k)` -> free motor tool readout."""
        eff_des = encode_fault_ch(goal_k)
        for _ in range(infer_steps):
            self.step_cortex(ext=ext, mot=None, eff=eff_des, learn=False, a_ext=2.2, a_eff=1.8, b_nov=1.4)
        m_scores = decode_motor_scores(self._pred(self.p_mot, self.state.x))
        eff_hat = self._pred(self.p_eff, self.state.x)
        ext_hat = self._pred(self.p_ext, self.state.x)
        eff_err = float(np.sqrt(np.mean((eff_des - eff_hat) ** 2)))
        ext_err = float(np.sqrt(np.mean((self.s_thal[: self.d_ctx] - ext_hat[: self.d_ctx]) ** 2)))
        unc = min(eff_err + 0.5 * ext_err, 2.0)
        scores = m_scores - (1.5 * unc * self.m_fatigue[goal_k] if learn else 0.6 * self.m_fatigue[goal_k])
        temp = (0.16 + 0.7 * eff_err + 0.5 * ext_err) if learn else 0.04
        lg = (scores - scores.max()) / max(temp, 0.03)
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        tool = int(self.rng.choice(4, p=pr))
        self.m_fatigue[goal_k] *= 0.60
        self.m_fatigue[goal_k, tool] += 1.0
        return tool

    def observe_tool_outcome(
        self,
        ctx: NDArray[np.float64],
        goal_k: int,
        tool: int,
        cleared_op: Optional[int],
        blocked: bool,
        rng_w: np.random.Generator,
        *,
        learn: bool,
        distractor_amp: float = 1.2,
    ) -> None:
        """Strictly local outcome plasticity: STDP `w_pre` on unblock + `LivingField` grounding."""
        if cleared_op is not None:
            if learn and self.use_prefrontal and self.blocked_trace[cleared_op] > 0.1:
                delta = 0.55 * self.blocked_trace[cleared_op] * self.cleared_trace
                delta[cleared_op] = 0.0
                self.w_pre[cleared_op] = np.clip(self.w_pre[cleared_op] + delta, 0.0, 1.0)
            self.goal_fatigue[cleared_op] = 0.0
            self.goal_fatigue *= 0.45
            self.cleared_trace *= 0.65
            self.cleared_trace[cleared_op] = 1.0
            self.blocked_trace[cleared_op] = 0.0

            if learn:
                mot = encode_motor(tool)
                eff = encode_fault_ch(cleared_op)
                for _ in range(20):
                    ext = np.concatenate(
                        [ctx + rng_w.normal(0.0, 0.12, size=self.d_ctx), rng_w.normal(0.0, distractor_amp, size=self.d_noise)]
                    )
                    self.step_cortex(ext=ext, mot=mot, eff=eff, learn=True)
                for _ in range(7):
                    self.step_cortex(learn=True)
        else:
            if blocked:
                self.goal_fatigue[goal_k] += 1.0
                self.blocked_trace[goal_k] = min(self.blocked_trace[goal_k] + 1.0, 1.0)
            else:
                self.goal_fatigue[goal_k] += 0.25


def run_incident(
    agent: Optional[HierarchicalLivingToolAgent],
    cluster: str,
    ctx: NDArray[np.float64],
    init_faults: NDArray[np.float64],
    rng_w: np.random.Generator,
    *,
    max_steps: int = 8,
    learn: bool = True,
    inject_mid_regression: bool = False,
    record_trace: bool = False,
) -> Tuple[float, int, int, float, List[Dict]]:
    """Run one multi-step repair incident inside `ToolSandbox`."""
    sb = ToolSandbox(cluster, init_faults)
    if agent is not None:
        agent.reset_incident_wm()
    opt_steps = int(np.sum(init_faults)) + (1 if inject_mid_regression else 0)
    steps_used = 0
    wasted_calls = 0
    regressed = False
    trace: List[Dict] = []

    for step_idx in range(max_steps):
        if sb.healthy():
            break
        injected_event = None
        if inject_mid_regression and (not regressed) and int(np.sum(sb.faults)) == 2 and sb.faults[0] < 0.5:
            sb.faults[0] = 1.0
            regressed = True
            injected_event = "REGRESSION_LOCK_HELD"

        faults_before = [FAULT_NAMES[i] for i in np.flatnonzero(sb.faults > 0.5)]
        ext = np.concatenate([ctx + rng_w.normal(0.0, 0.12, size=16), rng_w.normal(0.0, 1.2, size=8)])

        if agent is None:
            goal_k = -1
            tool = int(rng_w.integers(0, 4))
            cleared, blocked, _, status_str = sb.execute_tool(tool)
        else:
            goal_k = agent.select_subgoal_prefrontal(sb.faults, learn=learn)
            tool = agent.select_tool(ext, goal_k, learn=learn)
            cleared, blocked, _, status_str = sb.execute_tool(tool)
            agent.observe_tool_outcome(ctx, goal_k, tool, cleared, blocked, rng_w, learn=learn)

        steps_used += 1
        if cleared is None:
            wasted_calls += 1

        if record_trace:
            entry = {
                "step": step_idx + 1,
                "active_faults": faults_before,
                "subgoal": FAULT_NAMES[goal_k] if goal_k >= 0 else "RANDOM",
                "tool_id": tool,
                "op_executed": OP_NAMES[TOOL_MAPS[cluster][tool]],
                "result": status_str,
            }
            if injected_event is not None:
                entry["event"] = injected_event
            trace.append(entry)

    solved = float(sb.healthy())
    efficiency = float(opt_steps / max(steps_used, 1)) if solved else 0.0
    return solved, steps_used, wasted_calls, efficiency, trace


def run_single_seed(
    *,
    seed: int,
    use_prefrontal: bool = True,
    use_err_orth: bool = True,
    use_adaptive: bool = True,
    hill_release: bool = True,
    is_random: bool = False,
    collect_traces: bool = False,
) -> Dict:
    """Run all 5 lifecycle phases for one arm and seed."""
    niches, d_ctx, d_noise = make_niches(seed)
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else HierarchicalLivingToolAgent(
            seed=seed,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    # Phase 1: Live multi-step experience in Cluster A (ZERO reward, ZERO DAG given!)
    if agent is not None:
        for i in range(16):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_incident(agent, "A", niches["A"], f0, rw, max_steps=14, learn=True)

    def eval_cluster(cl: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, wastes, effs = [], [], []
        first_trace: List[Dict] = []
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            bgt = int(f0.sum()) + 1
            s, _, w, e, tr = run_incident(
                agent,
                cl,
                niches[cl],
                f0,
                rw,
                max_steps=bgt,
                learn=False,
                record_trace=(record_first and idx == 0),
            )
            sols.append(s)
            wastes.append(w)
            effs.append(e)
            if record_first and idx == 0:
                first_trace = tr
        return float(np.mean(sols)), float(np.mean(wastes)), float(np.mean(effs)), first_trace

    a1_s, a1_w, a1_e, tr_a1 = eval_cluster("A", record_first=collect_traces)

    # Phase 2: Mid-incident unexpected live regression (LOCK_HELD relapses after 2 faults cleared!)
    reg_s, _, reg_w, _, tr_reg = run_incident(
        agent,
        "A",
        niches["A"],
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=7,
        learn=False,
        inject_mid_regression=True,
        record_trace=collect_traces,
    )

    # Phase 3: 16 brief noisy log-burst fake shocks
    if agent is not None:
        rf = np.random.default_rng(seed + 999)
        for _ in range(16):
            efk = rf.normal(0.0, 1.2, size=d_ctx + d_noise)
            mfk = encode_motor(int(rf.integers(0, 4)))
            dfk = encode_fault_ch(int(rf.integers(0, 4)))
            for _ in range(4):
                agent.step_cortex(ext=efk, mot=mfk, eff=dfk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_cluster("A")

    # Phase 4: Cluster B API mutation (14 incidents; track first-4 early transfer!)
    b_early_sols: List[float] = []
    b_early_wastes: List[int] = []
    if agent is not None:
        for i in range(14):
            f0 = np.array([1, 1, 1, 1], dtype=np.float64) if i % 2 == 0 else np.array([1, 1, 0, 1], dtype=np.float64)
            s_i, _, w_i, _, _ = run_incident(agent, "B", niches["B"], f0, rw, max_steps=14, learn=True)
            if i < 4:
                b_early_sols.append(s_i)
                b_early_wastes.append(w_i)
    b_s, b_w, b_e, tr_b = eval_cluster("B", record_first=collect_traces)

    # Phase 5: Zero-shot continuous return to Cluster A (NO learning, NO reset!)
    ar_s, ar_w, ar_e, tr_ar = eval_cluster("A", record_first=collect_traces)

    nw = (
        0.0
        if agent is None
        else float(np.linalg.norm(agent.p_ext.s[d_ctx:]) / max(float(np.linalg.norm(agent.p_ext.s[:d_ctx])), 1e-12))
    )

    metrics = {
        "a1_solve": a1_s,
        "a1_wasted": a1_w,
        "a1_eff": a1_e,
        "reg_solve": reg_s,
        "reg_wasted": float(reg_w),
        "shk_solve": shk_s,
        "b_early_solve": float(np.mean(b_early_sols)) if b_early_sols else 0.0,
        "b_early_wasted": float(np.mean(b_early_wastes)) if b_early_wastes else 0.0,
        "b_solve": b_s,
        "b_wasted": b_w,
        "b_eff": b_e,
        "a_ret_solve": ar_s,
        "a_ret_wasted": ar_w,
        "a_ret_eff": ar_e,
        "noise_weight_ratio": nw,
    }
    if collect_traces and agent is not None:
        metrics["w_pre_learned"] = np.round(agent.w_pre, 3).tolist()
        metrics["traces"] = {
            "cluster_a_4step": tr_a1,
            "live_mid_regression": tr_reg,
            "cluster_b_mutated_api": tr_b,
            "cluster_a_zero_shot_return": tr_ar,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 5-arm multi-seed benchmark and persist JSON results + seed-0 repair traces."""
    t0 = time.time()
    all_arms = [
        (name, dict(use_prefrontal=pf, use_err_orth=eo, use_adaptive=ad, hill_release=hl, is_random=False))
        for name, pf, eo, ad, hl in ARMS
    ] + [("random_agent", dict(is_random=True))]

    metric_keys = [
        "a1_solve",
        "a1_wasted",
        "a1_eff",
        "reg_solve",
        "reg_wasted",
        "shk_solve",
        "b_early_solve",
        "b_early_wasted",
        "b_solve",
        "b_wasted",
        "b_eff",
        "a_ret_solve",
        "a_ret_wasted",
        "a_ret_eff",
        "noise_weight_ratio",
    ]
    results: Dict[str, Dict] = {}
    seed0_artifacts: Dict = {}

    for arm_name, kwargs in all_arms:
        per_seed: List[Dict] = []
        for s in seeds:
            collect = arm_name == "living_hier_full" and s == seeds[0]
            m = run_single_seed(seed=int(s), collect_traces=collect, **kwargs)
            if collect:
                seed0_artifacts["w_pre_learned"] = m.pop("w_pre_learned")
                seed0_artifacts["traces"] = m.pop("traces")
            per_seed.append(m)

        mean_m = {k: float(np.mean([r[k] for r in per_seed])) for k in metric_keys}
        std_m = {k: float(np.std([r[k] for r in per_seed])) for k in metric_keys}
        results[arm_name] = {
            "config": kwargs,
            "mean": mean_m,
            "std": std_m,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:16s}] "
            f"A1={mean_m['a1_solve']:.3f}(eff={mean_m['a1_eff']:.2f},w={mean_m['a1_wasted']:.2f}) | "
            f"reg={mean_m['reg_solve']:.2f} | "
            f"Shk={mean_m['shk_solve']:.3f} nw={mean_m['noise_weight_ratio']:.3f} | "
            f"B={mean_m['b_solve']:.3f}(eff={mean_m['b_eff']:.2f}) | "
            f"A_ret={mean_m['a_ret_solve']:.3f}(eff={mean_m['a_ret_eff']:.2f})"
        )

    elapsed = time.time() - t0
    payload = {
        "seeds": list(seeds),
        "fault_names": list(FAULT_NAMES),
        "op_names": list(OP_NAMES),
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "arms": results,
        "seed0_living_hier_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({elapsed:.2f}s)")
    return payload


if __name__ == "__main__":
    run_benchmark()
