"""Tests for HierarchicalLivingToolAgent: sandbox DAG, STDP precondition learning, and multi-seed ablations."""

from __future__ import annotations

import inspect

import numpy as np

from fieldmind.living_organism import make_niches
from fieldmind.living_tool_sandbox import (
    TOOL_MAPS,
    HierarchicalLivingToolAgent,
    ToolSandbox,
    run_incident,
    run_single_seed,
)


def test_sandbox_preconditions_and_zero_reward_api() -> None:
    """Sandbox enforces hidden DAG preconditions; agent API has zero reward/DAG/autograd."""
    sb = ToolSandbox("A", np.array([1, 1, 1, 1], dtype=np.float64))
    # restart (3) must be blocked by STALE_BUILD / CONFIG_CORRUPT
    cleared, blocked, _, _ = sb.execute_tool(3)
    assert cleared is None and blocked is True and not sb.healthy()
    # patch_config (1) must be blocked by LOCK_HELD
    cleared, blocked, _, _ = sb.execute_tool(1)
    assert cleared is None and blocked is True

    # Exact optimal 4-step chain unlock(0) -> patch_config(1) -> build(2) -> restart(3)
    for op in (0, 1, 2, 3):
        cleared, blocked, _, _ = sb.execute_tool(op)
        assert cleared == op and blocked is False
    assert sb.healthy()

    # Cluster B has mutated tool ID mapping
    assert TOOL_MAPS["B"] == (1, 0, 3, 2)

    # Zero reward/DAG/label parameters anywhere in HierarchicalLivingToolAgent
    for name in ("__init__", "step_cortex", "select_subgoal_prefrontal", "select_tool", "observe_tool_outcome"):
        sig = inspect.signature(getattr(HierarchicalLivingToolAgent, name))
        for forbidden in ("reward", "true_preconds", "dag", "label", "target_action"):
            assert forbidden not in sig.parameters

    # Pure NumPy state (zero PyTorch tensors / autograd)
    agent = HierarchicalLivingToolAgent(seed=0, cortex_dim=32, d_ctx=8, d_noise=4)
    for arr in (
        agent.state.x,
        agent.state.f,
        agent.state.s,
        agent.p_ext.s,
        agent.p_mot.s,
        agent.p_eff.s,
        agent.w_pre,
        agent.goal_fatigue,
        agent.blocked_trace,
        agent.cleared_trace,
    ):
        assert isinstance(arr, np.ndarray)


def test_stdp_precondition_discovery_and_subgoal_invariance() -> None:
    """Blocked-then-unblocked transitions carve true causal order in w_pre and generalize to unseen subsets."""
    niches, _, _ = make_niches(0)
    rw = np.random.default_rng(123)
    agent = HierarchicalLivingToolAgent(seed=0, use_prefrontal=True)

    for i in range(12):
        f0 = np.array([1, 1, 1, 1], dtype=np.float64) if i % 2 == 0 else np.array([0, 1, 1, 1], dtype=np.float64)
        run_incident(agent, "A", niches["A"], f0, rw, max_steps=14, learn=True)

    # True causal precondition chain discovered with zero diagonal
    assert np.allclose(np.diag(agent.w_pre), 0.0)
    assert agent.w_pre[1, 0] > 0.0
    assert agent.w_pre[2, 1] > 0.0
    assert agent.w_pre[3, 2] > 0.0

    # Full 4-step chain subgoal order: 0 -> 1 -> 2 -> 3
    agent.reset_incident_wm()
    f = np.array([1, 1, 1, 1], dtype=np.float64)
    order = []
    for _ in range(4):
        g = agent.select_subgoal_prefrontal(f, learn=False)
        order.append(g)
        f[g] = 0.0
    assert order == [0, 1, 2, 3]

    # Unseen subset [0, 1, 0, 1]: 1 -> 3
    agent.reset_incident_wm()
    f_sub = np.array([0, 1, 0, 1], dtype=np.float64)
    g1 = agent.select_subgoal_prefrontal(f_sub, learn=False)
    f_sub[g1] = 0.0
    g2 = agent.select_subgoal_prefrontal(f_sub, learn=False)
    assert [g1, g2] == [1, 3]


def test_hierarchical_tool_agent_beats_all_ablations() -> None:
    """Across seeds (0, 1), living_hier_full clears all phases and beats every ablation."""
    seeds = (0, 1)

    def mean_arm(**kwargs) -> dict[str, float]:
        rows = [run_single_seed(seed=s, **kwargs) for s in seeds]
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    full = mean_arm(use_prefrontal=True, use_err_orth=True, use_adaptive=True, hill_release=True)
    flat = mean_arm(use_prefrontal=False, use_err_orth=True, use_adaptive=True, hill_release=True)
    no_eo = mean_arm(use_prefrontal=True, use_err_orth=False, use_adaptive=True, hill_release=True)
    hebb = mean_arm(use_prefrontal=True, use_err_orth=False, use_adaptive=False, hill_release=True)
    rand = mean_arm(is_random=True)

    assert full["a1_solve"] > 0.90
    assert full["a1_eff"] > 0.90
    assert full["reg_solve"] > 0.80
    assert full["shk_solve"] > 0.85
    assert full["b_solve"] > 0.90
    assert full["a_ret_solve"] > 0.85
    assert full["noise_weight_ratio"] < 0.25

    assert full["a1_solve"] - flat["a1_solve"] > 0.35
    assert full["reg_solve"] - flat["reg_solve"] > 0.50
    assert full["b_solve"] - flat["b_solve"] > 0.30

    assert full["a_ret_solve"] - no_eo["a_ret_solve"] > 0.30

    assert full["shk_solve"] - hebb["shk_solve"] > 0.50
    assert full["a_ret_solve"] - hebb["a_ret_solve"] > 0.60

    assert full["a1_solve"] - rand["a1_solve"] > 0.80
