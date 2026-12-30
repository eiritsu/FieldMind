"""Tests for the closed-loop LivingOrganism: zero backprop, error-orthogonal theorem, dt-invariance, and 4 living behaviors."""

from __future__ import annotations

import inspect

import numpy as np

from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_organism import (
    EFFECT_TABLES,
    LivingOrganism,
    encode_delta_bio,
    encode_motor,
    make_niches,
    run_single_seed,
    step_error_orthogonal_bridge,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def test_zero_backprop_and_error_orthogonal_invariance() -> None:
    """Pure NumPy state, zero reward API, exact `(err @ pre^T) @ v == 0` theorem, and row-locality."""
    # 1. Zero reward parameters anywhere in LivingOrganism public methods.
    for method_name in ("__init__", "step_cortex", "select_action_active_inference", "experience_consequence"):
        sig = inspect.signature(getattr(LivingOrganism, method_name))
        assert "reward" not in sig.parameters
        assert "label" not in sig.parameters
        assert "target_action" not in sig.parameters

    # 2. Pure NumPy state (zero PyTorch tensors / autograd graphs).
    org = LivingOrganism(seed=0, cortex_dim=32, d_ctx=8, d_noise=4)
    for arr in (
        org.state.x,
        org.state.f,
        org.state.s,
        org.p_ext.f,
        org.p_ext.s,
        org.p_mot.f,
        org.p_mot.s,
        org.p_eff.f,
        org.p_eff.s,
        org.s_thal,
        org.m_fatigue,
    ):
        assert isinstance(arr, np.ndarray)

    # 3. Exact Error-Orthogonal Cross-Cortical Theorem:
    # For any symmetric W_s with consolidated eigenvector v (W_s @ v = v),
    # pre = x - W_s @ x satisfies outer(err, pre) @ v == 0 for arbitrary x and err.
    rng = np.random.default_rng(19)
    n, d = 16, 6
    v = rng.choice([-1.0, 1.0], size=n).astype(np.float64)
    v /= np.linalg.norm(v)
    w_s = np.outer(v, v)
    assert np.allclose(w_s @ v, v, atol=1e-12)
    x = rng.normal(size=n)
    err = rng.normal(size=d)
    pre = x - (w_s @ x)
    delta_p = np.outer(err, pre)
    assert float(np.linalg.norm(delta_p @ v)) < 1e-12

    # 4. Row-locality of step_error_orthogonal_bridge on a single write step.
    bp = BridgeParams()
    b1 = PlasticBridgeState.zeros(d, n, theta_init=0.25)
    b2 = PlasticBridgeState.zeros(d, n, theta_init=0.25)
    err2 = err.copy()
    err2[2] += 3.0
    step_error_orthogonal_bridge(b1, pre, err, dt=0.1, eta=3.6, c_floor=0.80, adaptive=True, params=bp)
    step_error_orthogonal_bridge(b2, pre, err2, dt=0.1, eta=3.6, c_floor=0.80, adaptive=True, params=bp)
    other = [i for i in range(d) if i != 2]
    assert np.array_equal(b1.f[other], b2.f[other])
    assert float(np.linalg.norm(b1.f[2] - b2.f[2])) > 1e-2


def test_dt_invariance_organism() -> None:
    """Halving dt with doubled steps yields closely matching bridges and recurrent slow skeleton."""
    niches, d_ctx, d_noise = make_niches(5, d_ctx=8, d_noise=4)
    ext_a = np.concatenate([niches["A"], np.zeros(d_noise)])
    ext_b = np.concatenate([niches["B"], np.zeros(d_noise)])

    def run(dt: float, mult: int) -> LivingOrganism:
        org = LivingOrganism(seed=2, cortex_dim=48, d_ctx=d_ctx, d_noise=d_noise)
        for nm, ext in (("A", ext_a), ("B", ext_b)):
            for m in range(4):
                mot = encode_motor(m)
                eff = encode_delta_bio(EFFECT_TABLES[nm][m])
                for _ in range(18 * mult):
                    org.step_cortex(ext=ext, mot=mot, eff=eff, dt=dt, learn=True)
                for _ in range(4 * mult):
                    org.step_cortex(dt=dt, learn=True)
        # Include deterministic zero-noise sleep consolidation steps
        for _ in range(30 * mult):
            org.step_cortex(dt=dt, learn=True, sleep=True, noise_std=0.0, g_adapt_override=2.55)
        return org

    o1 = run(0.1, 1)
    o2 = run(0.05, 2)

    assert _cosine(o1.p_ext.effective().ravel(), o2.p_ext.effective().ravel()) > 0.95
    assert _cosine(o1.p_mot.effective().ravel(), o2.p_mot.effective().ravel()) > 0.95
    assert _cosine(o1.p_eff.effective().ravel(), o2.p_eff.effective().ravel()) > 0.95
    assert _cosine(o1.state.s.ravel(), o2.state.s.ravel()) > 0.95


def test_four_living_behaviors_and_ablations() -> None:
    """Verify all 4 emergent behaviors across seeds (0, 1) and clear margin over ablations & random."""
    seeds = (0, 1)

    def mean_arm(**kwargs) -> dict[str, float]:
        rows = [run_single_seed(seed=s, **kwargs) for s in seeds]
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    full = mean_arm(use_pc=True, use_adaptive=True, hill_release=True, use_err_orth=True)
    no_eo = mean_arm(use_pc=True, use_adaptive=True, hill_release=True, use_err_orth=False)
    hebb = mean_arm(use_pc=True, use_adaptive=False, hill_release=True, use_err_orth=False)
    rand = mean_arm(is_random=True)

    # Behavior 1: Autonomous zero-reward survival
    assert full["a1_opt"] > 0.90
    assert full["a1_distress"] < 0.35
    assert rand["a1_opt"] < 0.40
    assert rand["a1_distress"] > 0.60
    assert full["a1_opt"] > hebb["a1_opt"]

    # Behavior 2: Spontaneous thought & mass-conserving SWR consolidation (Dreaming vs Coma)
    assert full["dream_visited"] >= 3.0
    assert full["dream_hops"] >= 2.0
    assert full["dream_acc"] >= full["coma_acc"]
    assert full["dream_pmot_s_norm"] > full["coma_pmot_s_norm"]

    # Behavior 3: Causal inversion self-healing + zero-shot old-self preservation
    assert full["b_opt"] > 0.90
    assert full["a_ret_opt"] > 0.80
    assert full["a_ret_opt"] - no_eo["a_ret_opt"] > 0.15
    assert full["a_ret_opt"] - hebb["a_ret_opt"] > 0.50

    # Behavior 4: Flashing distractor & brief fake-shock immunity
    assert full["shk_opt"] > 0.90
    assert full["noise_weight_ratio"] < 0.18
    assert full["shk_opt"] - hebb["shk_opt"] > 0.40
    assert full["noise_weight_ratio"] < hebb["noise_weight_ratio"]
