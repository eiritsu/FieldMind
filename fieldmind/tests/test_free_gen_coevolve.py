"""Tests for BidirectionalLivingCortex: strict locality, dt-invariance, and real Chinese free generation."""

from __future__ import annotations

import numpy as np

from fieldmind.free_gen_coevolve import (
    BidirectionalLivingCortex,
    BridgeParams,
    PlasticBridgeState,
    decode_text,
    encode_text,
    load_chinese_free_gen_dataset,
    run_single_seed,
    step_plastic_bridge,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def test_strict_locality_and_zero_backprop() -> None:
    """Each bridge row updates strictly from its own local error and cortical pre-activity, zero autograd."""
    rng = np.random.default_rng(7)
    n, d = 32, 16
    bp = BridgeParams()

    # 1. Row locality: perturbing err[k] must ONLY change row k of (f, s, c, theta).
    b1 = PlasticBridgeState.zeros(d, n, theta_init=bp.theta_init_sens, dtype=np.float64)
    b2 = PlasticBridgeState.zeros(d, n, theta_init=bp.theta_init_sens, dtype=np.float64)
    pre = rng.normal(size=n)
    err1 = rng.normal(size=d)
    err2 = err1.copy()
    err2[5] += 2.5

    for _ in range(4):
        step_plastic_bridge(b1, pre, err1, dt=0.1, eta=bp.eta_sens, c_floor=bp.c_floor_sens, adaptive=True, params=bp)
        step_plastic_bridge(b2, pre, err2, dt=0.1, eta=bp.eta_sens, c_floor=bp.c_floor_sens, adaptive=True, params=bp)

    other_rows = [i for i in range(d) if i != 5]
    assert np.array_equal(b1.f[other_rows], b2.f[other_rows])
    assert np.array_equal(b1.s[other_rows], b2.s[other_rows])
    assert np.array_equal(b1.c[other_rows], b2.c[other_rows])
    assert np.array_equal(b1.theta[other_rows], b2.theta[other_rows])
    assert np.linalg.norm(b1.f[5] - b2.f[5]) > 1e-2

    # 2. Column locality: perturbing pre[j] must ONLY change column j of (f, s, c).
    c1 = PlasticBridgeState.zeros(d, n, theta_init=bp.theta_init_sens, dtype=np.float64)
    c2 = PlasticBridgeState.zeros(d, n, theta_init=bp.theta_init_sens, dtype=np.float64)
    pre2 = pre.copy()
    pre2[11] += 3.0
    step_plastic_bridge(c1, pre, err1, dt=0.1, eta=bp.eta_sens, c_floor=bp.c_floor_sens, adaptive=True, params=bp)
    step_plastic_bridge(c2, pre2, err1, dt=0.1, eta=bp.eta_sens, c_floor=bp.c_floor_sens, adaptive=True, params=bp)
    other_cols = [j for j in range(n) if j != 11]
    assert np.array_equal(c1.f[:, other_cols], c2.f[:, other_cols])
    assert np.array_equal(c1.s[:, other_cols], c2.s[:, other_cols])
    assert np.array_equal(c1.c[:, other_cols], c2.c[:, other_cols])
    assert np.linalg.norm(c1.f[:, 11] - c2.f[:, 11]) > 1e-2

    # 3. Pure NumPy state (zero PyTorch tensors / autograd graphs).
    cortex = BidirectionalLivingCortex(seed=0, cortex_dim=n, sens_dim=d, l_max=8, vocab_size=10)
    for arr in (
        cortex.state.x,
        cortex.state.f,
        cortex.state.s,
        cortex.p_sens.f,
        cortex.p_sens.s,
        cortex.p_gen.f,
        cortex.p_gen.s,
        cortex.j_lat.f,
        cortex.j_lat.s,
    ):
        assert isinstance(arr, np.ndarray)


def test_dt_invariance_compact() -> None:
    """Halving dt with doubled step count yields consistent bridges, attractors, and decoded text."""
    rng = np.random.default_rng(42)
    n, d, l_max, v_sz = 48, 16, 8, 10
    vocab = ["<EOS>"] + list("甲乙丙丁戊己庚辛壬")
    c2i = {c: i for i, c in enumerate(vocab)}
    texts = ["甲乙丙", "丁戊己庚", "辛壬"]
    ys = [encode_text(t, c2i, l_max, v_sz).reshape(-1) for t in texts]
    vs = []
    for _ in texts:
        vec = rng.normal(size=d)
        vec = (vec - vec.mean())
        vec = vec / np.linalg.norm(vec) * np.sqrt(float(d))
        vs.append(vec)

    def run_with_dt(
        dt: float, mult: int
    ) -> tuple[BidirectionalLivingCortex, list[np.ndarray], list[np.ndarray], list[str]]:
        cortex = BidirectionalLivingCortex(
            seed=3,
            cortex_dim=n,
            sens_dim=d,
            l_max=l_max,
            vocab_size=v_sz,
            vocab=vocab,
        )
        for _ in range(2):
            for v_k, y_k in zip(vs, ys):
                for _ in range(20 * mult):
                    cortex.step(v=v_k, y_obs=y_k, dt=dt, learn=True)
                for _ in range(5 * mult):
                    cortex.step(dt=dt, learn=True)
        for _ in range(15 * mult):
            cortex.step(dt=dt, learn=True)
        xs_out: list[np.ndarray] = []
        ys_out: list[np.ndarray] = []
        gs_out: list[str] = []
        for v_k in vs:
            xk, _, _, yk, gk = cortex.infer_from_sensory(
                v_k,
                steps=30 * mult,
                hold_steps=10 * mult,
                dt=dt,
            )
            xs_out.append(xk)
            ys_out.append(yk)
            gs_out.append(gk)
        return cortex, xs_out, ys_out, gs_out

    c1, xs1, ys1, gs1 = run_with_dt(0.1, 1)
    c2, xs2, ys2, gs2 = run_with_dt(0.05, 2)

    assert _cosine(c1.p_sens.effective().ravel(), c2.p_sens.effective().ravel()) > 0.95
    assert _cosine(c1.p_gen.effective().ravel().astype(np.float64), c2.p_gen.effective().ravel().astype(np.float64)) > 0.95
    for x1, x2 in zip(xs1, xs2):
        assert _cosine(x1, x2) > 0.95
    for y1, y2 in zip(ys1, ys2):
        assert _cosine(y1.ravel(), y2.ravel()) > 0.98
    assert gs1 == gs2 == texts
    assert all(isinstance(g, str) for g in gs1)
    # Round-trip encode/decode sanity
    assert decode_text(encode_text(texts[0], c2i, l_max, v_sz), vocab) == texts[0]


def test_bidirectional_free_gen_beats_ablations_on_real_chinese() -> None:
    """On real 6-topic Chinese corpus, pc_adaptive_hill achieves full free gen and beats all ablations."""
    ds = load_chinese_free_gen_dataset()
    full = run_single_seed(ds, seed=0, use_pc=True, use_adaptive=True, hill_release=True)
    locked = run_single_seed(ds, seed=0, use_pc=True, use_adaptive=True, hill_release=False)
    ff = run_single_seed(ds, seed=0, use_pc=False, use_adaptive=True, hill_release=True)
    hebb = run_single_seed(ds, seed=0, use_pc=True, use_adaptive=False, hill_release=True)

    assert full["x_norm_hold"] > 8.0
    assert full["w1_keep_cos"] > 0.80
    assert full["char_acc"] > 0.92
    assert full["exact_match"] > 0.65
    assert full["len_match"] > 0.90
    assert full["sensory_recon_cos"] > 0.80
    assert full["denoise_gain"] > 0.12
    assert full["lat_gain"] > 0.15
    assert full["infill_prefix_acc"] > 0.95
    assert full["infill_exact"] > 0.80
    assert full["live_switch_exact"] > 0.80
    assert full["live_edit_exact"] > 0.80
    assert full["live_switch_q_ratio"] > 1.8
    assert full["live_edit_q_ratio"] > 1.8

    assert full["exact_match"] - ff["exact_match"] > 0.40
    assert full["denoise_gain"] - ff["denoise_gain"] > 0.20
    assert full["infill_exact"] - ff["infill_exact"] > 0.40

    assert full["exact_match"] - hebb["exact_match"] > 0.40
    assert full["w1_keep_cos"] - hebb["w1_keep_cos"] > 0.30
    assert full["denoise_gain"] - hebb["denoise_gain"] > 0.30

    assert full["live_switch_exact"] > locked["live_switch_exact"]
