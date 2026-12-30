"""Tests for scale-invariant adaptive local capture threshold (adaptive_tag)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS, run_world_a_one
from fieldmind.live_switch_bench import SWITCH_ARMS
from fieldmind.living_attractor import LivingField, LivingParams, LivingState
from fieldmind.scale_stream_bench import load_pure_chinese_embeddings, run_real_chinese_one


def _sparse_disconnected_adaptive(params: LivingParams = ADAPTIVE_PARAMS) -> LivingField:
    field, _ = LivingField.random(2025, size=12, mode="adaptive_tag", density=0.45, params=params)
    mask = field.mask.copy()
    mask[0, 2:] = 0.0
    mask[2:, 0] = 0.0
    mask[0, 1] = 1.0
    mask[1, 0] = 1.0
    w_base = field.w_base * mask
    deg = np.maximum(mask.sum(axis=1), 1.0)
    return LivingField(w_base=w_base, mask=mask, deg=deg, traits=field.traits, params=params, mode="adaptive_tag")


def test_adaptive_tag_locality_symmetry_conservation():
    field = _sparse_disconnected_adaptive()
    rng = np.random.default_rng(31)
    f_raw = rng.normal(0, 0.05, (12, 12))
    s_raw = rng.normal(0, 0.05, (12, 12))
    c_raw = rng.normal(0, 0.05, (12, 12))
    state = LivingState(
        x=rng.normal(0, 0.5, 12),
        a=rng.normal(0, 0.3, 12),
        f=0.5 * (f_raw + f_raw.T) * field.mask,
        s=0.5 * (s_raw + s_raw.T) * field.mask,
        c=0.5 * (c_raw + c_raw.T) * field.mask,
        q=rng.uniform(0.0, 1.5, 12),
        theta_c=rng.uniform(0.05, 0.4, 12),
    )
    drive = rng.normal(0, 0.8, 12)
    base = field.rate(state, drive)
    assert base.theta_c is not None and base.c is not None and base.q is not None
    np.testing.assert_allclose(base.f, base.f.T, atol=1e-15)
    np.testing.assert_allclose(base.s, base.s.T, atol=1e-15)
    np.testing.assert_allclose(base.c, base.c.T, atol=1e-15)

    # Global sign symmetry
    flipped = field.rate(
        LivingState(-state.x, -state.a, state.f, state.s, state.c, state.q, state.theta_c),
        -drive,
    )
    np.testing.assert_allclose(flipped.x, -base.x, atol=1e-14)
    np.testing.assert_allclose(flipped.a, -base.a, atol=1e-14)
    np.testing.assert_allclose(flipped.q, base.q, atol=1e-14)
    np.testing.assert_allclose(flipped.theta_c, base.theta_c, atol=1e-14)
    np.testing.assert_allclose(flipped.f, base.f, atol=1e-14)
    np.testing.assert_allclose(flipped.s, base.s, atol=1e-14)
    np.testing.assert_allclose(flipped.c, base.c, atol=1e-14)

    # Strict graph locality: perturbing node 0 leaves non-neighbors 2..11 bit-identical
    x_mod = state.x.copy()
    x_mod[0] += 0.35
    d_mod = drive.copy()
    d_mod[0] -= 0.25
    alt = field.rate(
        LivingState(x_mod, state.a, state.f, state.s, state.c, state.q, state.theta_c), d_mod
    )
    np.testing.assert_array_equal(alt.x[2:], base.x[2:])
    np.testing.assert_array_equal(alt.a[2:], base.a[2:])
    np.testing.assert_array_equal(alt.q[2:], base.q[2:])
    np.testing.assert_array_equal(alt.theta_c[2:], base.theta_c[2:])
    np.testing.assert_array_equal(alt.f[2:, 2:], base.f[2:, 2:])
    np.testing.assert_array_equal(alt.s[2:, 2:], base.s[2:, 2:])
    np.testing.assert_array_equal(alt.c[2:, 2:], base.c[2:, 2:])

    # Exact mass conservation when eta_tag=0 and lambda_tag=0
    cons_field = _sparse_disconnected_adaptive(replace(ADAPTIVE_PARAMS, eta_tag=0.0, lambda_tag=0.0))
    deriv = cons_field.rate(state, np.zeros(12))
    np.testing.assert_allclose(deriv.f + deriv.s, 0.0, atol=1e-15)
    end, _, _ = cons_field.advance(state, 3.0, dt=0.1, drive=None, learn=True)
    np.testing.assert_allclose(end.f + end.s, state.f + state.s, atol=1e-14)


@pytest.fixture(scope="module")
def zh_embs():
    return load_pure_chinese_embeddings()


def test_adaptive_tag_single_param_dual_world(zh_embs):
    seeds = (1001, 1002)
    avg = lambda rows, k: float(np.mean([r[k] for r in rows]))

    wa_ad = [run_world_a_one(s, "adaptive_tag", ADAPTIVE_PARAMS) for s in seeds]
    wa_ee = [run_world_a_one(s, "single_layer_ee", SWITCH_ARMS["hill_release"]) for s in seeds]
    assert avg(wa_ad, "post_ab") > 0.85
    assert avg(wa_ad, "fk_ds") < 0.65
    assert avg(wa_ad, "post_ab") > avg(wa_ee, "post_ab") + 0.20

    wb_ad = [run_real_chinese_one(zh_embs, s, "adaptive_tag", ADAPTIVE_PARAMS, use_dg=True) for s in seeds]
    wb_30 = [run_real_chinese_one(zh_embs, s, "tag_capture", SWITCH_ARMS["hill_release"], use_dg=True) for s in seeds]
    assert avg(wb_ad, "all_acc") > 0.85
    assert avg(wb_ad, "hold_ok") == 1.0
    assert avg(wb_ad, "live_sw55") > 0.85
    assert avg(wb_ad, "all_acc") > avg(wb_30, "all_acc")


def test_adaptive_tag_dt_invariance(zh_embs):
    a1 = run_world_a_one(1001, "adaptive_tag", ADAPTIVE_PARAMS, dt=0.1)
    a2 = run_world_a_one(1001, "adaptive_tag", ADAPTIVE_PARAMS, dt=0.05)
    assert abs(a1["post_ab"] - a2["post_ab"]) < 0.05
    assert abs(a1["fk_ds"] - a2["fk_ds"]) < 0.08

    b1 = run_real_chinese_one(zh_embs, 1001, "adaptive_tag", ADAPTIVE_PARAMS, use_dg=True, dt=0.1)
    b2 = run_real_chinese_one(zh_embs, 1001, "adaptive_tag", ADAPTIVE_PARAMS, use_dg=True, dt=0.05)
    assert abs(b1["all_acc"] - b2["all_acc"]) <= 0.15
    assert b1["hold_ok"] == 1.0 and b2["hold_ok"] == 1.0
