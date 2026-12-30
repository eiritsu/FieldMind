"""Tests for contradiction-gated local adaptation release and live attractor switching."""

from __future__ import annotations

import numpy as np
import pytest

from fieldmind.live_switch_bench import SWITCH_ARMS, run_seed, summarize
from fieldmind.living_attractor import LivingField, LivingState


def test_hill_release_locality_symmetry_and_bounded_gain():
    params = SWITCH_ARMS["hill_release"]
    field, _ = LivingField.random(2025, size=12, mode="tag_capture", params=params, density=0.45)
    mask = field.mask.copy()
    mask[0, 2:] = 0.0
    mask[2:, 0] = 0.0
    mask[0, 1] = 1.0
    mask[1, 0] = 1.0
    w_base = field.w_base * mask
    deg = np.maximum(mask.sum(axis=1), 1.0)
    field = LivingField(w_base=w_base, mask=mask, deg=deg, traits=field.traits, params=params, mode="tag_capture")

    rng = np.random.default_rng(29)
    f_raw = rng.normal(0, 0.05, (12, 12))
    s_raw = rng.normal(0, 0.05, (12, 12))
    c_raw = rng.normal(0, 0.05, (12, 12))
    state = LivingState(
        x=rng.normal(0, 0.5, 12),
        a=rng.normal(0, 0.3, 12),
        f=0.5 * (f_raw + f_raw.T) * mask,
        s=0.5 * (s_raw + s_raw.T) * mask,
        c=0.5 * (c_raw + c_raw.T) * mask,
        q=rng.uniform(0.0, 2.0, 12),
    )
    drive = rng.normal(0, 0.8, 12)

    base = field.rate(state, drive)
    assert base.q is not None

    # Bounded Hill gate strictly in [0, 1)
    q2 = state.q * state.q
    gate = q2 / (q2 + params.q0_rel * params.q0_rel)
    assert np.all(gate >= 0.0) and np.all(gate < 1.0)

    # Global sign symmetry
    flipped = field.rate(
        LivingState(-state.x, -state.a, state.f, state.s, state.c, state.q), -drive
    )
    np.testing.assert_allclose(flipped.x, -base.x, atol=1e-14)
    np.testing.assert_allclose(flipped.a, -base.a, atol=1e-14)
    np.testing.assert_allclose(flipped.q, base.q, atol=1e-14)
    np.testing.assert_allclose(flipped.f, base.f, atol=1e-14)
    np.testing.assert_allclose(flipped.s, base.s, atol=1e-14)
    np.testing.assert_allclose(flipped.c, base.c, atol=1e-14)

    # Strict graph locality: perturbing node 0 leaves non-neighbors 2..11 bit-identical
    x_mod = state.x.copy()
    x_mod[0] += 0.35
    a_mod = state.a.copy()
    a_mod[0] -= 0.2
    q_mod = state.q.copy()
    q_mod[0] += 0.5
    d_mod = drive.copy()
    d_mod[0] -= 0.25
    alt = field.rate(LivingState(x_mod, a_mod, state.f, state.s, state.c, q_mod), d_mod)
    np.testing.assert_array_equal(alt.x[2:], base.x[2:])
    np.testing.assert_array_equal(alt.a[2:], base.a[2:])
    np.testing.assert_array_equal(alt.q[2:], base.q[2:])
    np.testing.assert_array_equal(alt.f[2:, 2:], base.f[2:, 2:])
    np.testing.assert_array_equal(alt.s[2:, 2:], base.s[2:, 2:])
    np.testing.assert_array_equal(alt.c[2:, 2:], base.c[2:, 2:])


@pytest.fixture(scope="module")
def switch_bundle():
    rows = [run_seed(seed, dt=0.1) for seed in (1001, 1002, 1003)]
    return summarize(rows)


def test_hold_stability_and_jitter_immunity(switch_bundle):
    hill = switch_bundle["hill_release"]
    lin = switch_bundle["linear_release"]
    stat = switch_bundle["static_adapt"]

    assert hill["blank_rms"] < 0.02
    assert hill["hold_D_cos"] > 0.98
    assert hill["hold_alive"] > 0.85
    assert hill["jit05_stay_D"] > 0.95
    assert stat["hold_D_cos"] < 0.60
    assert hill["jit065_stay_D"] > lin["jit065_stay_D"]


def test_live_switching_breaks_inertia(switch_bundle):
    hill = switch_bundle["hill_release"]
    lock = switch_bundle["locked"]

    assert hill["live55"] > 0.90
    assert hill["live45"] > 0.70
    assert hill["live55_after_cd"] > 0.85
    assert hill["live55"] > lock["live55"] + 0.50
    assert hill["live45"] > lock["live45"] + 0.50


def test_continuous_4hop_roaming_without_reset(switch_bundle):
    hill = switch_bundle["hill_release"]
    lock = switch_bundle["locked"]

    assert hill["hop4_mean"] > 0.75
    assert hill["hop4_mean"] > lock["hop4_mean"] + 0.30


def test_unified_fake_shock_non_regression_and_dt_invariance():
    s1 = summarize([run_seed(1001, dt=0.1)])["hill_release"]
    s2 = summarize([run_seed(1001, dt=0.05)])["hill_release"]

    assert s1["fk_ds"] < 0.40
    assert s1["post_ab"] > 0.95
    assert s1["post_cd"] > 0.95
    assert abs(s1["hold_D_cos"] - s2["hold_D_cos"]) < 0.02
    assert abs(s1["live55"] - s2["live55"]) < 0.05
    assert abs(s1["hop4_mean"] - s2["hop4_mean"]) < 0.08
