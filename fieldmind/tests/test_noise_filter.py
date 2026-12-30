"""Tests for high-noise and transient fake-shock filtering cascades."""

from __future__ import annotations

import numpy as np
import pytest

from fieldmind.living_attractor import LivingField, LivingParams, LivingState
from fieldmind.noise_filter_bench import run_seed, summarize


def _sparse_disconnected_field(mode: str, params: LivingParams = LivingParams()) -> LivingField:
    field, _ = LivingField.random(2025, size=12, mode=mode, density=0.45, params=params)
    mask = field.mask.copy()
    mask[0, 2:] = 0.0
    mask[2:, 0] = 0.0
    mask[0, 1] = 1.0
    mask[1, 0] = 1.0
    w_base = field.w_base * mask
    deg = np.maximum(mask.sum(axis=1), 1.0)
    return LivingField(w_base=w_base, mask=mask, deg=deg, traits=field.traits, params=params, mode=mode)


def test_tag_capture_and_gated_locality_symmetry_conservation():
    rng = np.random.default_rng(19)
    f_raw = rng.normal(0, 0.05, (12, 12))
    s_raw = rng.normal(0, 0.05, (12, 12))
    c_raw = rng.normal(0, 0.05, (12, 12))
    drive = rng.normal(0, 0.8, 12)

    for mode in ("gated_cascade", "tag_capture"):
        field = _sparse_disconnected_field(mode)
        state = LivingState(
            x=rng.normal(0, 0.5, 12),
            a=rng.normal(0, 0.3, 12),
            f=0.5 * (f_raw + f_raw.T) * field.mask,
            s=0.5 * (s_raw + s_raw.T) * field.mask,
            c=(0.5 * (c_raw + c_raw.T) * field.mask) if mode == "tag_capture" else None,
        )
        base = field.rate(state, drive)
        assert not np.any(np.diag(base.f))
        assert not np.any(np.diag(base.s))
        np.testing.assert_allclose(base.f, base.f.T, atol=1e-15)
        np.testing.assert_allclose(base.s, base.s.T, atol=1e-15)
        if mode == "tag_capture":
            assert base.c is not None
            assert not np.any(np.diag(base.c))
            np.testing.assert_allclose(base.c, base.c.T, atol=1e-15)

        flipped = field.rate(
            LivingState(-state.x, -state.a, state.f, state.s, state.c), -drive
        )
        np.testing.assert_allclose(flipped.x, -base.x, atol=1e-14)
        np.testing.assert_allclose(flipped.a, -base.a, atol=1e-14)
        np.testing.assert_allclose(flipped.f, base.f, atol=1e-14)
        np.testing.assert_allclose(flipped.s, base.s, atol=1e-14)
        if mode == "tag_capture":
            np.testing.assert_allclose(flipped.c, base.c, atol=1e-14)

        x_mod = state.x.copy()
        x_mod[0] += 0.35
        d_mod = drive.copy()
        d_mod[0] -= 0.2
        alt = field.rate(LivingState(x_mod, state.a, state.f, state.s, state.c), d_mod)
        np.testing.assert_array_equal(alt.f[2:, 2:], base.f[2:, 2:])
        np.testing.assert_array_equal(alt.s[2:, 2:], base.s[2:, 2:])
        if mode == "tag_capture":
            np.testing.assert_array_equal(alt.c[2:, 2:], base.c[2:, 2:])

    # Exact mass conservation in tag_capture when eta_tag=0 and lambda_tag=0
    cons_params = LivingParams(eta_tag=0.0, lambda_tag=0.0)
    cons_field = _sparse_disconnected_field("tag_capture", params=cons_params)
    start = LivingState(
        x=rng.normal(0, 0.4, 12),
        a=rng.normal(0, 0.2, 12),
        f=0.5 * (f_raw + f_raw.T) * cons_field.mask,
        s=0.5 * (s_raw + s_raw.T) * cons_field.mask,
        c=0.5 * (c_raw + c_raw.T) * cons_field.mask,
    )
    deriv = cons_field.rate(start, np.zeros(12))
    np.testing.assert_allclose(deriv.f + deriv.s, 0.0, atol=1e-15)
    end, _, _ = cons_field.advance(start, 4.0, dt=0.1, drive=None, learn=True)
    np.testing.assert_allclose(end.f + end.s, start.f + start.s, atol=1e-14)


@pytest.fixture(scope="module")
def filter_bundle():
    rows = [run_seed(seed, dt=0.1) for seed in (1001, 1002, 1003)]
    return summarize(rows)


def test_fake_shock_storm_filtering(filter_bundle):
    ee = filter_bundle["single_layer_ee"]["stress1"]
    lin = filter_bundle["living"]["stress1"]
    tc = filter_bundle["tag_capture"]["stress1"]

    assert tc["fake_s_pollution"] < ee["fake_s_pollution"] * 0.50
    assert tc["fake_s_pollution"] < lin["fake_s_pollution"] * 0.60
    assert tc["post_ab"] > 0.90
    assert tc["post_cd"] > 0.95
    assert tc["post_ab"] > ee["post_ab"] + 0.15
    assert tc["post_ab"] > lin["post_ab"] + 0.15


def test_high_noise_filtering(filter_bundle):
    ee = filter_bundle["single_layer_ee"]["stress2"]
    tc = filter_bundle["tag_capture"]["stress2"]

    assert tc["hn_ab"] > ee["hn_ab"] + 0.25
    assert tc["hn_cd"] > 0.90
    assert tc["hn_noise_sv"] < ee["hn_noise_sv"]


def test_cluttered_world_interleaved_flashes(filter_bundle):
    ee = filter_bundle["single_layer_ee"]["stress3"]
    tc = filter_bundle["tag_capture"]["stress3"]

    assert tc["clutter_ab"] > 0.80
    assert tc["clutter_cd"] > 0.90
    assert tc["clutter_ab"] > ee["clutter_ab"]
    assert tc["clutter_fake_imprint"] < 0.25


def test_tag_capture_dt_invariance():
    s1 = summarize([run_seed(1001, dt=0.1)])["tag_capture"]
    s2 = summarize([run_seed(1001, dt=0.05)])["tag_capture"]

    rel_fk = abs(s1["stress1"]["fake_s_pollution"] - s2["stress1"]["fake_s_pollution"]) / max(
        s1["stress1"]["fake_s_pollution"], 1e-6
    )
    assert rel_fk < 0.15
    assert abs(s1["stress1"]["post_ab"] - s2["stress1"]["post_ab"]) < 0.05
    assert abs(s1["stress1"]["post_cd"] - s2["stress1"]["post_cd"]) < 0.05
    assert abs(s1["stress2"]["hn_ab"] - s2["stress2"]["hn_ab"]) < 0.10
