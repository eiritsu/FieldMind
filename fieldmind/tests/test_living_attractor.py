"""Automated tests for the symmetric error-orthogonal Living Attractor Field."""

from __future__ import annotations

import numpy as np
import pytest

from fieldmind.living_attractor import LivingField, LivingParams, LivingState, sample_patterns
from fieldmind.living_behaviors import run_seed, summarize


def test_locality_and_sign_symmetry():
    field, _ = LivingField.random(2025, size=12, mode="living", density=0.45)
    # Disconnect node 0 from nodes 2..11 so strict graph locality can be tested exactly
    mask = field.mask.copy()
    mask[0, 2:] = 0.0
    mask[2:, 0] = 0.0
    mask[0, 1] = 1.0
    mask[1, 0] = 1.0
    w_base = field.w_base * mask
    deg = np.maximum(mask.sum(axis=1), 1.0)
    field = LivingField(w_base=w_base, mask=mask, deg=deg, traits=field.traits, mode="living")

    rng = np.random.default_rng(7)
    f_raw = rng.normal(0, 0.05, (12, 12))
    s_raw = rng.normal(0, 0.05, (12, 12))
    state = LivingState(
        x=rng.normal(0, 0.5, 12),
        a=rng.normal(0, 0.3, 12),
        f=0.5 * (f_raw + f_raw.T) * field.mask,
        s=0.5 * (s_raw + s_raw.T) * field.mask,
    )
    drive = rng.normal(0, 0.8, 12)

    base = field.rate(state, drive)
    assert not np.any(np.diag(base.f))
    assert not np.any(np.diag(base.s))
    np.testing.assert_allclose(base.f, base.f.T, atol=1e-15)
    np.testing.assert_allclose(base.s, base.s.T, atol=1e-15)

    # Global sign symmetry: (-x, -a, -drive) negates (dx, da) and keeps (df, ds) unchanged
    flipped_state = LivingState(-state.x, -state.a, state.f, state.s)
    flipped = field.rate(flipped_state, -drive)
    np.testing.assert_allclose(flipped.x, -base.x, atol=1e-14)
    np.testing.assert_allclose(flipped.a, -base.a, atol=1e-14)
    np.testing.assert_allclose(flipped.f, base.f, atol=1e-14)
    np.testing.assert_allclose(flipped.s, base.s, atol=1e-14)

    # Strict graph locality: perturbing node 0 cannot change edges among non-neighbors 2..11
    x_mod = state.x.copy()
    x_mod[0] += 0.35
    d_mod = drive.copy()
    d_mod[0] -= 0.2
    mod_state = LivingState(x_mod, state.a, state.f, state.s)
    alt = field.rate(mod_state, d_mod)
    np.testing.assert_array_equal(alt.f[2:, 2:], base.f[2:, 2:])
    np.testing.assert_array_equal(alt.s[2:, 2:], base.s[2:, 2:])


def test_mass_conserving_consolidation():
    params = LivingParams(eta_f=0.0, lambda_idle=0.0)
    field, _ = LivingField.random(2026, size=10, mode="living", params=params)
    rng = np.random.default_rng(11)
    f_raw = rng.normal(0, 0.08, (10, 10))
    s_raw = rng.normal(0, 0.04, (10, 10))
    start = LivingState(
        x=rng.normal(0, 0.4, 10),
        a=rng.normal(0, 0.2, 10),
        f=0.5 * (f_raw + f_raw.T) * field.mask,
        s=0.5 * (s_raw + s_raw.T) * field.mask,
    )
    d = field.rate(start, np.zeros(10))
    np.testing.assert_allclose(d.f + d.s, 0.0, atol=1e-15)

    end, _, _ = field.advance(start, 4.0, dt=0.1, drive=None, learn=True)
    np.testing.assert_allclose(end.f + end.s, start.f + start.s, atol=1e-14)


def test_blank_decays_and_learned_self_sustains():
    field, blank = LivingField.random(1001, size=32, mode="living")
    pat = sample_patterns(32, 1, seed=101)[0]

    # Blank network must decay cleanly to rest when drive ceases
    after_pulse, _, _ = field.advance(blank, 1.0, dt=0.1, drive=1.2 * pat, learn=False)
    after_rest_8, _, _ = field.advance(after_pulse, 8.0, dt=0.1, drive=None, learn=False)
    after_rest_30, _, _ = field.advance(after_pulse, 30.0, dt=0.1, drive=None, learn=False)
    assert float(np.sqrt(np.mean(after_rest_8.x ** 2))) < 0.05
    assert float(np.sqrt(np.mean(after_rest_30.x ** 2))) < 1e-3

    # Learned pattern self-sustains and completes 65% uncued units from 35% partial cue
    drives, durs = [], []
    for _ in range(5):
        drives.extend([1.4 * pat, np.zeros(32)])
        durs.extend([1.5, 1.5])
    learned = field.run_episode(blank, drives, durs, dt=0.1, learn=True)
    probe = field.recall_probe(
        learned, pat, cue_frac=0.35, cue_amp=1.2, cue_dur=1.0, free_dur=8.0, dt=0.1,
        rng=np.random.default_rng(9),
    )
    assert probe["alive_norm"] > 0.8
    assert probe["uncued_cos"] > 0.90


@pytest.fixture(scope="module")
def behavior_bundle():
    rows = [run_seed(seed, dt=0.1) for seed in (1001, 1002, 1003)]
    return summarize(rows)


def test_living_behavior_1_recall_and_growth(behavior_bundle):
    liv = behavior_bundle["living"]["exp1"]
    dlt = behavior_bundle["sym_delta_ex"]["exp1"]
    hebb = behavior_bundle["plain_hebb_attractor"]["exp1"]
    pas = behavior_bundle["passive_hebb"]["exp1"]
    frz = behavior_bundle["frozen"]["exp1"]

    assert liv["after_cd_ab"]["alive_norm"] > 0.8
    assert liv["after_cd_ab"]["uncued_cos"] > 0.80
    assert liv["after_cd_cd"]["uncued_cos"] > 0.90
    assert liv["after_ef_ab"]["uncued_cos"] > 0.75
    assert liv["max_sv_ef"] < 1.2

    assert liv["after_cd_ab"]["uncued_cos"] > dlt["after_cd_ab"]["uncued_cos"]
    assert liv["after_cd_ab"]["uncued_cos"] > hebb["after_cd_ab"]["uncued_cos"] + 0.50
    assert liv["after_cd_ab"]["uncued_cos"] > pas["after_cd_ab"]["uncued_cos"] + 0.50
    assert liv["after_cd_cd"]["uncued_cos"] > frz["after_cd_cd"]["uncued_cos"] + 0.50


def test_living_behavior_2_unlabelled_familiarity_and_habituation(behavior_bundle):
    e2 = behavior_bundle["living"]["exp2"]
    assert e2["surprise_ratio"] > 3.0
    assert e2["s_shift_ratio"] > 5.0
    hab = e2["habituation_surprise"]
    assert hab[0] > hab[-1] * 3.0


def test_living_behavior_3_twin_individuality(behavior_bundle):
    e3 = behavior_bundle["living"]["exp3"]
    hebb = behavior_bundle["plain_hebb_attractor"]["exp3"]
    pas = behavior_bundle["passive_hebb"]["exp3"]

    assert e3["shared_uncued_cos"] > 0.90
    assert e3["own_child_uncued_cos"] > 0.90
    assert e3["child_selectivity"] > 0.65
    assert e3["blend_divergence"] > 0.90
    assert e3["childhood_alignment"] > 0.85

    assert e3["own_child_uncued_cos"] > hebb["own_child_uncued_cos"] + 0.50
    assert e3["own_child_uncued_cos"] > pas["own_child_uncued_cos"] + 0.50


def test_dt_invariance():
    s1 = summarize([run_seed(1001, dt=0.1)])["living"]
    s2 = summarize([run_seed(1001, dt=0.05)])["living"]

    assert abs(s1["exp1"]["after_cd_ab"]["uncued_cos"] - s2["exp1"]["after_cd_ab"]["uncued_cos"]) < 0.05
    assert abs(s1["exp1"]["after_cd_cd"]["uncued_cos"] - s2["exp1"]["after_cd_cd"]["uncued_cos"]) < 0.05
    assert abs(s1["exp2"]["surprise_ratio"] - s2["exp2"]["surprise_ratio"]) / max(s1["exp2"]["surprise_ratio"], 1e-6) < 0.15
    assert abs(s1["exp3"]["shared_uncued_cos"] - s2["exp3"]["shared_uncued_cos"]) < 0.05
