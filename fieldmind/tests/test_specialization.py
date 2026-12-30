"""Causal and numerical checks on real trajectories; no saved reports needed."""

from dataclasses import replace

import numpy as np
import pytest

from fieldmind.collective import Network
from fieldmind.heterogeneity import Traits, VariableNetwork
from fieldmind.specialization import (
    COHORTS, FRESH, HALF, UNITS, VIEWS, amplitudes, assay, continue_history,
    cuts, discover, experience, experiment, fork, intervention, uniform_probe, world,
)


@pytest.fixture
def setup():
    base, start = Network.random(117, size=UNITS)
    net = VariableNetwork(base.base, base.contacts, traits=Traits.draw(UNITS, 731))
    return net, start, world(219)


def test_random_constructor_preserves_the_paired_graph():
    graph, a = Network.random(719, size=12, density=0.4)
    varied, b = VariableNetwork.random(719, size=12, density=0.4)
    np.testing.assert_array_equal(graph.base, varied.base)
    np.testing.assert_array_equal(a.x, b.x)
    assert varied.traits.response.shape == (12,) and np.ptp(varied.traits.response) > 0


def test_traits_are_continuous_centered_and_valid(setup):
    net, _, _ = setup
    for v in vars(net.traits).values():
        assert v.mean() == pytest.approx(1.0)
        assert 0.6 <= v.min() < v.max() <= 1.4
        assert len(np.unique(v)) == UNITS
    with pytest.raises(ValueError):
        Traits.draw(UNITS, 18, 1.0)
    with pytest.raises(ValueError):
        replace(net, traits=replace(net.traits, response=np.zeros(UNITS)))


def test_no_heterogeneity_is_original_model(setup):
    net, start, w = setup
    original = Network(net.base, net.contacts)
    uniform = replace(net, traits=Traits.draw(UNITS, 80, width=0))
    ref, y = original.advance(start, 6, dt=0.125, drive=w.stream[0])
    actual, z = uniform.advance(start, 6, dt=0.125, drive=w.stream[0])
    np.testing.assert_array_equal(y, z)
    for key, value in vars(ref).items():
        np.testing.assert_array_equal(value, getattr(actual, key))
    cut = replace(uniform, law=replace(net.law, coupling=0.0))
    assert np.ptp(uniform_probe(cut, start, 0.125)) == 0
    assert np.ptp(uniform_probe(replace(cut, traits=net.traits), start, 0.125)) > 0


def test_traits_scale_local_derivatives_only(setup):
    net, start, w = setup
    s, _ = net.advance(start, 2, dt=0.125)
    rate = net.rate(s, w.stream[1])
    scalars = net.traits.plasticity.copy()
    scalars[3] *= 2
    alt = replace(net, traits=replace(net.traits, plasticity=scalars)).rate(s, w.stream[1])
    np.testing.assert_array_equal(rate.x, alt.x)
    np.testing.assert_array_equal(rate.a, alt.a)
    for a, b in ((rate.w, alt.w), (rate.b, alt.b)):
        expected = a.copy()
        expected[3] *= 2
        np.testing.assert_array_equal(expected, b)


def test_observation_splits_and_equal_dose(setup):
    _, _, w = setup
    assert not (set(COHORTS["first"]) & set(COHORTS["repeat"]))
    assert not (set(FRESH) & set(sum(COHORTS.values(), ())))
    assert len(np.unique(np.r_[w.ports, w.candidates, w.observers])) == UNITS
    for d in (w.stream, w.scrambled, w.discover, w.test):
        assert not d[:, np.r_[w.candidates, w.observers]].any()
        np.testing.assert_allclose((d**2).sum(1), 1.2**2 * 8)
    for d in (w.stream, w.scrambled):
        np.testing.assert_allclose(d.reshape(-1, 4, UNITS).sum(1), 0, atol=1e-14)
    assert not np.array_equal(w.stream, w.scrambled)
    assert len(np.unique(np.r_[w.discover, w.test], axis=0)) == 4 * VIEWS


@pytest.mark.parametrize("live", [False, True])
def test_batch_cut_matches_serial_frozen_trajectory(setup, live):
    net, start, w = setup
    s, _ = net.advance(start, 7, dt=0.125)
    v = w.test[0]
    emit = np.ones((2, UNITS))
    emit[1, w.candidates[:3]] = 0
    before = {k: v.copy() for k, v in vars(s).items()}
    actual = net.probe(s, v[None], emit, 0.125, live=live)
    options = dict(dt=0.125, learn_edges=False, learn_gain=False)
    for i, mask in enumerate(emit):
        # Remove sender columns in BOTH the fixed and learned connections.
        clone = replace(net, base=net.base * mask)
        x, a = (s.x, s.a) if live else (0 * s.x, 0 * s.a)
        initial = replace(s, w=s.w * mask, x=x, a=a)
        mid, p = clone.advance(initial, 1, drive=v, **options)
        _, q = clone.advance(mid, 5, **options)
        _, blank = clone.advance(initial, 6, **options)
        np.testing.assert_allclose(actual[i, :, 0], np.r_[p[1:], q[1:]] - blank[1:], atol=1e-12)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(s, name), value)


def test_probes_have_no_future_information_or_exposure_leakage(setup):
    net, s, w = setup
    after, _ = net.advance(s, 6, dt=0.125)
    altered = replace(w, test=0 * w.test)
    ids, early = discover(net, after, w, 0.125)
    other_ids, other = discover(net, after, altered, 0.125)
    np.testing.assert_array_equal(other_ids, ids)
    np.testing.assert_array_equal(other, early)
    assert set(ids.ravel()) <= set(w.candidates)
    x = np.zeros((1, 48, 2 * VIEWS, UNITS))
    x[:, :8] = 1
    assert not amplitudes(x).any()
    x[:, 8:, :VIEWS] = 2
    np.testing.assert_array_equal(amplitudes(x)[0, 0], np.full(UNITS, 2))
    assert not amplitudes(x)[0, 1].any()


def test_every_cut_has_exactly_one_complement():
    groups = np.array([[2, 5, 9], [11, 18, 25]])
    emit, ids = cuts(groups)
    assert emit[0].all() and len(np.unique(emit[1:], axis=0)) == 20
    np.testing.assert_array_equal(ids[[0, -1]], groups)
    assert np.all((emit[1:] == 0).sum(1) == 3)
    assert np.all((emit[1:] + emit[:0:-1])[:, groups.ravel()] == 1)
    with pytest.raises(ValueError):
        cuts(np.stack([groups[0], groups[0]]))


def test_global_damage_does_not_count_as_double_dissociation():
    y = np.ones((21, 2, 4))
    y[1:] *= 0.5
    observers = np.arange(4)
    assert intervention(y, observers)[0]["crossed"] == 0
    y[1, 1] = 1
    y[-1, 0] = 1
    stats, _, margins = intervention(y, observers)
    assert stats["crossed_002"] == 1 and stats["specificity"] > 0
    assert stats["random_crossed_002"] == pytest.approx(1 / 20)
    assert margins[0] > 0 > margins[-1]
    assert intervention(y[:, ::-1], observers)[0]["crossed"] == 0


def test_experience_can_be_forked_without_changing_the_past(setup):
    net, s, w = setup
    mid, end = experience(net, s, w.stream, w.gaps, 0.125)
    args = (net, mid, w.stream[HALF:], w.gaps[HALF:], 0.125)
    frozen = continue_history(*args, edges=False, gain=False)
    just_gain = continue_history(*args, edges=False)
    just_edges = continue_history(*args, gain=False)
    np.testing.assert_array_equal(frozen.w, just_gain.w)
    np.testing.assert_array_equal(frozen.b, just_edges.b)
    assert not np.array_equal(frozen.w, just_edges.w)
    assert not np.array_equal(frozen.b, just_gain.b)
    np.testing.assert_array_equal(end.x, continue_history(*args).x)
    chosen = discover(net, mid, w, 0.125)
    assert assay(net, frozen, w, 0.125, *chosen) == assay(net, mid, w, 0.125, *chosen)


def test_primary_and_followup_share_the_identical_learned_arm():
    a = experiment(791, 0.125)["metrics"]["learned"]
    b = fork(791, 0.125)["metrics"]["both"]
    assert b == {k: a[k] for k in b}
