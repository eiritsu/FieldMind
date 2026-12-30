"""Mechanism tests run actual trajectories, without consulting reports."""

from dataclasses import replace

import numpy as np
import pytest

from fieldmind.collective import Dynamics, Network
from fieldmind.collective_lab import (
    FROZEN, GAPS, REPLICATION, SEEDS, correlation, expose, exposure_effects,
    factorial, groups, heldout_gap, order_effects, patterns,
    probe_gap, pulse, readout, resolution, summarize, transplant,
)
from fieldmind.collective_units import mixed, responses


@pytest.fixture
def initial():
    return Network.random(88, size=16)


def test_graph_is_local_and_has_no_self_edges(initial):
    net, s = initial
    excited = s.x.copy()
    excited[0] += 0.4
    other = replace(s, x=excited)
    zero = np.zeros_like(s.x)
    before, after = net.rate(s, zero), net.rate(other, zero)
    distant = net.contacts[:, 0] == 0
    distant[0] = False
    assert distant.any() and (net.contacts[:, 0] > 0).any()
    np.testing.assert_array_equal(before.x[distant], after.x[distant])
    np.testing.assert_array_equal(before.w[1:, 1:], after.w[1:, 1:])
    assert not net.base.diagonal().any()
    learned, _ = net.advance(s, 6, dt=0.125)
    assert not learned.w[net.contacts == 0].any()
    assert learned.w.any() and learned.b.any()


def test_resume_is_exact_and_start_is_unchanged(initial):
    net, s = initial
    clone = {key: x.copy() for key, x in vars(s).items()}
    one, path = net.advance(s, 8, dt=0.125)
    mid, a = net.advance(s, 3, dt=0.125)
    two, b = net.advance(mid, 5, dt=0.125)
    np.testing.assert_array_equal(path, np.concatenate((a, b[1:])))
    for name, value in vars(s).items():
        np.testing.assert_array_equal(value, clone[name])
        np.testing.assert_array_equal(getattr(one, name), getattr(two, name))


def test_disconnect_stops_influence_even_during_learning(initial):
    net, s = initial
    isolated = replace(net, law=replace(net.law, coupling=0))
    v = np.zeros_like(s.x)
    v[0] = 1
    for system, connected in [(net, True), (isolated, False)]:
        _, p = pulse(system, s, v, 0.125, 3)
        _, q = pulse(system, s, -v, 0.125, 3)
        assert not np.array_equal(p[:, 0], q[:, 0])
        assert np.array_equal(p[:, 1:], q[:, 1:]) is not connected


def test_equal_dose_and_disjoint_identity(initial):
    _, s = initial
    v = np.stack(patterns(9, s.x.size))
    assert np.all((v != 0) == (v[0] != 0))
    np.testing.assert_allclose(v @ v.T, np.eye(3) * 8 * 1.2**2, atol=1e-12)
    assert np.allclose(v.sum(1), 0)


def test_freezing_preserves_learned_state_and_transplant_is_selective(initial):
    net, s = initial
    a, b, probe = patterns(89, s.x.size)
    left = expose(net, s, (a,) * len(GAPS), 0.125)
    right = expose(net, s, (b,) * len(GAPS), 0.125)
    moved = transplant(s, left)
    np.testing.assert_array_equal(moved.x, s.x)
    np.testing.assert_array_equal(moved.a, s.a)
    frozen, _ = net.advance(moved, 4, dt=0.125, **FROZEN)
    np.testing.assert_array_equal(frozen.w, left.w)
    np.testing.assert_array_equal(frozen.b, left.b)
    assert probe_gap(net, moved, transplant(s, right), probe, 0.125) > 0
    assert not readout(net, moved, np.zeros_like(probe), 0.125).any()
    gain_off, _ = net.advance(s, 2, dt=0.125, learn_gain=False)
    edge_off, _ = net.advance(s, 2, dt=0.125, learn_edges=False)
    assert gain_off.w.any() and not gain_off.b.any()
    assert not edge_off.w.any() and edge_off.b.any()


def test_history_difference_vanishes_when_parameters_cannot_change(initial):
    net, s = initial
    hist, gain = order_effects(net, s, patterns(121, s.x.size), 0.125, **FROZEN)
    assert all(v == 0 for v in hist.values())
    assert gain["gain_shift"] == 0


def test_partitions_are_only_readouts():
    y = np.arange(24, dtype=float)
    corr = correlation(np.stack([y, y, -y, -y], axis=1))
    ids = groups(corr)
    assert ids[0] == ids[1] and ids[2] == ids[3] and ids[0] != ids[2]
    assert heldout_gap(ids, corr) > 1.9
    assert heldout_gap(ids, np.eye(4)) == 0
    assert heldout_gap(np.zeros(4), corr) == 0
    assert not correlation(np.ones((10, 4))).any()


def test_midpoint_refinement_follows_same_physical_time(initial):
    net, s = initial
    paths = [net.advance(s, 4, dt=h)[1] for h in (0.125, 0.0625, 0.03125)]
    coarse = np.abs(paths[0] - paths[1][::2]).max()
    fine = np.abs(paths[1] - paths[2][::2]).max()
    assert 0 < fine < 0.4 * coarse


def test_empty_strata_and_paired_resolution():
    a = [{"probe": {"delta": -2, "rare": None}}, {"probe": {"delta": 1, "rare": None}}]
    b = [{"probe": {"delta": -1, "rare": 3}}, {"probe": {"delta": 0, "rare": 1}}]
    summary = summarize(a)["probe"]
    assert summary["rare"] == {"n": 0}
    assert summary["delta"]["positive"] == 1
    delta = resolution(a, b)["probe"]
    assert delta["delta"]["median"] == 1
    assert delta["rare"]["n"] == 0


def test_unit_aggregation_and_identical_drive_symmetry(initial):
    net, s = initial
    stimuli = patterns(67, s.x.size)
    unit = responses(net, s, stimuli, 0.125)
    _, rep, _ = exposure_effects(net, s, stimuli, 0.125)
    assert unit["whole_network_delta"] == pytest.approx(-rep["attenuation"])
    for group in unit["groups"]:
        v = stimuli[0 if group["pattern"] == "A" else 1]
        assert len(group["units"]) == 4
        assert np.all(v[group["units"]] == group["external_drive"])
        np.testing.assert_allclose(np.subtract(group["after"], group["before"]), group["delta"])
    same = replace(s, x=np.full_like(s.x, s.x.mean()))
    cut = replace(net, law=replace(net.law, coupling=0.0))
    for group in responses(cut, same, stimuli, 0.125)["groups"]:
        assert np.ptp(group["delta"]) == 0


def test_no_mixing_across_groups_or_below_margin():
    assert not mixed(np.array([0.01, -0.03]), 0.02)
    assert not mixed(np.array([0.03, 0.04]), 0.02)
    assert mixed(np.array([0.03, -0.04]), 0.02)


def test_independent_replication_contrasts():
    assert set(SEEDS).isdisjoint(REPLICATION)
    row = factorial(341, 0.125)
    for x in row.values():
        assert x["interaction"] == pytest.approx(x["gain_effect_edges_on"] - x["gain_effect_edges_off"])


def test_unsafe_numerical_inputs_are_rejected(initial):
    net, s = initial
    with pytest.raises(ValueError):
        Dynamics(tau_trace=0)
    with pytest.raises(ValueError):
        net.advance(s, 1, dt=0.3)
    with pytest.raises(ValueError):
        net.advance(s, 1, dt=0.125, drive=np.full_like(s.x, np.nan))
