"""Tests use trajectories and known counterfactuals, not stored experiment files."""

from dataclasses import replace

import numpy as np
import pytest

from fieldmind.edge_attribution import SplitNetwork, decompose
from fieldmind.specialization import HALF, UNITS, assay, continue_history, discover, world
from fieldmind.synapse import ARMS, Field, mobility, prefix, tile
from fieldmind.synapse_lab import (
    corr, geometry, lesions, new_patterns, novel_preference, score, swap_back, transfer,
)


@pytest.fixture(scope="module")
def sample():
    net, s = SplitNetwork.random(343)
    w = world(343)
    mid, aux = prefix(net, s, w.stream[:HALF], w.gaps[:HALF], 0.125)
    return net, s, w, mid, aux


def test_four_way_split_local_derivatives(sample):
    net, _, w, mid, _ = sample
    u = w.stream[1]
    d = {(h, l): replace(net, write=h, leak=l).rate(mid, u)
         for h in (False, True) for l in (False, True)}
    np.testing.assert_allclose(d[1, 1].w, d[1, 0].w + d[0, 1].w, atol=1e-15)
    np.testing.assert_array_equal(d[0, 0].w, 0)
    np.testing.assert_array_equal(d[1, 1].b, d[0, 0].b)
    np.testing.assert_array_equal(d[1, 1].x, d[0, 0].x)
    step = 0.125
    leaked, _ = replace(net, write=False).advance(mid, 4, dt=step)
    decay = net.traits.plasticity[:, None] * step / net.law.tau_edge
    np.testing.assert_allclose(leaked.w, mid.w * (1 - decay + 0.5 * decay**2)**32, atol=1e-14)


def test_order_averaging_keeps_interaction():
    r = decompose({k: {"y": v} for k, v in zip(("off", "write", "leak", "both"), (8, 4, 6, 4))}, "y")
    assert r == {"write_loss": 3, "leak_loss": 1, "loss": 4, "interaction_on_outcome": 2}


def test_shadow_variables_do_not_touch_prefix(sample):
    net, s, w, mid, aux = sample
    ref = continue_history(net, s, w.stream[:HALF], w.gaps[:HALF], 0.125)
    for k, v in vars(ref).items():
        np.testing.assert_array_equal(v, getattr(mid, k))
    assert np.any(aux.slow) and not np.array_equal(aux.slow, mid.w)
    assert (aux.moment >= 0).all() and not aux.consistency[net.contacts == 0].any()


def test_original_and_frozen_replicas_match_old_integrator(sample):
    net, _, w, mid, aux = sample
    args = (w.stream[HALF:HALF+3], w.gaps[HALF:HALF+3], 0.125)
    batch = Field(net).advance(tile(mid, aux, len(ARMS)), *args)
    for k, e, g in (("original", True, True), ("gain", False, True), ("frozen", False, False)):
        ref = continue_history(net, mid, *args, edges=e, gain=g)
        for name, v in vars(ref).items():
            np.testing.assert_allclose(getattr(batch.state(k), name), v, atol=1e-13)
    assert not batch.w[:, net.contacts == 0].any()


def test_fully_local_arm_and_global_sign_symmetry(sample):
    net, _, w, mid, aux = sample
    field, s = Field(net, ("full",)), tile(mid, aux, 1)
    y = field.drift(s, w.stream[0])
    flipped = field.drift(s._replace(x=-s.x, a=-s.a), -w.stream[0])
    np.testing.assert_allclose(flipped.x, -y.x)
    for i in range(2, len(y)):
        np.testing.assert_array_equal(flipped[i], y[i])
    x = s.x.copy()
    x[:, 0] += 0.2
    altered = field.drift(s._replace(x=x), w.stream[0])
    np.testing.assert_array_equal(altered.w[:, 1:, 1:], y.w[:, 1:, 1:])
    assert np.all(mobility(aux.consistency) > 0)
    assert mobility(0) > mobility(0.4) == mobility(-0.4)


def test_yoked_control_cannot_feed_back_into_full(sample):
    net, _, w, mid, aux = sample
    field = Field(net)
    s = tile(mid, aux, len(ARMS))
    d = field.drift(s, w.stream[0])
    one = Field(net, ("full",)).drift(tile(mid, aux, 1), w.stream[0])
    for x, y in zip(d, one):
        np.testing.assert_allclose(x[ARMS.index("full")], y[0], atol=1e-14)
    v = np.sum(mobility(aux.consistency) * field.weight)
    np.testing.assert_allclose(d.w[ARMS.index("slow_raw")], v * d.w[0], atol=1e-14)


def test_new_inputs_orthogonal_and_matched(sample):
    _, _, w, _, _ = sample
    hist, test = new_patterns(w, 343)
    assert not hist[:, :, w.observers].any() and not test[:, :, w.candidates].any()
    np.testing.assert_allclose(hist.sum(axis=1), 0, atol=1e-14)
    np.testing.assert_allclose(hist[:, 0] @ w.stream.T, 0, atol=1e-14)
    np.testing.assert_allclose(hist[:, 0] @ hist[:, 0].T, np.eye(2)*8*1.2**2, atol=1e-14)
    np.testing.assert_allclose(np.sum(test**2, axis=-1), 8*1.2**2)
    np.testing.assert_allclose(test @ w.stream.T, 0, atol=1e-14)
    assert not np.array_equal(test[0], test[1])


def test_crossover_score_and_history_contrast(sample):
    net, _, w, mid, _ = sample
    ids, early = discover(net, mid, w, 0.125)
    reduced = score(net, mid, w, 0.125, ids, early)
    ref, _ = assay(net, mid, w, 0.125, ids, early)
    for k, v in reduced.items():
        assert v == pytest.approx(ref[k])
    _, test = new_patterns(w, 343)
    flipped = test.reshape(2, 2, 4, -1)[:, ::-1].reshape(test.shape)
    np.testing.assert_allclose(novel_preference(net, mid, w, test, 0.125),
                               -novel_preference(net, mid, w, flipped, 0.125))


def test_shared_members_and_no_change_never_count_as_transfer(sample):
    net, _, w, mid, _ = sample
    ids, early = discover(net, mid, w, 0.125)
    r = transfer(net, [mid]*3, w, 0.125, ids, early, 343)
    assert r["continuous"] and not r["transfer"] and not r["crossover"]
    assert np.allclose(r["leaving_loss"], 0) and np.allclose(r["arriving_loss"], 0)
    assert lesions(*ids)[0].sum() == UNITS
    u = np.arange(32).reshape(8, 4)
    assert corr(geometry(u), geometry(-u[:, ::-1])) == pytest.approx(1)


def test_channel_reversal_changes_only_selected_edges(sample):
    net, start, _, mid, _ = sample
    mask = net.contacts > 0
    mask[:, ::2] = False
    a, b = swap_back(start, mid, mask)
    np.testing.assert_array_equal(a.w[mask], b.w[mask])
    np.testing.assert_array_equal(b.w[~mask], mid.w[~mask])
    np.testing.assert_array_equal(b.b, mid.b)
