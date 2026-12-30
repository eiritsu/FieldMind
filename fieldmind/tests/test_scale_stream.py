"""Tests for capacity scaling, sparse graphs, and realistic continuous/Chinese streams."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from fieldmind.live_switch_bench import SWITCH_ARMS
from fieldmind.living_attractor import LivingParams
from fieldmind.scale_stream_bench import (
    CausalDentateSensor,
    load_pure_chinese_embeddings,
    run_capacity_one,
    run_real_chinese_one,
    run_realistic_stream_one,
)


def test_causal_dentate_sensor_strict_causality():
    rng = np.random.default_rng(7)
    v1 = rng.normal(0.0, 1.0, size=64)
    v2a = rng.normal(3.0, 2.0, size=64)
    v2b = rng.normal(-5.0, 0.5, size=64)

    s_a = CausalDentateSensor(64, 128, seed=42)
    s_b = CausalDentateSensor(64, 128, seed=42)

    out1_a = s_a.encode(v1, update=True)
    out1_b = s_b.encode(v1, update=True)
    np.testing.assert_array_equal(out1_a, out1_b)

    # Read-only encode(update=False) must not mutate Welford stats
    mu_snap, m2_snap, n_snap = s_a.mu.copy(), s_a.m2.copy(), s_a.seen_n
    _ = s_a.encode(v2a, update=False)
    assert s_a.seen_n == n_snap
    np.testing.assert_array_equal(s_a.mu, mu_snap)
    np.testing.assert_array_equal(s_a.m2, m2_snap)

    # Future observation difference must not affect earlier output
    out2_a = s_a.encode(v2a, update=True)
    out2_b = s_b.encode(v2b, update=True)
    assert not np.allclose(out2_a, out2_b)
    np.testing.assert_allclose(np.linalg.norm(out1_a), np.sqrt(128.0), atol=1e-12)


def test_capacity_scaling_n64_and_n128():
    hill = SWITCH_ARMS["hill_release"]
    lock = SWITCH_ARMS["locked"]

    r64 = run_capacity_one(64, 12, 1.0, 1001, "tag_capture", hill)
    r64_lock = run_capacity_one(64, 12, 1.0, 1001, "tag_capture", lock)
    r64_hebb = run_capacity_one(64, 12, 1.0, 1001, "plain_hebb_attractor", LivingParams())

    assert r64["early_cos"] > 0.85
    assert r64["late_cos"] > 0.95
    assert r64["hold_cos"] > 0.98
    assert r64["live55_early"] > 0.85
    assert r64["hop4_50"] > 0.85
    assert r64["max_sv"] < 1.15
    assert r64["all_cos"] > r64_hebb["all_cos"] + 0.60
    assert r64["live55_early"] > r64_lock["live55_early"] + 0.30

    r128 = run_capacity_one(128, 16, 1.0, 1001, "tag_capture", hill)
    assert r128["early_cos"] > 0.90
    assert r128["late_cos"] > 0.95
    assert r128["hold_cos"] > 0.98
    assert r128["live55_early"] > 0.85
    assert r128["hop4_50"] > 0.85


def test_realistic_non_ideal_continuous_stream():
    hill = SWITCH_ARMS["hill_release"]
    lock = SWITCH_ARMS["locked"]

    r_hill = [run_realistic_stream_one(s, "tag_capture", hill) for s in (1001, 1002)]
    r_lock = [run_realistic_stream_one(s, "tag_capture", lock) for s in (1001, 1002)]
    r_hebb = [run_realistic_stream_one(s, "plain_hebb_attractor", LivingParams()) for s in (1001, 1002)]

    avg = lambda rows, k: float(np.mean([r[k] for r in rows]))
    assert avg(r_hill, "all_acc") > 0.85
    assert avg(r_hill, "early_acc") > 0.75
    assert avg(r_hill, "hold_ok") > 0.9
    assert avg(r_hill, "live_sw55") >= 0.75
    assert avg(r_hill, "hop4_55") > 0.70
    assert avg(r_hill, "live_sw55") > avg(r_lock, "live_sw55")
    assert avg(r_hill, "all_acc") > avg(r_hebb, "all_acc") + 0.50


@pytest.fixture(scope="module")
def zh_embs():
    return load_pure_chinese_embeddings()


def test_real_zero_backprop_chinese_stream(zh_embs):
    hill = SWITCH_ARMS["hill_release"]
    hill_018 = replace(hill, c0_tag=0.18)
    lock = SWITCH_ARMS["locked"]

    r_018 = [run_real_chinese_one(zh_embs, s, "tag_capture", hill_018, use_dg=True) for s in (1001, 1002)]
    r_hill = [run_real_chinese_one(zh_embs, s, "tag_capture", hill, use_dg=True) for s in (1001, 1002)]
    r_lock = [run_real_chinese_one(zh_embs, s, "tag_capture", lock, use_dg=True) for s in (1001, 1002)]
    r_hebb = [run_real_chinese_one(zh_embs, s, "plain_hebb_attractor", LivingParams(), use_dg=True) for s in (1001, 1002)]
    r_raw = [run_real_chinese_one(zh_embs, s, "tag_capture", hill, use_dg=False) for s in (1001, 1002)]

    avg = lambda rows, k: float(np.mean([r[k] for r in rows]))
    assert avg(r_018, "all_acc") > 0.90
    assert avg(r_018, "early_acc") > 0.90
    assert avg(r_018, "hold_ok") == 1.0
    assert avg(r_018, "live_sw55") > 0.85
    assert avg(r_018, "live_sw55") > avg(r_lock, "live_sw55")
    assert avg(r_018, "all_acc") > avg(r_hebb, "all_acc")
    assert avg(r_018, "all_acc") > avg(r_raw, "all_acc")

    assert avg(r_hill, "live_sw55") > avg(r_lock, "live_sw55")
    assert avg(r_hill, "all_acc") > avg(r_hebb, "all_acc")


def test_real_chinese_stream_dt_invariance(zh_embs):
    hill_018 = replace(SWITCH_ARMS["hill_release"], c0_tag=0.18)
    s1 = run_real_chinese_one(zh_embs, 1001, "tag_capture", hill_018, use_dg=True, dt=0.1)
    s2 = run_real_chinese_one(zh_embs, 1001, "tag_capture", hill_018, use_dg=True, dt=0.05)

    assert abs(s1["all_acc"] - s2["all_acc"]) <= 0.15
    assert s1["hold_ok"] == 1.0 and s2["hold_ok"] == 1.0
    assert abs(s1["max_sv"] - s2["max_sv"]) < 0.08
