"""End-to-end tests for the Unified Living Closed Loop (adaptive_tag + hill_release)."""

from __future__ import annotations

from fieldmind.living_closed_loop import (
    run_episode1_multibody,
    run_episode2_diffusion,
    run_episode3_chinese,
)


def test_episode1_multibody_living_consolidation_and_live_switch():
    ep1 = run_episode1_multibody(seed=5001, dt=0.1)
    ad = ep1["arms"]["adaptive_tag+hill"]
    lk = ep1["arms"]["adaptive_tag+locked"]
    hb = ep1["arms"]["plain_hebb_attractor"]

    assert ad["uses_y_star_for_consolidation"] is False
    assert ad["uses_backprop"] is False
    assert ad["s1_all_exact"] > 0.80
    assert ad["s1_w1_exact"] > 0.65
    assert ad["unified_exact"] >= 0.90
    assert ad["step_speedup"] > 0.40
    assert ad["live_switch_exact"] > lk["live_switch_exact"]
    assert ad["hop4_exact"] > lk["hop4_exact"] + 0.30
    assert ad["s1_all_exact"] > hb["s1_all_exact"] + 0.50


def test_episode2_diffusion_warmstart_and_q_async_revision():
    ep2 = run_episode2_diffusion(seed=6001, dt=0.1)
    assert ep2["uses_hardcoded_viol_threshold"] is False
    assert ep2["living_s1_exact"] > 0.65
    assert ep2["gen_speedup"] > 0.25
    assert ep2["q_flip_ratio"] > 2.5
    assert ep2["slot7_localization_acc"] > 0.90
    assert ep2["q_interrupt_rate"] > 0.90
    assert ep2["living_exact_rev"] > 0.90
    assert ep2["serial1d_exact_rev"] == 0.0


def test_episode3_chinese_zero_backprop_closed_loop():
    ep3 = run_episode3_chinese(seed=1001, dt=0.1)
    assert ep3["full_pipeline_zero_backprop"] is True
    zs = ep3["adaptive_stream"]
    assert zs["all_acc"] > 0.85
    assert zs["live_sw55"] > 0.85
    assert ep3["coherent_rate"] > 0.70
    assert ep3["ce_interrupt_rate"] > 0.70
