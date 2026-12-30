"""Verification suite for Piece 3 (Non-Ordered Parallel Generation) + FieldMindKernel Complete Closed Loop."""

from __future__ import annotations

import json

import torch

from fieldmind.diffusion_gen import (
    GEN_VOCAB,
    RESULTS_PATH as DIFF_RESULTS_PATH,
    diffusion_energy_batch,
    generate_diffusion_batch,
)
from fieldmind.ebm import pick_device
from fieldmind.unified_kernel import (
    RESULTS_PATH as KERNEL_RESULTS_PATH,
    FieldMindKernel,
)


def test_diffusion_gen_beats_serial_and_cold():
    device = pick_device("auto")
    batch = generate_diffusion_batch(batch_size=8, seed=123, device=device)
    u = (1.4 * batch.h.detach()).clone().requires_grad_(True)
    p = torch.softmax(u / 0.4, dim=-1)
    e0, _, _ = diffusion_energy_batch(p, batch, None)
    (g,) = torch.autograd.grad(e0.sum(), u)
    assert torch.isfinite(g).all() and float(torch.linalg.norm(g).detach().cpu()) > 1e-3

    assert DIFF_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.diffusion_gen` first"
    g1 = json.loads(DIFF_RESULTS_PATH.read_text(encoding="utf-8"))["g1_parallel_diffusion"]
    bl = g1["baselines"]
    assert bl["Serial1DGenerator"]["exact_acc"] <= 0.15, bl
    assert bl["ColdParallelDiffusion_K96"]["exact_acc"] <= 0.35, bl
    assert bl["EmotionEnergyDiffusion_K96"]["exact_acc"] >= 0.80, bl

    curve = {r["steps"]: r for r in g1["scaling"]["EmotionEnergyDiffusion"]}
    assert curve[96]["exact_acc"] - curve[1]["exact_acc"] >= 0.60, curve
    assert curve[96]["mean_energy"] < curve[1]["mean_energy"], curve


def test_diffusion_mid_generation_async_revision():
    assert DIFF_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.diffusion_gen` first"
    g2 = json.loads(DIFF_RESULTS_PATH.read_text(encoding="utf-8"))["g2_async_boundary_revision"]
    assert g2["Serial1DGenerator"]["exact_acc"] == 0.0, g2
    assert g2["EmotionEnergyDiffusion"]["interrupt_rate"] >= 0.95, g2
    assert g2["EmotionEnergyDiffusion"]["exact_acc"] >= 0.80, g2


def test_chinese_parallel_clause_generation_and_interrupt():
    assert DIFF_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.diffusion_gen` first"
    g3 = json.loads(DIFF_RESULTS_PATH.read_text(encoding="utf-8"))["g3_chinese_parallel_clauses"]
    s = g3["summary"]
    assert s["EmotionParallelClauseGen"]["coherent_rate"] > s["Serial1DClauseGen"]["coherent_rate"], s
    assert s["EmotionParallelClauseGen"]["coherent_rate"] > s["ColdParallelClauseGen"]["coherent_rate"], s
    assert g3["counterexample_interrupt"]["interrupt_rate"] >= 0.60, g3


def test_unified_kernel_zero_backprop_system2_to_system1_generalization():
    device = pick_device("auto")
    kernel = FieldMindKernel(device=device, seed=42)
    assert all(not p.requires_grad for p in kernel.cortex.params().values())

    assert KERNEL_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.unified_kernel` first"
    data = json.loads(KERNEL_RESULTS_PATH.read_text(encoding="utf-8"))
    assert data["cortex_requires_grad"] is False

    ep1 = data["episode1_cold_and_consolidate"]
    ep2 = data["episode2_consolidated_intuition"]
    assert ep1["self_consolidation"]["uses_backprop"] is False
    assert ep1["self_consolidation"]["uses_ground_truth_labels"] is False
    assert ep1["cold_system1_unseen"]["exact_acc"] <= 0.05, ep1
    assert ep2["unseen_system1_alone"]["exact_acc"] >= 0.65, ep2
    assert ep2["unseen_unified_s1_plus_s2"]["exact_acc"] >= 0.90, ep2
    assert ep2["unseen_step_speedup"] >= 0.45, ep2
    assert ep2["anchor_retention"] == 1.0, ep2


def test_unified_kernel_continual_retention_and_closed_loop():
    assert KERNEL_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.unified_kernel` first"
    data = json.loads(KERNEL_RESULTS_PATH.read_text(encoding="utf-8"))
    ep3 = data["episode3_continual_and_async_gen"]
    bp = ep3["continual_learning"]["BackpropSGD"]
    eh = ep3["continual_learning"]["EmotionLocalEP_Hopfield"]
    assert eh["uses_backprop"] is False
    assert eh["joint_4class_acc"] >= 0.80, ep3["continual_learning"]
    assert eh["forgetting"] < bp["forgetting"] - 0.50, ep3["continual_learning"]

    async_gen = ep3["async_boundary_flip"]
    assert async_gen["Serial1DGenerator"]["exact_acc"] == 0.0, async_gen
    assert async_gen["UnifiedEmitter"]["exact_acc"] >= 0.80, async_gen

    ep4 = data["episode4_chinese_closed_loop"]
    assert ep4["coherent_rate"] >= 0.65, ep4
    assert ep4["anchor_retention"] == 1.0, ep4
