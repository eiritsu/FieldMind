"""Verification suite for 100% Zero-Backprop EP Chinese Frontend & Full Zero-BP Unified Kernel."""

from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

from fieldmind.ebm import pick_device
from fieldmind.ep_chinese import (
    EMB_DIM,
    ENC_HIDDEN,
    EP_CHECKPOINT,
    RESULTS_PATH as EP_RESULTS_PATH,
    SKETCH_DIM,
    LocalChineseEncoder,
    ZeroBackpropChineseRuntime,
    load_ep_chinese_ebm,
)
from fieldmind.local_learning import _cosine
from fieldmind.unified_kernel import RESULTS_PATH as KERNEL_RESULTS_PATH


def test_ep_chinese_strict_no_grad_and_siamese_bptt_equivalence():
    device = pick_device("auto")
    enc = LocalChineseEncoder(SKETCH_DIM, ENC_HIDDEN, EMB_DIM, device=device, seed=7)
    assert all(not p.requires_grad for p in enc.params().values())

    gen = torch.Generator(device="cpu").manual_seed(99)
    xa = F.normalize(torch.randn((24, SKETCH_DIM), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device) * math.sqrt(16.0)
    xb = F.normalize(xa.cpu() + 0.35 * torch.randn((24, SKETCH_DIM), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device) * math.sqrt(16.0)

    w_diff = {k: v.detach().clone().requires_grad_(True) for k, v in enc.params().items()}
    _, ua = enc.relax_free_differentiable(xa, steps=60, w_dict=w_diff)
    _, ub = enc.relax_free_differentiable(xb, steps=60, w_dict=w_diff)
    sim = (F.normalize(ua, p=2, dim=-1) @ F.normalize(ub, p=2, dim=-1).T) / 0.25
    tgt = torch.arange(24, dtype=torch.long, device=device)
    loss = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.T, tgt))
    keys = ("W1", "W2", "b1", "b2")
    bptt = {k: (-g).detach() for k, g in zip(keys, torch.autograd.grad(loss, [w_diff[k] for k in keys]))}
    ep_grads, _ = enc.compute_siamese_ep_grads(xa, xb, tau=0.25, beta=0.02, t_free=60, t_nudge=40, norm_floor=1e-4, nudge_mode="linear")
    assert _cosine(ep_grads["W1"], bptt["W1"]) >= 0.97, _cosine(ep_grads["W1"], bptt["W1"])
    assert _cosine(ep_grads["W2"], bptt["W2"]) >= 0.97, _cosine(ep_grads["W2"], bptt["W2"])

    assert EP_CHECKPOINT.exists(), "Run `python -u -m fieldmind.ep_chinese` first"
    model, _ = load_ep_chinese_ebm(EP_CHECKPOINT, device=device)
    assert all(not p.requires_grad for p in model.all_params())

    # Verify harmony_energy yields real finite downhill autograd wrt thought vector z ONLY.
    rt = ZeroBackpropChineseRuntime(model)
    u_a = rt.encode_tensor("博物图鉴记载所有野生乌鸦的羽毛都是纯黑色的。")
    u_b = rt.encode_tensor("观鸟队昨天在森林里拍到了一只全身羽毛雪白的乌鸦。")
    z = F.normalize(0.5 * (u_a + u_b) + 0.1 * torch.randn_like(u_a), p=2, dim=-1).requires_grad_(True)
    e0 = model.harmony_energy(z.unsqueeze(0), u_a.unsqueeze(0), u_b.unsqueeze(0))[0]
    (g,) = torch.autograd.grad(e0, z)
    assert torch.isfinite(g).all() and float(torch.linalg.norm(g).detach().cpu()) > 1e-4
    z1 = F.normalize(z.detach() - 0.15 * g.detach(), p=2, dim=-1)
    e1 = model.harmony_energy(z1.unsqueeze(0), u_a.unsqueeze(0), u_b.unsqueeze(0))[0]
    assert float(e1.detach().cpu()) < float(e0.detach().cpu())


def test_ep_chinese_heldout_nli_and_bridge():
    assert EP_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.ep_chinese` first"
    data = json.loads(EP_RESULTS_PATH.read_text(encoding="utf-8"))
    assert data["uses_backprop"] is False
    m = data["e2_metrics"]
    assert m["uses_backprop"] is False
    assert m["heldout_contra_auroc"] >= 0.85, m
    assert m["heldout_bridge_auroc"] >= 0.85, m
    assert m["sem_entail_cos"] > m["sem_neutral_cos"] + 0.05, m


def test_ep_chinese_four_battle_ablations():
    assert EP_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.ep_chinese` first"
    s = json.loads(EP_RESULTS_PATH.read_text(encoding="utf-8"))["e3_four_battles"]["summary"]
    fm = s["NativeFieldEBM"]
    cold = s["ColdGradientFlow"]
    no_hop = s["NoHopfieldEBM"]
    gf = s["GreedyFeedforward"]

    assert fm["frustrationAha"]["resolve_rate"] > cold["frustrationAha"]["resolve_rate"], s
    assert fm["frustrationAha"]["resolve_rate"] > gf["frustrationAha"]["resolve_rate"], s
    assert fm["crossSessionIntuition"]["anchor_retention"] == 1.0, s
    assert fm["crossSessionIntuition"]["step_speedup"] > no_hop["crossSessionIntuition"]["step_speedup"], s
    assert fm["asyncInterrupt"]["interrupt_rate"] >= 0.75, s
    assert gf["asyncInterrupt"]["interrupt_rate"] == 0.0, s


def test_ep_chinese_dual_aha_parallel_gen_and_full_zero_bp_kernel():
    assert EP_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.ep_chinese` first"
    e4 = json.loads(EP_RESULTS_PATH.read_text(encoding="utf-8"))["e4_dual_and_gen"]
    d = e4["dual_aha"]
    assert d["GreedyTop1"]["resolve_rate"] == 0.0, d
    assert d["SingleSlotFieldEBM"]["resolve_rate"] == 0.0, d
    assert d["DualEmotionFieldEBM"]["resolve_rate"] > d["ColdDualFlow"]["resolve_rate"], d
    g = e4["parallel_clause_gen"]
    assert g["EmotionParallelClauseGen"]["coherent_rate"] > g["Serial1DClauseGen"]["coherent_rate"], g
    assert g["EmotionParallelClauseGen"]["coherent_rate"] > g["ColdParallelClauseGen"]["coherent_rate"], g
    assert e4["anchor_retention"] == 1.0

    assert KERNEL_RESULTS_PATH.exists(), "Run `python -u -m fieldmind.unified_kernel` first"
    k = json.loads(KERNEL_RESULTS_PATH.read_text(encoding="utf-8"))
    assert k["full_pipeline_zero_backprop"] is True
    assert k["chinese_frontend_uses_backprop"] is False
    assert k["episode4_chinese_closed_loop"]["frontend_uses_backprop"] is False
    assert k["episode4_chinese_closed_loop"]["anchor_retention"] == 1.0
