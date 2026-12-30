"""Full verification suite for FieldMind Native EBM (zero LLMs, real PyTorch MPS autograd)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from fieldmind.data import (
    ANCHOR_RETENTION_FACTS,
    ASYNC_INTERRUPT_SCENARIOS,
    CROSS_SESSION_SCENARIOS,
    FRUSTRATION_AHA_SCENARIOS,
    HIDDEN_CONTRADICTION_SCENARIOS,
    all_training_sentences,
)
from fieldmind.dynamics import EBMRuntime, HopfieldFastMemory, NativeEnergyField
from fieldmind.ebm import DEFAULT_CHECKPOINT, evaluate_ebm, load_native_ebm

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/results.json")


def test_zero_train_vs_scenario_leakage():
    train = all_training_sentences()
    sc_texts = set()
    for sc in HIDDEN_CONTRADICTION_SCENARIOS:
        sc_texts.update(t.strip() for t in sc.statements)
    for sc in FRUSTRATION_AHA_SCENARIOS:
        sc_texts.update(t.strip() for t in sc.observations)
        sc_texts.update(t.strip() for t in sc.dormant_memories)
    for sc in CROSS_SESSION_SCENARIOS:
        sc_texts.update(t.strip() for t in sc.round1_observations)
        sc_texts.update(t.strip() for t in sc.round2_observations)
        sc_texts.update(t.strip() for t in sc.dormant_memories)
    for sc in ASYNC_INTERRUPT_SCENARIOS:
        sc_texts.update(t.strip() for t in sc.initial_premises)
        sc_texts.update(t.strip() for t in sc.dormant_memories)
        sc_texts.add(sc.interrupt_text.strip())
    sc_texts.update(t.strip() for t in ANCHOR_RETENTION_FACTS)
    assert not (train & sc_texts), f"Leakage found: {sorted(train & sc_texts)[:5]}"


def test_native_ebm_heldout_and_real_autograd():
    model, feat, meta = load_native_ebm(DEFAULT_CHECKPOINT)
    assert meta["param_count"] >= 500_000, meta
    assert model.emb_dim in (128, 256)
    device = next(model.parameters()).device
    ev = evaluate_ebm(model, feat, device)
    assert ev["heldout_contra_auroc"] >= 0.85, ev
    assert ev["heldout_contra_fpr"] <= 0.25, ev
    assert ev["heldout_bridge_auroc"] >= 0.85, ev

    # Verify exact real torch.autograd gradient flows downhill on continuous latent vector z!
    rt = EBMRuntime(model, feat)
    u_a = rt.encode_tensor("博物图鉴记载所有野生乌鸦的羽毛都是纯黑色的。")
    u_b = rt.encode_tensor("观鸟队昨天在森林里拍到了一只全身羽毛雪白的乌鸦。")
    z = torch.nn.functional.normalize(0.5 * (u_a + u_b) + 0.1 * torch.randn_like(u_a), p=2, dim=-1).requires_grad_(True)
    e0 = model.harmony_energy(z.unsqueeze(0), u_a.unsqueeze(0), u_b.unsqueeze(0))[0]
    (g,) = torch.autograd.grad(e0, z)
    assert torch.isfinite(g).all() and float(torch.linalg.norm(g).detach().cpu()) > 1e-4
    z1 = torch.nn.functional.normalize(z.detach() - 0.15 * g.detach(), p=2, dim=-1)
    e1 = model.harmony_energy(z1.unsqueeze(0), u_a.unsqueeze(0), u_b.unsqueeze(0))[0]
    assert float(e1.detach().cpu()) < float(e0.detach().cpu())


def test_hopfield_persistence_and_zero_forgetting(tmp_path: Path):
    model, feat, _ = load_native_ebm(DEFAULT_CHECKPOINT)
    rt = EBMRuntime(model, feat)
    mem = HopfieldFastMemory()
    anchor = ANCHOR_RETENTION_FACTS[0]
    mem.add_anchor(anchor, rt.encode_numpy([anchor])[0])

    pat = rt.encode_numpy(["所有野生乌鸦都是黑色的。"])[0]
    br = rt.encode_numpy(["白化突变阻断黑色素合成。"])[0]
    mem.consolidate_slot(pat, br, "白化突变阻断黑色素合成。", strength=1.2)

    p = tmp_path / "hopfield.json"
    mem.save(p)
    loaded = HopfieldFastMemory.load(p)
    ok, txt, sim = loaded.query_anchor(anchor, rt)
    assert ok and txt == anchor and sim == 1.0
    assert len(loaded.slots) == 1

    # Verify Hopfield energy is differentiable wrt continuous z!
    z = torch.tensor(pat, dtype=torch.float32, device=rt.device, requires_grad=True)
    pm = torch.tensor(pat, dtype=torch.float32, device=rt.device)
    eh = loaded.hopfield_energy(torch.nn.functional.normalize(z, p=2, dim=-1), pm)
    (gh,) = torch.autograd.grad(eh, z)
    assert torch.isfinite(gh).all() and float(torch.linalg.norm(gh).detach().cpu()) > 1e-3


def test_benchmark_results_and_ablations():
    assert RESULTS_PATH.exists(), "Run `python -m fieldmind.benchmark` first"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    s = data["summary"]
    fm = s["NativeFieldEBM"]
    cold = s["ColdGradientFlow"]
    no_hop = s["NoHopfieldEBM"]
    gf = s["GreedyFeedforward"]

    assert fm["hiddenContradiction"]["f1"] > gf["hiddenContradiction"]["f1"]
    assert fm["frustrationAha"]["resolve_rate"] > cold["frustrationAha"]["resolve_rate"]
    assert fm["frustrationAha"]["resolve_rate"] > gf["frustrationAha"]["resolve_rate"]
    assert fm["crossSessionIntuition"]["anchor_retention"] == 1.0
    assert fm["crossSessionIntuition"]["step_speedup"] > no_hop["crossSessionIntuition"]["step_speedup"]
    assert fm["asyncInterrupt"]["interrupt_rate"] >= 0.75
    assert gf["asyncInterrupt"]["interrupt_rate"] == 0.0
