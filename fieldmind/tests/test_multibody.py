"""Automated verification suite for Direction A: Multi-Body Coupled Constraints & Dual-Fragment Collaborative Aha!"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from fieldmind.data import all_training_sentences
from fieldmind.ebm import pick_device
from fieldmind.multibody import (
    CHINESE_DUAL_AHA_SCENARIOS,
    DUAL_DIM,
    N_STATES,
    RESULTS_PATH,
    DualResonanceEBM,
    generate_dual_aha_scenarios,
    generate_multibody_batch,
    multibody_energy_batch,
)


def test_multibody_real_autograd_and_triadic_coupling():
    device = pick_device("auto")
    batch = generate_multibody_batch(batch_size=8, seed=123, device=device)
    u = (1.2 * batch.h.detach()).clone().requires_grad_(True)
    p = torch.softmax(u / 0.5, dim=-1)
    e0, _, e_tri0 = multibody_energy_batch(p, batch, None)
    (g,) = torch.autograd.grad(e0.sum(), u)
    assert torch.isfinite(g).all()
    assert float(torch.linalg.norm(g).detach().cpu()) > 1e-3

    # Verify downhill energy step wrt u!
    u1 = (u.detach() - 0.15 * g.detach())
    p1 = torch.softmax(u1 / 0.5, dim=-1)
    e1, _, _ = multibody_energy_batch(p1, batch, None)
    assert float(e1.mean().detach().cpu()) < float(e0.mean().detach().cpu())

    # Verify triadic tensor T non-trivially impacts total energy (distinct from pairwise-only).
    p_true = torch.nn.functional.one_hot(batch.y_star, num_classes=N_STATES).float()
    _, _, e_tri_true = multibody_energy_batch(p_true, batch, None)
    assert float(e_tri_true.abs().mean().detach().cpu()) > 1.0
    assert float((e_tri0.mean() - e_tri_true.mean()).detach().cpu()) > 1.0


def test_battle_a1_scaling_and_dominance():
    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.multibody` first"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    a1 = data["battle_a1_multibody"]
    bl = a1["baselines"]

    emo = bl["EmotionFieldEBM_K96"]["exact_acc"]
    cold = bl["ColdParallelFlow_K96"]["exact_acc"]
    rand_n = bl["RandomNoiseFlow_K96"]["exact_acc"]
    ff1 = bl["Feedforward1Step"]["exact_acc"]
    serial = bl["Serial1DAutoregressive"]["exact_acc"]

    assert emo >= 0.75, bl
    assert emo - cold >= 0.25, bl
    assert emo - serial >= 0.45, bl
    assert emo > ff1, bl
    assert emo > rand_n, bl

    # Test-Time Thinking Scaling: accuracy must grow substantially with more relaxation steps.
    emo_curve = {row["steps"]: row for row in a1["scaling"]["EmotionFieldEBM"]}
    assert emo_curve[96]["exact_acc"] - emo_curve[1]["exact_acc"] >= 0.40, emo_curve
    assert emo_curve[96]["exact_acc"] > emo_curve[8]["exact_acc"], emo_curve
    assert emo_curve[96]["mean_energy"] < emo_curve[1]["mean_energy"], emo_curve

    xs = a1["cross_session"]
    assert xs["anchor_retention"] == 1.0, xs
    assert xs["step_speedup"] > 0.25, xs


def test_dual_neural_autograd_and_collaborative_aha():
    device = pick_device("auto")
    sc = generate_dual_aha_scenarios(1, seed=909)[0]
    model = DualResonanceEBM(dim=DUAL_DIM, hidden=128).to(device).eval()
    qa = torch.tensor(sc.q_a, device=device).unsqueeze(0)
    qb = torch.tensor(sc.q_b, device=device).unsqueeze(0)
    z1 = torch.tensor(sc.memories[sc.true_pair[0]], device=device).unsqueeze(0).requires_grad_(True)
    z2 = torch.tensor(sc.memories[sc.true_pair[1]], device=device).unsqueeze(0).requires_grad_(True)
    e0 = model(qa, qb, z1, z2)[0]
    g1, g2 = torch.autograd.grad(e0, (z1, z2))
    assert torch.isfinite(g1).all() and torch.isfinite(g2).all()
    assert float(torch.linalg.norm(g1).detach().cpu()) > 1e-5
    assert float(torch.linalg.norm(g2).detach().cpu()) > 1e-5

    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.multibody` first"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    a2 = data["battle_a2_neural"]
    s = a2["summary"]
    assert s["GreedyTop1"]["exact_pair_rate"] == 0.0, s
    assert s["GreedyTop2"]["exact_pair_rate"] == 0.0, s
    assert s["ColdDualFlow"]["exact_pair_rate"] < 0.45, s
    assert s["DualEmotionFieldEBM"]["exact_pair_rate"] >= 0.75, s
    assert s["DualEmotionFieldEBM"]["exact_pair_rate"] > s["GreedyTop2"]["exact_pair_rate"], s
    assert s["DualEmotionFieldEBM"]["exact_pair_rate"] > s["ColdDualFlow"]["exact_pair_rate"], s
    assert s["DualEmotionFieldEBM"]["exact_pair_rate"] > s["RandomNoiseDualFlow"]["exact_pair_rate"], s

    xs = a2["cross_session"]
    assert xs["anchor_retention"] == 1.0, xs
    assert xs["step_speedup"] > 0.30, xs


def test_chinese_dual_aha_zero_leakage_and_ablations():
    train = all_training_sentences()

    sc_texts = set()
    for sc in CHINESE_DUAL_AHA_SCENARIOS:
        sc_texts.update([sc.premise_1.strip(), sc.premise_2.strip(), sc.premise_3.strip()])
        sc_texts.update([sc.true_k1.strip(), sc.true_k2.strip()])
        sc_texts.update(t.strip() for t in sc.distractors)
        sc_texts.update(t.strip() for t in sc.backgrounds)
    assert not (train & sc_texts), f"Leakage found: {sorted(train & sc_texts)[:5]}"

    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.multibody` first"
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    zh = data["battle_a2_chinese"]
    s = zh["summary"]
    assert s["GreedyTop1"]["resolve_rate"] == 0.0, s
    assert s["SingleSlotFieldEBM"]["resolve_rate"] == 0.0, s
    assert s["DualEmotionFieldEBM"]["resolve_rate"] > s["GreedyTop2"]["resolve_rate"], s
    assert s["DualEmotionFieldEBM"]["resolve_rate"] > s["ColdDualFlow"]["resolve_rate"], s
    assert s["DualEmotionFieldEBM"]["exact_pair_rate"] > s["ColdDualFlow"]["exact_pair_rate"], s
    assert zh["cross_session"]["anchor_retention"] == 1.0, zh["cross_session"]
