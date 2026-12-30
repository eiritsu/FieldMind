"""Automated verification suite for Direction B: Backprop-Free Equilibrium Propagation & Contrastive Hebbian Local Learning."""

from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from fieldmind.ebm import pick_device
from fieldmind.local_learning import (
    RESULTS_PATH,
    DeepLocalEnergyNet,
    _cosine,
)


def test_ep_strict_no_grad_and_bptt_equivalence():
    device = pick_device("auto")
    net = DeepLocalEnergyNet(16, 64, 48, 4, device=device, seed=7, init_gain=0.45, alpha=0.30)
    assert all(not p.requires_grad for p in net.params().values())

    gen = torch.Generator(device="cpu").manual_seed(99)
    x = F.normalize(torch.randn((32, 16), generator=gen, dtype=torch.float32), p=2, dim=-1).to(device)
    y_idx = torch.randint(0, 4, (32,), generator=gen).to(device)
    y_tgt = F.one_hot(y_idx, num_classes=4).float()

    w_diff = {k: v.detach().clone().requires_grad_(True) for k, v in net.params().items()}
    _, _, y_free = net.relax_free_differentiable(x, steps=70, w_dict=w_diff)
    cost = 0.5 * ((y_free - y_tgt) ** 2).sum(dim=-1).mean()
    keys = ("W1", "W2", "W3")
    bptt_raw = torch.autograd.grad(cost, [w_diff[k] for k in keys])
    bptt = {k: (-g).detach() for k, g in zip(keys, bptt_raw)}

    ep_grads, _ = net.compute_local_grads(x, y_tgt, rule="symmetric_ep", beta=0.05, t_free=70, t_nudge=35)
    hebb_grads, _ = net.compute_local_grads(x, y_tgt, rule="pure_hebbian", beta=0.25, t_free=70, t_nudge=35)

    for k in keys:
        assert _cosine(ep_grads[k], bptt[k]) >= 0.97, f"{k}: {_cosine(ep_grads[k], bptt[k])}"
        assert _cosine(hebb_grads[k], bptt[k]) < 0.50, f"{k}: {_cosine(hebb_grads[k], bptt[k])}"


def test_b2_nonlinear_relational_backprop_free():
    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.local_learning` first"
    b2 = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["exp_b2_logic"]
    assert b2["LinearBaseline"]["test_acc"] <= 0.45, b2
    assert b2["SymmetricEP"]["uses_backprop"] is False
    assert b2["SymmetricEP"]["test_acc"] >= 0.80, b2
    assert b2["SymmetricEP"]["test_acc"] >= b2["BackpropMLP"]["test_acc"] - 0.12, b2
    assert b2["SymmetricEP"]["test_acc"] > b2["PureHebbian"]["test_acc"] + 0.30, b2


def test_b2_chinese_nli_backprop_free():
    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.local_learning` first"
    zh = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["exp_b2_chinese"]
    assert zh["SymmetricEP"]["uses_backprop"] is False
    assert zh["SymmetricEP"]["contra_auroc"] >= 0.80, zh
    assert zh["SymmetricEP"]["contra_auroc"] > zh["PureHebbian"]["contra_auroc"], zh


def test_b3_continual_learning_beats_backprop_forgetting():
    assert RESULTS_PATH.exists(), "Run `python -u -m fieldmind.local_learning` first"
    b3 = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["exp_b3_continual_learning"]
    bp = b3["BackpropSGD"]
    ep_hop = b3["EmotionLocalEP_Hopfield"]
    assert ep_hop["uses_backprop"] is False
    assert ep_hop["task1_after"] > bp["task1_after"], b3
    assert ep_hop["joint_4class_acc"] > bp["joint_4class_acc"], b3
    assert ep_hop["joint_4class_acc"] >= 0.80, b3
    assert ep_hop["task2_after"] >= 0.70, b3
    assert ep_hop["forgetting"] < bp["forgetting"] - 0.50, b3
