"""Tests for Apple Silicon MPS batched large-population LivingField (strictly zero autograd)."""

from __future__ import annotations

import torch

from fieldmind.living_mps_batch import (
    BatchedPlasticBridge,
    check_cpu_equivalence,
    default_device,
    run_population_workload,
)


def test_mps_batched_living_field_zero_autograd_and_cpu_equivalence() -> None:
    """Confirm MPS device selection, zero requires_grad, and float32-vs-float64 parity."""
    dev = default_device()
    if torch.backends.mps.is_available():
        assert dev.type == "mps"
    eq = check_cpu_equivalence(dev)
    for label, diff in eq.items():
        assert diff < 1e-3, f"Parity mismatch for {label}: {diff}"


def test_mps_batched_plastic_bridge_locality_and_zero_autograd() -> None:
    """Confirm BatchedPlasticBridge stays local across batches with zero autograd."""
    dev = default_device()
    b, d_out, n_in = 64, 8, 32
    br = BatchedPlasticBridge(b, d_out, n_in, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(42)
    pre = torch.randn(b, n_in, generator=gen, dtype=torch.float32).to(dev)
    tgt = torch.zeros(b, d_out, dtype=torch.float32, device=dev)
    tgt[torch.arange(b, device=dev), torch.arange(b, device=dev) % d_out] = 1.0
    # Leave batch 0 completely silent (pre=0, err=0) to verify zero cross-batch leakage.
    pre[0] = 0.0
    tgt[0] = 0.0

    for _ in range(30):
        pred = br.predict(pre)
        err = tgt - pred
        err[0] = 0.0
        br.step(pre, err, dt=0.1, eta=3.6)

    assert not br.f.requires_grad and not br.s.requires_grad
    assert float(torch.max(torch.abs(br.effective()[0])).item()) == 0.0
    preds = br.predict(pre)[1:]
    acc = float(
        (torch.argmax(preds, dim=1) == (torch.arange(1, b, device=dev) % d_out)).float().mean().item()
    )
    assert acc >= 0.95, f"Expected batched bridge recall >= 0.95, got {acc}"


def test_mps_large_population_b64_speedup_and_living_recall() -> None:
    """Confirm B=64, N=64 continual learning + fake-shock storm recall and real MPS speedup."""
    dev = default_device()
    row = run_population_workload(64, 64, device=dev, compare_cpu=True)
    assert float(row["mps_mean_uncued_cos"]) >= 0.80
    assert float(row["recall_diff"]) <= 0.05
    if dev.type == "mps":
        assert float(row["speedup"]) >= 2.0, f"Expected MPS speedup >= 2.0x at B=64, got {row['speedup']}x"
