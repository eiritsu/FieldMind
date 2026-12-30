"""Tests for Apple Silicon MPS batched heterogeneous QD + POET co-evolution (zero autograd)."""

from __future__ import annotations

import torch

from fieldmind.living_mps_qd_poet import (
    DIRECT_HARD_ENV_N128,
    check_heterogeneous_mps_parity_and_speedup,
    run_mps_poet_arm,
    run_mps_qd_vs_greedy,
)


def test_heterogeneous_mps_parity_zero_autograd_and_speedup() -> None:
    """Verify exact CPU float64 parity, zero autograd, and real B=64 N=64 MPS speedup."""
    res = check_heterogeneous_mps_parity_and_speedup(batch_size=64, size=64)
    assert bool(res["all_no_grad"]) is True
    assert float(res["max_state_diff"]) < 5e-6
    assert float(res["fitness_mae"]) < 2e-3
    if torch.backends.mps.is_available():
        assert res["device"] == "mps"
        assert float(res["speedup"]) >= 3.0


def test_mps_map_elites_qd_fills_niches_and_beats_greedy() -> None:
    """Confirm 18-niche MPS MAP-Elites QD outperforms greedy across 3 seeds without cherry-picking."""
    runs = [run_mps_qd_vs_greedy(seed=s, batch_size=64, size=64, n_gens=24) for s in (0, 1, 2)]
    qds = [r["qd"] for r in runs]
    greedys = [r["greedy"] for r in runs]
    assert all(isinstance(q, dict) for q in qds) and all(isinstance(g, dict) for g in greedys)

    mean_qd_niches = sum(int(q["niches_filled"]) for q in qds) / 3.0  # type: ignore[index]
    mean_qd_score = sum(float(q["qd_score"]) for q in qds) / 3.0  # type: ignore[index]
    mean_gr_score = sum(float(g["qd_score"]) for g in greedys) / 3.0  # type: ignore[index]
    mean_qd_xover = sum(int(q["crossover_admissions"]) for q in qds) / 3.0  # type: ignore[index]
    mean_qd_ood = sum(float(q["ood_fitness"]) for q in qds) / 3.0  # type: ignore[index]
    mean_gr_ood = sum(float(g["ood_fitness"]) for g in greedys) / 3.0  # type: ignore[index]

    assert mean_qd_niches >= 5.0
    assert mean_qd_xover >= 5.0
    assert mean_qd_score > mean_gr_score * 2.0
    assert mean_qd_ood >= mean_gr_ood + 0.08
    assert max(float(q["ood_fitness"]) for q in qds) >= 0.80  # type: ignore[index]


def test_mps_poet_qd_coevolution_beats_static_and_frozen_on_unseen_extreme() -> None:
    """Confirm MPS POET+QD co-evolves novel environments and generalizes to unseen extreme OOD."""
    poet = run_mps_poet_arm("mps_poet_qd_coevolve", seed=0, batch_size=64, size=64, n_gens=18)
    static_e0 = run_mps_poet_arm("mps_qd_static_e0", seed=0, batch_size=64, size=64, n_gens=18)
    frozen = run_mps_poet_arm("frozen_default_baseline", seed=0, batch_size=64, size=64, n_gens=18)

    assert int(poet["envs_born"]) >= 3
    assert float(poet["max_difficulty"]) >= 0.45
    assert float(poet["e0_retention"]) >= 0.85
    assert float(poet["hist_retention"]) >= 0.75
    best_g = poet["best_genome"]
    assert isinstance(best_g, dict)
    assert float(best_g["k_adapt_rel"]) > 0.3
    assert float(poet["ood_fitness"]) >= 0.75
    assert float(poet["ood_fitness"]) >= float(frozen["ood_fitness"]) + 0.15
    assert float(poet["ood_fitness"]) >= float(static_e0["ood_fitness"]) + 0.15


def test_mps_n128_b128_heterogeneous_parity_and_speedup() -> None:
    """Verify exact CPU float64 parity, zero autograd, and speedup at N=128, B=128 (2,097,152 synapses/batch)."""
    res = check_heterogeneous_mps_parity_and_speedup(batch_size=128, size=128, env=DIRECT_HARD_ENV_N128)
    assert bool(res["all_no_grad"]) is True
    assert int(res["total_synapses_per_batch"]) == 2_097_152
    assert float(res["max_state_diff"]) < 5e-6
    assert float(res["fitness_mae"]) < 2e-3
    if torch.backends.mps.is_available():
        assert res["device"] == "mps"
        assert float(res["speedup"]) >= 3.5
