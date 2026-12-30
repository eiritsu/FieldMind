"""Live dynamics checks. No precomputed reports or weights needed."""

from dataclasses import replace

import pytest
import torch

from fieldmind.continuous import ContinuousField, FlowConfig
from fieldmind.continuous_bench import first_turn, hit_diagnostics, replay_controls
from fieldmind.multibody import generate_multibody_batch
from fieldmind.unified_kernel import FieldMindKernel


@pytest.fixture(scope="module")
def batch():
    return generate_multibody_batch(8, 325, torch.device("cpu"))


def test_flow_is_label_blind_and_resumable(batch):
    f = ContinuousField(batch)
    corrupt = replace(batch, y_star=1 - batch.y_star, d_trap=-batch.d_trap)
    start, _ = f.run(7)
    snapshot = start.logits.clone()
    resumed, _ = f.run(15, state=start)
    uninterrupted, trace = ContinuousField(corrupt).run(22, record=True)
    assert torch.equal(start.logits, snapshot)
    for name, tensor in vars(resumed).items():
        assert torch.equal(tensor, getattr(uninterrupted, name))
        assert not tensor.requires_grad and torch.isfinite(tensor).all()
    assert len(trace.probabilities) == 23 and len(trace.force) == 22
    assert torch.equal(trace.probabilities[7], f.probabilities(start))


def test_soft_progress_is_visible_before_hard_decision_changes(batch):
    f = ContinuousField(batch)
    state, trace = f.run(4, record=True)
    before, after = trace.probabilities[0], trace.probabilities[-1]
    assert torch.equal(before.argmax(-1), after.argmax(-1))
    assert not torch.equal(trace.tension[0], trace.tension[-1])
    # Same probabilities, different signed trends. No state jump or reset.
    ref = state.reference
    weak = f.feedback(state, ref - 0.1).norm()
    neutral = f.feedback(state, ref).norm()
    strong = f.feedback(state, ref + 0.1).norm()
    assert weak < neutral < strong
    newer = replace(state, reference=ref + 0.1)
    assert f.feedback(newer, ref).norm() < neutral


def test_control_doses_and_exact_replay(batch):
    f = ContinuousField(batch)
    full, trace = f.run(21, record=True)
    replayed, _ = f.run(21, replay=trace.force)
    assert torch.equal(replayed.logits, full.logits)
    shuffled, random = replay_controls(trace.force, 73)
    assert not torch.equal(shuffled, trace.force)
    assert torch.equal(shuffled.sort(dim=0).values, trace.force.sort(dim=0).values)
    torch.testing.assert_close(random.norm(dim=-1), trace.force.norm(dim=-1))
    torch.testing.assert_close(random.mean(dim=-1), torch.zeros_like(random[..., 0]), atol=1e-5, rtol=0)


def test_history_only_transfers_explicit_context(batch):
    f = ContinuousField(batch)
    other = ContinuousField(generate_multibody_batch(batch.batch_size, 499, batch.device))
    prev, _ = other.run(8)
    cold = f.start()
    warm = f.start(load=prev.load)
    assert torch.equal(cold.logits, warm.logits)
    assert torch.equal(cold.activity, warm.activity)
    assert cold.reference is warm.reference is None
    a, _ = f.run(8, state=cold)
    b, _ = f.run(8, state=warm)
    assert not torch.equal(a.logits, b.logits)
    assert torch.equal(f.start().load, cold.load)


def test_fixed_time_step_refinement_and_turn(batch):
    f = ContinuousField(batch)
    a, coarse = f.run(48, 0.125, record=True)
    b, fine = f.run(96, 0.0625, record=True)
    k1, k2 = first_turn(coarse.probabilities), first_turn(fine.probabilities)
    assert (k1 < 48).all() and (k2 < 96).all()
    assert (k1 - k2 / 2).abs().mean() * 0.125 < 0.3
    assert torch.equal(a.logits.argmax(-1), b.logits.argmax(-1))
    off, _ = ContinuousField(batch, FlowConfig(gain=0)).run(48)
    assert not torch.equal(a.logits.argmax(-1), off.logits.argmax(-1))


def test_final_verification_and_local_consolidation(batch):
    kernel = FieldMindKernel(batch.device)
    early = kernel.deliberate_continuous(batch, 1)
    assert not early["verified_final"].any()
    with pytest.raises(ValueError, match="two self-verified"):
        kernel.self_consolidate(batch, early, epochs=1)
    result = kernel.deliberate_continuous(batch, 95, state=early["state"])
    assert result["verified_final"].all()
    assert torch.equal(result["pred"], batch.y_star)
    report = kernel.self_consolidate(batch, result, epochs=1)
    assert report["self_verified_count"] == batch.batch_size
    assert not report["uses_ground_truth_labels"]
    warm = kernel.deliberate_continuous(batch, 3, use_cortex=True, use_hopfield=True)
    assert torch.isfinite(warm["state"].logits).all()
    assert all(p.grad is None for p in kernel.cortex.params().values())


def test_balanced_batch_has_no_single_factor_clue_and_one_solution():
    from fieldmind.continuous_bench import balanced_batch
    from fieldmind.multibody import ALL_EDGES, TRIADS

    b = balanced_batch(6, 405)
    assignments = torch.cartesian_prod(*([torch.arange(4)] * 6))
    valid = torch.ones((b.batch_size, len(assignments)), dtype=torch.bool)
    for factors, slots in ((b.W, ALL_EDGES), (b.T, TRIADS)):
        for factor, axes in zip(factors.unbind(1), slots):
            satisfied = factor == factor.amin(tuple(range(1, factor.ndim)), keepdim=True)
            for dim in range(1, factor.ndim):
                assert (satisfied.sum(dim) == 1).all()
            valid &= satisfied[(slice(None), *[assignments[:, a] for a in axes])]
    assert (valid.sum(1) == 1).all()
    assert torch.equal(assignments[valid.nonzero()[:, 1]], b.y_star)


def test_distinguish_missed_lost_and_recovered_solutions(batch):
    correct = batch.y_star
    wrong = (correct + 1) % 4
    candidates = torch.stack((wrong, wrong, wrong, wrong)).clone()
    candidates[1, :3] = correct[:3]
    candidates[2:, 0] = correct[0]
    candidates[-1, 1] = correct[1]
    report = hit_diagnostics(torch.nn.functional.one_hot(candidates, 4), batch)
    assert report == {"ever_correct": 3/8, "never_correct": 5/8,
                      "correct_then_lost": 1/8, "ever_left_correct": 2/8}


def test_invalid_integration_requests(batch):
    f = ContinuousField(batch)
    with pytest.raises(ValueError):
        FlowConfig(tau_activity=0)
    with pytest.raises(ValueError):
        f.run(1, float("nan"))
    with pytest.raises(ValueError):
        f.run(0)
    with pytest.raises(ValueError):
        f.run(5, replay=batch.h)
    with pytest.raises(ValueError):
        f.start(load=torch.ones(1, 1))
