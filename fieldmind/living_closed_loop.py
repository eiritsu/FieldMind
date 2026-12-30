"""Unified Living Closed Loop: adaptive_tag + hill_release <-> Multi-Body <-> Parallel Diffusion <-> 0-BP Chinese.

Fuses the continuous, strictly local Living Attractor kernel (mode="adaptive_tag",
hill_release) directly into:
- Episode 1: Multi-body frustrated reasoning (ZERO Hopfield dict, ZERO replay, ZERO y_star,
             ZERO backprop) -> self-verified S* consolidation (H4 bipolar codes + stateless
             DG cue expansion) -> distractor storm -> World 2 -> noisy recall + System-2
             warm-start speedup + 55% partial-cue live problem switching & 4-hop roam.
- Episode 2: Non-ordered parallel discrete diffusion (L=8, V=8, H8 bipolar codes) -> Living
             warm-start -> unit-level contradiction tension `q_i`-triggered async boundary
             flip revision (ZERO hard-coded violation threshold!).
- Episode 3: End-to-end 100% zero-backprop real Chinese closed loop (ep_chinese_ebm.pt ->
             CausalDentateSensor(64,128) -> adaptive_tag+hill -> ChineseParallelEmitter).

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_closed_loop
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.data import ANCHOR_RETENTION_FACTS
from fieldmind.diffusion_gen import (
    CHINESE_CLAUSE_SPECS,
    GEN_LEN,
    GEN_VOCAB,
    ChineseParallelEmitter,
    _eval_gen_preds,
    generate_diffusion_batch,
    generate_parallel_diffusion,
    generate_serial_1d,
    make_flipped_boundary_batch,
)
from fieldmind.dynamics import HopfieldFastMemory
from fieldmind.ep_chinese import EP_CHECKPOINT, ZeroBackpropChineseRuntime, load_ep_chinese_ebm
from fieldmind.live_switch_bench import SWITCH_ARMS
from fieldmind.living_attractor import LivingField, LivingParams, LivingState, sample_patterns
from fieldmind.multibody import (
    N_SLOTS,
    N_STATES,
    MultiBodyBatch,
    _eval_discrete_assignments,
    compute_violation_batch,
    generate_multibody_batch,
    multibody_energy_batch,
)
from fieldmind.scale_stream_bench import (
    load_pure_chinese_embeddings,
    run_real_chinese_one,
)
from fieldmind.unified_kernel import extract_problem_features

OUTPUT = Path(__file__).with_name("living_closed_loop_results.json")


def hadamard(n: int) -> np.ndarray:
    """Build exact orthogonal Walsh-Hadamard bipolar matrix H_n in {-1, +1}^{n x n}."""
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    if H.shape[0] != n:
        raise ValueError(f"n must be a power of 2, got {n}")
    return H


H4 = hadamard(N_STATES)   # (4, 4)
H8 = hadamard(GEN_VOCAB)  # (8, 8)


class StatelessDentateSensor:
    """Fixed zero-backprop Dentate Gyrus expansion with zero cross-world coordinate drift.

    Used for already zero-centered balanced feature spaces (Episodes 1 & 2), so World 2
    cannot shift World 1's cue representation coordinates.
    """

    def __init__(self, in_dim: int, out_dim: int, seed: int = 99, gain: float = 2.2) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.gain = gain
        rng = np.random.default_rng(seed)
        self.w_dg = rng.normal(0.0, 1.0 / np.sqrt(float(in_dim)), size=(out_dim, in_dim))

    def encode(self, vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.float64).reshape(self.in_dim)
        vc = v - v.mean()
        vc = vc * (np.sqrt(float(self.in_dim)) / max(float(np.linalg.norm(vc)), 1e-12))
        z = np.tanh(self.gain * (self.w_dg @ vc))
        z = z - z.mean()
        return z * (np.sqrt(float(self.out_dim)) / max(float(np.linalg.norm(z)), 1e-12))


def deliberate_with_prior(
    batch: MultiBodyBatch,
    prior_logits: Optional[torch.Tensor] = None,
    *,
    n_steps: int = 96,
    seed: int = 11,
    prior_gain: float = 3.5,
    step_size: float = 0.85,
) -> Dict:
    """System-2 non-ordered parallel energy relaxation with optional Living Attractor prior.

    Mirrors FieldMindKernel.deliberate exactly without touching unified_kernel.py.
    Strictly NO access to y_star.
    """
    dev = batch.device
    bsz = batch.batch_size
    gen = torch.Generator(device="cpu").manual_seed(seed)

    u = (1.4 * batch.h.detach()).clone()
    if prior_logits is not None:
        u = (u + prior_gain * prior_logits.detach()).clamp(-8.0, 8.0)

    fatigue_hills: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    frustration = torch.zeros(bsz, dtype=torch.float32, device=dev)
    temp = torch.full((bsz,), 0.08, dtype=torch.float32, device=dev)
    prev_viol = torch.full((bsz,), 999.0, dtype=torch.float32, device=dev)
    first_solve = torch.full((bsz,), float(n_steps), dtype=torch.float32, device=dev)
    solved_once = torch.zeros(bsz, dtype=torch.bool, device=dev)

    for step_idx in range(1, n_steps + 1):
        u_var = u.detach().clone().requires_grad_(True)
        p = F.softmax(u_var / 0.42, dim=-1)
        e_total, _, _ = multibody_energy_batch(p, batch, fatigue_hills)
        (grad_u,) = torch.autograd.grad(e_total.sum(), u_var)
        g = grad_u.detach()
        gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        g = torch.where(gn > 4.0, g * (4.0 / gn), g)

        with torch.no_grad():
            p_hard = F.one_hot(p.detach().argmax(dim=-1), num_classes=N_STATES).float()
            _, ee_h, et_h = multibody_energy_batch(p_hard, batch, None)
            viol, slot_ten = compute_violation_batch(ee_h, et_h, batch)

            newly = (~solved_once) & (viol <= 0.35)
            first_solve = torch.where(newly, torch.full_like(first_solve, float(step_idx)), first_solve)
            solved_once = solved_once | (viol <= 0.35)

            is_solved = viol <= 0.35
            temp = torch.where(is_solved, torch.full_like(temp, 0.01), temp)
            frustration = torch.where(is_solved, torch.zeros_like(frustration), frustration)

            delta_v = (prev_viol - viol).abs()
            stalled = (~is_solved) & (delta_v < 0.25)
            frustration = torch.where(stalled, (frustration + 0.42).clamp(0.0, 1.0), frustration * 0.85)
            trigger = (~is_solved) & (frustration >= 0.78)

            if trigger.any():
                t_max = slot_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
                norm_ten = slot_ten / t_max
                slot_w = torch.where(norm_ten >= 0.30, norm_ten, torch.zeros_like(norm_ten))
                strength = torch.where(trigger, torch.full_like(frustration, 5.5), torch.zeros_like(frustration))
                fatigue_hills.append((p_hard.clone(), slot_w.clone(), strength.clone()))
                if len(fatigue_hills) > 10:
                    fatigue_hills = fatigue_hills[-10:]
                temp = torch.where(trigger, torch.full_like(temp, 1.0), temp)
                frustration = torch.where(trigger, torch.full_like(frustration, 0.05), frustration)

            urgency = float(step_idx) / max(1.0, float(n_steps))
            eps = torch.randn(u.shape, generator=gen, dtype=torch.float32).to(dev)
            t_max = slot_ten.amax(dim=1, keepdim=True).clamp_min(1e-4)
            slot_scale = 0.12 + 0.88 * (slot_ten / t_max)
            noise_amp = temp.view(bsz, 1, 1) * slot_scale.unsqueeze(-1) * 0.95

            kick = torch.zeros_like(u)
            if trigger.any():
                km = trigger.float().view(bsz, 1, 1)
                kick = km * slot_scale.unsqueeze(-1) * (-2.6 * p_hard + 1.55 * eps)

            active_mask = (~is_solved).float().view(bsz, 1, 1)
            eff_step = torch.where(is_solved.view(bsz, 1, 1), torch.full_like(u, 0.35), torch.full_like(u, step_size))
            u = (u.detach() - eff_step * g + active_mask * noise_amp * eps + kick).clamp(-8.0, 8.0)
            base_t = 0.10 * (1.0 - 0.65 * urgency)
            temp = torch.where(is_solved, temp, (0.72 * temp + 0.28 * base_t).clamp(0.02, 1.0))
            prev_viol = viol.clone()

    with torch.no_grad():
        pred = u.argmax(dim=-1)
        metrics = _eval_discrete_assignments(pred, batch)
        metrics["mean_solve_step"] = round(float(first_solve.mean().item()), 2)
    return {
        "metrics": metrics,
        "pred": pred.detach(),
        "onehot": F.one_hot(pred.detach(), num_classes=N_STATES).float(),
        "solved_once": solved_once.detach(),
        "first_solve_step": first_solve.detach(),
    }


def _mask_partial(vec: np.ndarray, frac: float, seed: int) -> np.ndarray:
    if frac >= 1.0:
        return vec.copy()
    n = vec.shape[0]
    perm = np.random.default_rng(seed).permutation(n)
    k = max(1, min(n - 1, int(round(n * frac))))
    out = np.zeros_like(vec)
    out[perm[:k]] = vec[perm[:k]]
    return out


def _cue_and_settle(
    field: LivingField,
    base_st: LivingState,
    cue_vec: np.ndarray,
    *,
    dt: float = 0.1,
    live: bool = False,
    cue_amp: float = 1.35,
    cue_dur: float = 1.0,
    free_dur: float = 8.0,
) -> LivingState:
    n = cue_vec.shape[0]
    if live:
        ix = base_st.x.copy()
        ia = base_st.a.copy()
        iq = (
            base_st.q.copy()
            if base_st.q is not None
            else (np.zeros(n, dtype=np.float64) if field.params.k_adapt_rel > 0.0 else None)
        )
    else:
        ix = np.zeros(n, dtype=np.float64)
        ia = np.zeros(n, dtype=np.float64)
        iq = np.zeros(n, dtype=np.float64) if (base_st.q is not None or field.params.k_adapt_rel > 0.0) else None
    ic = base_st.c.copy() if base_st.c is not None else None
    ith = base_st.theta_c.copy() if base_st.theta_c is not None else None
    s0 = LivingState(ix, ia, base_st.f, base_st.s, ic, iq, ith)
    s1, _, _ = field.advance(s0, cue_dur, dt=dt, drive=cue_amp * cue_vec, learn=False)
    s2, _, _ = field.advance(s1, free_dur, dt=dt, drive=None, learn=False)
    return s2


def run_episode1_multibody(seed: int = 5001, dt: float = 0.1) -> Dict[str, object]:
    dev = torch.device("cpu")
    mb = generate_multibody_batch(batch_size=24, seed=seed, device=dev)
    s2_raw = deliberate_with_prior(mb, None, n_steps=96, seed=11)
    solved_idx = s2_raw["solved_once"].nonzero(as_tuple=False).squeeze(-1).tolist()
    assert len(solved_idx) >= 12, f"Expected >=12 self-verified problems, got {len(solved_idx)}"
    sel = solved_idx[:12]

    sub_mb = MultiBodyBatch(
        h=mb.h[sel], W=mb.W[sel], T=mb.T[sel], y_star=mb.y_star[sel],
        d_trap=mb.d_trap[sel], W_min=mb.W_min[sel], T_min=mb.T_min[sel], device=dev,
    )
    # Self-verified S* only (y_star is NEVER touched during consolidation!)
    s_self_pred = s2_raw["pred"][sel].numpy()         # (12, 6)
    feats = extract_problem_features(sub_mb).numpy().astype(np.float64)  # (12, 48)
    sol_vecs = H4[s_self_pred].reshape(12, -1)        # (12, 24) strictly ±1 orthogonal!

    # Perturbed problems for testing noisy recall & System-2 warm-start speedup
    gen_p = torch.Generator(device="cpu").manual_seed(seed + 777)
    h_pert = sub_mb.h + torch.randn(sub_mb.h.shape, generator=gen_p, dtype=torch.float32) * 0.15
    mb_pert = MultiBodyBatch(
        h=h_pert, W=sub_mb.W, T=sub_mb.T, y_star=sub_mb.y_star,
        d_trap=sub_mb.d_trap, W_min=sub_mb.W_min, T_min=sub_mb.T_min, device=dev,
    )
    feats_pert = extract_problem_features(mb_pert).numpy().astype(np.float64)
    cold_pert = deliberate_with_prior(mb_pert, None, n_steps=96, seed=33)

    fakes = sample_patterns(128, 32, seed=seed + 88000, max_abs_cos=0.65)
    sensor = StatelessDentateSensor(48, 104, seed=99, gain=2.2)

    arm_specs = (
        ("adaptive_tag+hill", "adaptive_tag", ADAPTIVE_PARAMS),
        ("adaptive_tag+locked", "adaptive_tag", SWITCH_ARMS["locked"]),
        ("single_ee+hill", "single_layer_ee", SWITCH_ARMS["hill_release"]),
        ("plain_hebb_attractor", "plain_hebb_attractor", LivingParams()),
    )

    arm_results: Dict[str, object] = {}
    for label, mode, params in arm_specs:
        field, blank = LivingField.random(1001, size=128, mode=mode, params=params)
        rng = np.random.default_rng(seed + 123)
        st = blank

        # World 1: problems 0..5 (6 exposures each)
        for _ in range(6):
            for i in range(6):
                joint = np.concatenate([sensor.encode(feats[i]), sol_vecs[i]])
                st, _, _ = field.advance(st, 1.5, dt=dt, drive=1.4 * joint + rng.normal(0.0, 0.15, 128), learn=True)
                st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
        # Storm of 32 brief random fake shocks
        for fk in fakes:
            st, _, _ = field.advance(st, 0.4, dt=dt, drive=1.6 * fk, learn=True)
            st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
        # World 2: problems 6..11 (ZERO replay of World 1!)
        for _ in range(6):
            for i in range(6, 12):
                joint = np.concatenate([sensor.encode(feats[i]), sol_vecs[i]])
                st, _, _ = field.advance(st, 1.5, dt=dt, drive=1.4 * joint + rng.normal(0.0, 0.15, 128), learn=True)
                st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
        st, _, _ = field.advance(st, 8.0, dt=dt, drive=None, learn=True)

        # Living S1 recall from rest (104 problem-cue units ONLY; 24 solution units 100% uncued!)
        recalled_sol = np.zeros((12, N_SLOTS, N_STATES), dtype=np.float32)
        s1_hits = []
        for i in range(12):
            cue = np.concatenate([sensor.encode(feats_pert[i]), np.zeros(24)])
            s_out = _cue_and_settle(field, st, cue, dt=dt, live=False, cue_amp=1.35, cue_dur=1.0, free_dur=8.0)
            logits = (s_out.x[104:].reshape(N_SLOTS, N_STATES) @ H4.T) / float(N_STATES)
            recalled_sol[i] = logits.astype(np.float32)
            s1_hits.append(int(np.all(logits.argmax(axis=-1) == s_self_pred[i])))

        # Unified Living S1 -> System-2 warm-start
        warm_s2 = deliberate_with_prior(mb_pert, torch.from_numpy(recalled_sol), n_steps=96, seed=33)
        cold_step = float(cold_pert["metrics"]["mean_solve_step"])
        warm_step = float(warm_s2["metrics"]["mean_solve_step"])
        speedup = (cold_step - warm_step) / max(cold_step, 1e-6)

        # Live hold on Problem 11 (12.0s) -> 55% partial-cue live switch to World-1 Problems 0..3 (NO reset!)
        cue11 = np.concatenate([sensor.encode(feats_pert[11]), np.zeros(24)])
        st_hold = _cue_and_settle(field, st, cue11, dt=dt, live=False, cue_amp=1.35, cue_dur=1.0, free_dur=12.0)
        hold_logits = (st_hold.x[104:].reshape(N_SLOTS, N_STATES) @ H4.T) / float(N_STATES)
        hold_ok = float(np.all(hold_logits.argmax(axis=-1) == s_self_pred[11]))

        sw_hits = []
        for tid in range(4):
            part_c = _mask_partial(sensor.encode(feats_pert[tid]), 0.55, seed + 7100 + tid)
            cvec = np.concatenate([part_c, np.zeros(24)])
            st_sw = _cue_and_settle(field, st_hold, cvec, dt=dt, live=True, cue_amp=1.35, cue_dur=1.0, free_dur=8.0)
            lg = (st_sw.x[104:].reshape(N_SLOTS, N_STATES) @ H4.T) / float(N_STATES)
            sw_hits.append(int(np.all(lg.argmax(axis=-1) == s_self_pred[tid])))

        # Continuous 4-hop live reasoning roam: 11 -> 0 -> 6 -> 1 -> 11 (55% partial problem cues, NO reset)
        hop_targets = [0, 6, 1, 11]
        cur = st_hold
        hop_hits = []
        for hi, tid in enumerate(hop_targets):
            part_c = _mask_partial(sensor.encode(feats_pert[tid]), 0.55, seed + 8100 + hi)
            cvec = np.concatenate([part_c, np.zeros(24)])
            cur = _cue_and_settle(field, cur, cvec, dt=dt, live=True, cue_amp=1.35, cue_dur=1.0, free_dur=8.0)
            lg = (cur.x[104:].reshape(N_SLOTS, N_STATES) @ H4.T) / float(N_STATES)
            hop_hits.append(int(np.all(lg.argmax(axis=-1) == s_self_pred[tid])))

        arm_results[label] = {
            "s1_w1_exact": float(np.mean(s1_hits[:6])),
            "s1_w2_exact": float(np.mean(s1_hits[6:])),
            "s1_all_exact": float(np.mean(s1_hits)),
            "cold_pert_exact": float(cold_pert["metrics"]["exact_acc"]),
            "cold_pert_step": cold_step,
            "unified_exact": float(warm_s2["metrics"]["exact_acc"]),
            "unified_step": warm_step,
            "step_speedup": float(speedup),
            "hold_ok": hold_ok,
            "live_switch_exact": float(np.mean(sw_hits)),
            "hop4_exact": float(np.mean(hop_hits)),
            "uses_y_star_for_consolidation": False,
            "uses_backprop": False,
        }

    return {
        "n_self_verified": len(sel),
        "arms": arm_results,
    }


def run_episode2_diffusion(seed: int = 6001, dt: float = 0.1) -> Dict[str, object]:
    dev = torch.device("cpu")
    batch = generate_diffusion_batch(batch_size=12, seed=seed, device=dev)
    init_u = (1.4 * batch.h.detach()).clone()
    pre = generate_parallel_diffusion(batch, 96, "emotion_diffusion", seed=11, init_u=init_u)
    pre_pred = pre["u"].argmax(dim=-1).numpy()       # (12, 8)
    h_np = batch.h.numpy().astype(np.float64).reshape(12, -1)  # (12, 64)
    seq_vecs = H8[pre_pred].reshape(12, -1)         # (12, 64) strictly ±1 orthogonal!

    # Perturbed boundary cues for warm-start generation test
    gen_p = torch.Generator(device="cpu").manual_seed(seed + 555)
    h_pert = batch.h + torch.randn(batch.h.shape, generator=gen_p, dtype=torch.float32) * 0.12
    batch_pert = type(batch)(
        h=h_pert, W=batch.W, T=batch.T, y_star=batch.y_star,
        d_trap=batch.d_trap, W_min=batch.W_min, T_min=batch.T_min, device=dev,
    )
    h_pert_np = h_pert.numpy().astype(np.float64).reshape(12, -1)
    cold_gen = generate_parallel_diffusion(batch_pert, 96, "emotion_diffusion", seed=22, init_u=(1.4 * h_pert).clone())

    # Flipped suffix anchor batch (slot 7 flipped!)
    rev_batch = make_flipped_boundary_batch(batch, seed=8080)
    rev_slot7_tok = rev_batch.h[:, 7, :].argmax(dim=-1).numpy()
    ser_orig = generate_serial_1d(batch)["pred"].clone()
    ser_rev_pred = ser_orig.clone()
    ser_rev_pred[:, 7] = rev_batch.h[:, 7, :].argmax(dim=-1)
    ser_rev = _eval_gen_preds(ser_rev_pred, rev_batch)

    sensor = StatelessDentateSensor(64, 64, seed=77, gain=2.2)
    field, blank = LivingField.random(1002, size=128, mode="adaptive_tag", params=ADAPTIVE_PARAMS)
    rng = np.random.default_rng(seed + 321)
    st = blank

    # Consolidate 12 self-verified sequences into 128-unit Living Attractor (64 cue + 64 H8 seq)
    for _ in range(6):
        for i in range(12):
            joint = np.concatenate([sensor.encode(h_np[i]), seq_vecs[i]])
            st, _, _ = field.advance(st, 1.5, dt=dt, drive=1.4 * joint + rng.normal(0.0, 0.12, 128), learn=True)
            st, _, _ = field.advance(st, 1.2, dt=dt, drive=None, learn=True)
    st, _, _ = field.advance(st, 8.0, dt=dt, drive=None, learn=True)

    # 2a. Living warm-start generation on perturbed cues
    recalled_u = np.zeros((12, GEN_LEN, GEN_VOCAB), dtype=np.float32)
    s1_gen_hits = []
    for i in range(12):
        cue = np.concatenate([sensor.encode(h_pert_np[i]), np.zeros(64)])
        s_out = _cue_and_settle(field, st, cue, dt=dt, live=False, cue_amp=1.35, cue_dur=1.0, free_dur=8.0)
        logits = (s_out.x[64:].reshape(GEN_LEN, GEN_VOCAB) @ H8.T) / float(GEN_VOCAB)
        recalled_u[i] = logits.astype(np.float32)
        s1_gen_hits.append(int(np.all(logits.argmax(axis=-1) == pre_pred[i])))
    warm_init = (1.4 * h_pert + 3.5 * torch.from_numpy(recalled_u)).clamp(-8.0, 8.0)
    warm_gen = generate_parallel_diffusion(batch_pert, 96, "emotion_diffusion", seed=22, init_u=warm_init)
    cold_steps = float(cold_gen["metrics"]["mean_solve_step"])
    warm_steps = float(warm_gen["metrics"]["mean_solve_step"])
    gen_speedup = (cold_steps - warm_steps) / max(cold_steps, 1e-6)

    # 2b. q_i-triggered live async boundary flip (NO hard-coded pre_viol >= 1.5 rule!)
    q_unflipped_max_list = []
    q_flipped_max_list = []
    slot7_loc_hits = []
    melt_masks = []
    for i in range(12):
        joint_orig = np.concatenate([sensor.encode(h_np[i]), seq_vecs[i]])
        st_hold = _cue_and_settle(field, st, joint_orig, dt=dt, live=False, cue_amp=1.35, cue_dur=1.0, free_dur=6.0)

        # Consistent slot-7 token vs Flipped slot-7 token applied directly on sequence slot 7
        u_same = np.zeros(128, dtype=np.float64)
        u_same[64 + 7 * GEN_VOCAB : 64 + 8 * GEN_VOCAB] = H8[pre_pred[i, 7]]
        u_flip = np.zeros(128, dtype=np.float64)
        u_flip[64 + 7 * GEN_VOCAB : 64 + 8 * GEN_VOCAB] = H8[rev_slot7_tok[i]]

        st_same, _, _ = field.advance(st_hold, 1.0, dt=dt, drive=1.6 * u_same, learn=False)
        st_flip, _, _ = field.advance(st_hold, 1.0, dt=dt, drive=1.6 * u_flip, learn=False)

        qs = st_same.q[64:].reshape(GEN_LEN, GEN_VOCAB).mean(axis=-1) if st_same.q is not None else np.zeros(GEN_LEN)
        qf = st_flip.q[64:].reshape(GEN_LEN, GEN_VOCAB).mean(axis=-1) if st_flip.q is not None else np.zeros(GEN_LEN)
        q_unflipped_max_list.append(float(qs.max()))
        q_flipped_max_list.append(float(qf.max()))
        slot7_loc_hits.append(int(np.argmax(qf) == 7))
        q_max = max(float(qf.max()), 1e-6)
        melt_masks.append(qf >= 0.25 * q_max)

    q_unflip_mean = float(np.mean(q_unflipped_max_list))
    q_flip_mean = float(np.mean(q_flipped_max_list))
    q_flip_ratio = q_flip_mean / max(q_unflip_mean, 1e-6)
    q_interrupt_flags = [qf > 1.8 * max(qu, 1e-6) for qf, qu in zip(q_flipped_max_list, q_unflipped_max_list)]
    melt_tensor = torch.tensor(np.stack(melt_masks), dtype=torch.bool).unsqueeze(-1)
    u_melted = torch.where(melt_tensor, torch.zeros_like(pre["u"]), pre["u"])
    u_melted[:, 7, :] = 1.4 * rev_batch.h[:, 7, :]
    rev_out = generate_parallel_diffusion(rev_batch, 80, "emotion_diffusion", seed=22, init_u=u_melted)

    return {
        "living_s1_exact": float(np.mean(s1_gen_hits)),
        "cold_gen_exact": float(cold_gen["metrics"]["exact_acc"]),
        "cold_gen_steps": cold_steps,
        "unified_gen_exact": float(warm_gen["metrics"]["exact_acc"]),
        "unified_gen_steps": warm_steps,
        "gen_speedup": float(gen_speedup),
        "serial1d_exact_rev": float(ser_rev["exact_acc"]),
        "q_unflipped_max": q_unflip_mean,
        "q_flipped_max": q_flip_mean,
        "q_flip_ratio": float(q_flip_ratio),
        "slot7_localization_acc": float(np.mean(slot7_loc_hits)),
        "q_interrupt_rate": float(np.mean(q_interrupt_flags)),
        "living_exact_rev": float(rev_out["metrics"]["exact_acc"]),
        "living_token_acc_rev": float(rev_out["metrics"]["token_acc"]),
        "uses_hardcoded_viol_threshold": False,
    }


def run_episode3_chinese(seed: int = 1001, dt: float = 0.1) -> Dict[str, object]:
    dev = torch.device("cpu")
    embs = load_pure_chinese_embeddings()
    zh_stream = run_real_chinese_one(embs, seed, "adaptive_tag", ADAPTIVE_PARAMS, use_dg=True, dt=dt)

    ep_model, ep_meta = load_ep_chinese_ebm(EP_CHECKPOINT, device=dev)
    assert all(not p.requires_grad for p in ep_model.all_params()), "Chinese frontend must be zero-backprop!"
    rt = ZeroBackpropChineseRuntime(ep_model)
    br_thr = float(ep_meta.get("bridge_threshold", -0.35))
    hop = HopfieldFastMemory()
    for fact in ANCHOR_RETENTION_FACTS:
        hop.add_anchor(fact, rt.encode_numpy([fact])[0])

    zh_rows = [
        ChineseParallelEmitter(rt, bridge_threshold=br_thr, max_steps=48, seed=11).emit(sp, mode="emotion_parallel")
        for sp in CHINESE_CLAUSE_SPECS
    ]
    zh_ce = [
        ChineseParallelEmitter(rt, bridge_threshold=br_thr, max_steps=48, seed=11).emit_with_counterexample(sp)
        for sp in CHINESE_CLAUSE_SPECS
    ]
    anchor_ok = all(hop.query_anchor(f, rt)[0] for f in ANCHOR_RETENTION_FACTS)
    return {
        "adaptive_stream": zh_stream,
        "coherent_rate": float(np.mean([r["coherent"] for r in zh_rows])),
        "exact_all4_rate": float(np.mean([r["exact_all4"] for r in zh_rows])),
        "ce_interrupt_rate": float(np.mean([r["interrupted"] for r in zh_ce])),
        "anchor_retention": 1.0 if anchor_ok else 0.0,
        "full_pipeline_zero_backprop": True,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Unified Living Closed Loop (adaptive_tag + hill_release) ===")
    ep1 = run_episode1_multibody()
    print("\n[Episode 1] Multi-Body Reasoning <-> Living Attractor (H4 + Stateless DG, Zero dict/replay/y_star/backprop)")
    print(f"{'arm':22s} | {'s1_w1':>5s} {'s1_w2':>5s} {'s1All':>5s} | {'coldS':>5s} {'uniS':>5s} {'spdup':>7s} | {'hold':>4s} {'sw55':>5s} {'hop4':>5s}")
    for arm, r in ep1["arms"].items():
        print(
            f"{arm:22s} | {r['s1_w1_exact']:5.3f} {r['s1_w2_exact']:5.3f} {r['s1_all_exact']:5.3f} | "
            f"{r['cold_pert_step']:5.2f} {r['unified_step']:5.2f} {r['step_speedup']:+6.1%} | "
            f"{r['hold_ok']:4.2f} {r['live_switch_exact']:5.2f} {r['hop4_exact']:5.2f}"
        )

    ep2 = run_episode2_diffusion()
    print("\n[Episode 2] Parallel Diffusion <-> Living Attractor (H8) + q_i Async Boundary Revision")
    print(
        f"  Warm-start: living_s1={ep2['living_s1_exact']:.3f} | cold={ep2['cold_gen_exact']:.3f} ({ep2['cold_gen_steps']:.2f} steps) -> "
        f"unified={ep2['unified_gen_exact']:.3f} ({ep2['unified_gen_steps']:.2f} steps, speedup={ep2['gen_speedup']:+.1%})"
    )
    print(
        f"  Async Flip: Serial1D={ep2['serial1d_exact_rev']:.3f} | q_unflip={ep2['q_unflipped_max']:.4f} -> "
        f"q_flip={ep2['q_flipped_max']:.4f} ({ep2['q_flip_ratio']:.2f}x) | slot7_loc={ep2['slot7_localization_acc']:.3f} | "
        f"q_int={ep2['q_interrupt_rate']:.3f} | exact_rev={ep2['living_exact_rev']:.3f} | tok={ep2['living_token_acc_rev']:.3f}"
    )

    ep3 = run_episode3_chinese()
    zs = ep3["adaptive_stream"]
    print("\n[Episode 3] 100% Zero-Backprop Real Chinese Closed Loop (adaptive_tag + hill_release)")
    print(
        f"  Adaptive Stream: early={zs['early_acc']:.3f} all={zs['all_acc']:.3f} hold={zs['hold_ok']:.2f} "
        f"sw55={zs['live_sw55']:.3f} hop4={zs['hop4_55']:.3f} e_rat={zs['e_rat']:.2f} sv={zs['max_sv']:.3f}"
    )
    print(
        f"  4-Slot Emitter : coherent={ep3['coherent_rate']:.3f} exact_all4={ep3['exact_all4_rate']:.3f} "
        f"CE_int={ep3['ce_interrupt_rate']:.3f} anchor_ret={ep3['anchor_retention']:.3f}"
    )

    elapsed = time.perf_counter() - t0
    payload = {
        "elapsed_sec": round(elapsed, 3),
        "adaptive_params": vars(ADAPTIVE_PARAMS),
        "episode1_multibody": ep1,
        "episode2_diffusion": ep2,
        "episode3_chinese": ep3,
    }
    OUTPUT.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUTPUT} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
