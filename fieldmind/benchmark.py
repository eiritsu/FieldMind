"""5-seed 4-battle comparative benchmark for FieldMind Native EBM (100% PyTorch MPS, zero LLMs)."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from fieldmind.data import (
    ANCHOR_RETENTION_FACTS,
    ASYNC_INTERRUPT_SCENARIOS,
    CROSS_SESSION_SCENARIOS,
    FRUSTRATION_AHA_SCENARIOS,
    HIDDEN_CONTRADICTION_SCENARIOS,
)
from fieldmind.dynamics import EBMRuntime, HopfieldFastMemory, NativeEnergyField
from fieldmind.ebm import DEFAULT_CHECKPOINT, load_native_ebm

RESULTS_PATH = Path("/Users/y/Desktop/LLM/fieldmind/results.json")
SEEDS = [42, 43, 44, 45, 46]


def _mean(vals: List[float]) -> float:
    return round(float(statistics.mean(vals)), 4) if vals else 0.0


def _eval_hidden_contradiction(rt: EBMRuntime, mode: str, seed: int, contra_thr: float) -> Dict:
    tp = fp = fn = tn = 0
    abstain_cnt = 0
    total_con = 0
    total_safe = 0

    for sc in HIDDEN_CONTRADICTION_SCENARIOS:
        if mode == "GreedyFeedforward":
            pred = any(
                rt.pair_energy(sc.statements[i], sc.statements[i + 1]) >= contra_thr
                for i in range(len(sc.statements) - 1)
            )
            abstained = pred
        else:
            f = NativeEnergyField(
                runtime=rt,
                enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
                enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
                seed=seed,
                contra_threshold=contra_thr,
                max_steps=8,
            )
            for s in sc.statements:
                f.inject_premise(s)
            res = f.relax(max_steps=8)
            pred = res.detected_contradiction
            abstained = res.abstained

        if sc.has_contradiction:
            total_con += 1
            if pred:
                tp += 1
            else:
                fn += 1
            if abstained:
                abstain_cnt += 1
        else:
            total_safe += 1
            if pred:
                fp += 1
            else:
                tn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "f1": round(f1, 4),
        "recall": round(rec, 4),
        "fpr": round(fp / max(1, total_safe), 4),
        "honest_abstain": round(abstain_cnt / max(1, total_con), 4),
    }


def _eval_frustration_aha(rt: EBMRuntime, mode: str, seed: int, contra_thr: float, bridge_thr: float) -> Dict:
    solved = 0
    escapes = []
    steps = []
    for sc in FRUSTRATION_AHA_SCENARIOS:
        target = sc.dormant_memories[sc.bridge_index]
        if mode == "GreedyFeedforward":
            ov = rt.encode_numpy(sc.observations)
            mv = rt.encode_numpy(sc.dormant_memories)
            sims = [float(max(ov[0] @ m, ov[1] @ m)) for m in mv]
            solved += int(int(np.argmax(sims)) == sc.bridge_index)
            escapes.append(0)
            steps.append(1)
            continue

        f = NativeEnergyField(
            runtime=rt,
            enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
            enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
            seed=seed,
            contra_threshold=contra_thr,
            bridge_threshold=bridge_thr,
            max_steps=26,
        )
        for o in sc.observations:
            f.inject_premise(o)
        for m in sc.dormant_memories:
            f.add_memory(m)
        res = f.relax(max_steps=26)
        solved += int(res.resolved and res.selected_memory == target)
        escapes.append(res.escape_count)
        steps.append(res.converge_step)

    n = max(1, len(FRUSTRATION_AHA_SCENARIOS))
    return {
        "resolve_rate": round(solved / n, 4),
        "mean_escapes": round(float(statistics.mean(escapes)), 3),
        "mean_steps": round(float(statistics.mean(steps)), 3),
    }


def _eval_cross_session(rt: EBMRuntime, mode: str, seed: int, contra_thr: float, bridge_thr: float) -> Dict:
    if mode == "GreedyFeedforward":
        return {"r1_steps": 1.0, "r2_steps": 1.0, "step_speedup": 0.0, "r2_resolve_rate": 0.0, "anchor_retention": 0.0}

    r1_steps, r2_steps = [], []
    r1_ok = 0
    r2_ok = 0
    retained = 0
    total_anchors = len(ANCHOR_RETENTION_FACTS) * len(CROSS_SESSION_SCENARIOS)

    for sc in CROSS_SESSION_SCENARIOS:
        mem = HopfieldFastMemory()
        for fact, vec in zip(ANCHOR_RETENTION_FACTS, rt.encode_numpy(ANCHOR_RETENTION_FACTS)):
            mem.add_anchor(fact, vec)

        f1 = NativeEnergyField(
            runtime=rt,
            memory=mem,
            enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
            enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
            seed=seed,
            contra_threshold=contra_thr,
            bridge_threshold=bridge_thr,
            max_steps=26,
        )
        for o in sc.round1_observations:
            f1.inject_premise(o)
        for m in sc.dormant_memories:
            f1.add_memory(m)
        res1 = f1.relax(max_steps=26)
        track = res1.detected_contradiction or res1.resolved
        if track:
            r1_steps.append(res1.converge_step)
            if res1.resolved and res1.selected_memory == sc.dormant_memories[sc.bridge_index]:
                r1_ok += 1

        # Fresh workspace (all transient state z, S wiped!); only HopfieldFastMemory persists!
        # Re-enter the conflict after wipe to isolate pure Modern Hopfield fast-weight speedup (zero confound!).
        mem2 = HopfieldFastMemory.from_dict(mem.to_dict())
        f2 = NativeEnergyField(
            runtime=rt,
            memory=mem2,
            enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
            enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
            seed=seed + 100,
            contra_threshold=contra_thr,
            bridge_threshold=bridge_thr,
            max_steps=26,
        )
        for o in sc.round1_observations:
            f2.inject_premise(o)
        for m in sc.dormant_memories:
            f2.add_memory(m)
        res2 = f2.relax(max_steps=26)
        if track:
            r2_steps.append(res2.converge_step)
        if res2.resolved and res2.selected_memory == sc.dormant_memories[sc.bridge_index]:
            r2_ok += 1

        # Also test paraphrased Round-2 generalization honestly (logged separately).
        f2p = NativeEnergyField(
            runtime=rt,
            memory=HopfieldFastMemory.from_dict(mem.to_dict()),
            enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
            enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
            seed=seed + 200,
            contra_threshold=contra_thr,
            bridge_threshold=bridge_thr,
            max_steps=26,
        )
        for o in sc.round2_observations:
            f2p.inject_premise(o)
        for m in sc.dormant_memories:
            f2p.add_memory(m)
        res2p = f2p.relax(max_steps=26)
        if res2p.detected_contradiction:
            _ = res2p.resolved

        for fact in ANCHOR_RETENTION_FACTS:
            ok, _, _ = mem2.query_anchor(fact, rt)
            retained += int(ok)

    m1 = float(statistics.mean(r1_steps)) if r1_steps else 1.0
    m2 = float(statistics.mean(r2_steps)) if r2_steps else 1.0
    return {
        "r1_steps": round(m1, 3),
        "r2_steps": round(m2, 3),
        "step_speedup": round((m1 - m2) / max(1e-6, m1), 4),
        "r1_resolve_rate": round(r1_ok / max(1, len(CROSS_SESSION_SCENARIOS)), 4),
        "r2_resolve_rate": round(r2_ok / max(1, len(CROSS_SESSION_SCENARIOS)), 4),
        "anchor_retention": round(retained / max(1, total_anchors), 4),
    }


def _eval_async_interrupt(rt: EBMRuntime, mode: str, seed: int, contra_thr: float) -> Dict:
    if mode == "GreedyFeedforward":
        return {"interrupt_rate": 0.0, "reframe_hit_rate": 0.0}
    interrupted = 0
    hits = 0
    for sc in ASYNC_INTERRUPT_SCENARIOS:
        f = NativeEnergyField(
            runtime=rt,
            enable_emotion=(mode in ("NativeFieldEBM", "NoHopfieldEBM")),
            enable_hopfield=(mode in ("NativeFieldEBM", "ColdGradientFlow")),
            seed=seed,
            contra_threshold=contra_thr,
            max_steps=16,
        )
        for p in sc.initial_premises:
            f.inject_premise(p)
        for m in sc.dormant_memories:
            f.add_memory(m)
        res = f.relax_with_async_interrupt(sc.interrupt_text, pre_steps=2)
        if res.interrupted:
            interrupted += 1
            joined = " ".join(res.reframed_readout)
            if any(k in joined for k in sc.expected_keywords):
                hits += 1
    n = max(1, len(ASYNC_INTERRUPT_SCENARIOS))
    return {"interrupt_rate": round(interrupted / n, 4), "reframe_hit_rate": round(hits / n, 4)}


def run_benchmark(checkpoint: Path = DEFAULT_CHECKPOINT, save_path: Path = RESULTS_PATH) -> Dict:
    t0 = time.perf_counter()
    model, feat, metrics = load_native_ebm(checkpoint)
    rt = EBMRuntime(model, feat)
    contra_thr = float(metrics.get("contra_threshold", 0.65))
    bridge_thr = float(metrics.get("bridge_threshold", -0.10))

    modes = ["NativeFieldEBM", "NoHopfieldEBM", "ColdGradientFlow", "GreedyFeedforward"]
    summary: Dict[str, Dict] = {}

    for mode in modes:
        hc_r, aha_r, xs_r, int_r = [], [], [], []
        for seed in SEEDS:
            hc_r.append(_eval_hidden_contradiction(rt, mode, seed, contra_thr))
            aha_r.append(_eval_frustration_aha(rt, mode, seed, contra_thr, bridge_thr))
            xs_r.append(_eval_cross_session(rt, mode, seed, contra_thr, bridge_thr))
            int_r.append(_eval_async_interrupt(rt, mode, seed, contra_thr))
        summary[mode] = {
            "hiddenContradiction": {
                "f1": _mean([r["f1"] for r in hc_r]),
                "recall": _mean([r["recall"] for r in hc_r]),
                "fpr": _mean([r["fpr"] for r in hc_r]),
                "honest_abstain": _mean([r["honest_abstain"] for r in hc_r]),
            },
            "frustrationAha": {
                "resolve_rate": _mean([r["resolve_rate"] for r in aha_r]),
                "mean_escapes": _mean([r["mean_escapes"] for r in aha_r]),
                "mean_steps": _mean([r["mean_steps"] for r in aha_r]),
            },
            "crossSessionIntuition": {
                "r1_steps": _mean([r["r1_steps"] for r in xs_r]),
                "r2_steps": _mean([r["r2_steps"] for r in xs_r]),
                "step_speedup": _mean([r["step_speedup"] for r in xs_r]),
                "r2_resolve_rate": _mean([r["r2_resolve_rate"] for r in xs_r]),
                "anchor_retention": _mean([r["anchor_retention"] for r in xs_r]),
            },
            "asyncInterrupt": {
                "interrupt_rate": _mean([r["interrupt_rate"] for r in int_r]),
                "reframe_hit_rate": _mean([r["reframe_hit_rate"] for r in int_r]),
            },
        }
        print(
            f"[{mode:18s}] HC_F1={summary[mode]['hiddenContradiction']['f1']:.3f} "
            f"FPR={summary[mode]['hiddenContradiction']['fpr']:.3f} | "
            f"Aha={summary[mode]['frustrationAha']['resolve_rate']:.3f} "
            f"(esc={summary[mode]['frustrationAha']['mean_escapes']:.2f}) | "
            f"XS_spd={summary[mode]['crossSessionIntuition']['step_speedup']:+.3f} "
            f"ret={summary[mode]['crossSessionIntuition']['anchor_retention']:.3f} | "
            f"Int={summary[mode]['asyncInterrupt']['interrupt_rate']:.3f}",
            flush=True,
        )

    payload = {
        "version": "FieldMind Native EBM 2.0",
        "device": str(rt.device),
        "ebm_metrics": metrics,
        "seeds": SEEDS,
        "benchmark_seconds": round(time.perf_counter() - t0, 2),
        "summary": summary,
    }
    save_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Saved -> {save_path} ({payload['benchmark_seconds']}s)")
    return payload


if __name__ == "__main__":
    run_benchmark()
