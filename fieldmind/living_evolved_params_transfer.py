"""Zero-shot cross-domain transfer of MPS-evolved biophysical `LivingParams` into real code/OSS sandboxes.

Plugs the exact 13-gene genomes discovered on Apple Silicon MPS (`N=128, B=128` POET & Direct, and
`N=64, B=64` POET) directly — with ZERO retuning — into BOTH:
1. Real Open-Source PyPI `pytest` Sandbox (`iniconfig 2.3.1`, shock, `idna 3.20`, retention, and
   unseen held-out `packaging 26.3` under OS read-only `0o444`/`0o555` SHA-256 `ImmutableOSSPytestGate`).
2. Real Multi-File Synthetic Code Repo Sandbox (`alpha_shop`, regression, shock, `beta_ledger`,
   `gamma_macro`, `alpha_ret`, and unseen held-out `delta_finance` via `living_rsi_sandbox`).

Compares 6 biophysical parameter arms under the exact same evolved `Gen 5` cognitive kernel:
- `hand_baseline_oss` (current hand-tuned baseline: `ADAPTIVE_PARAMS` + `k_adapt_rel=3.5, q0_rel=0.35`)
- `default_adaptive_zero_rel` (plain `ADAPTIVE_PARAMS`, `k_adapt_rel=0.0`)
- `gen0_naive_unevolved` (pre-evolution naive genome)
- `evolved_n64_poet_best` (loaded from `living_mps_qd_poet_results.json`)
- `evolved_n128_poet_best` (loaded from `living_mps_n128_b128_results.json`)
- `evolved_n128_direct_best` (loaded from `living_mps_n128_b128_results.json`)

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_evolved_params_transfer
"""

from __future__ import annotations

import concurrent.futures
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.living_attractor import LivingParams
from fieldmind.living_mps_qd_poet import (
    DEFAULT_ADAPTIVE_GENOME,
    GEN0_NAIVE_GENOME,
    GENE_NAMES,
    LivingGenome,
)
from fieldmind.living_oss_pytest_sandbox import ImmutableOSSPytestGate, _run_oss_kernel_session
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    _build_and_run_kernel_session,
    apply_self_ast_mutation,
)

N64_RESULTS = Path(__file__).with_name("living_mps_qd_poet_results.json")
N128_RESULTS = Path(__file__).with_name("living_mps_n128_b128_results.json")
OUTPUT = Path(__file__).with_name("living_evolved_params_transfer_results.json")

ARM_ORDER: Tuple[str, ...] = (
    "hand_baseline_oss",
    "default_adaptive_zero_rel",
    "gen0_naive_unevolved",
    "evolved_n64_poet_best",
    "evolved_n128_poet_best",
    "evolved_n128_direct_best",
)


def _genome_from_dict(d: Dict[str, object]) -> LivingGenome:
    return LivingGenome(**{k: float(d[k]) for k in GENE_NAMES})  # type: ignore[arg-type]


def _pick_best_seed_genome(per_seed: Sequence[Dict[str, object]]) -> Tuple[LivingGenome, Dict[str, object]]:
    best = max(per_seed, key=lambda r: float(r["ood_fitness"]))  # type: ignore[arg-type]
    gd = best["best_genome"]
    assert isinstance(gd, dict)
    return _genome_from_dict(gd), {
        "source_seed": int(best["seed"]),  # type: ignore[arg-type]
        "source_ood_fitness": float(best["ood_fitness"]),  # type: ignore[arg-type]
        "source_hist_retention": float(best.get("hist_retention", 0.0)),  # type: ignore[arg-type]
    }


def _params_summary(p: LivingParams) -> Dict[str, object]:
    return {k: (bool(getattr(p, k)) if isinstance(getattr(p, k), bool) else round(float(getattr(p, k)), 4)) for k in (*GENE_NAMES, "rel_hill", "tag_power")}


def load_transfer_param_arms() -> Dict[str, Dict[str, object]]:
    """Load all 6 biophysical `LivingParams` arms directly from persisted MPS JSON results."""
    n64_data = json.loads(N64_RESULTS.read_text(encoding="utf-8"))
    n128_data = json.loads(N128_RESULTS.read_text(encoding="utf-8"))

    g_n64_poet, m_n64_poet = _pick_best_seed_genome(n64_data["poet_3seed"]["mps_poet_qd_coevolve"]["per_seed"])
    g_n128_poet, m_n128_poet = _pick_best_seed_genome(n128_data["poet_n128_b128"]["mps_poet_qd_coevolve"]["per_seed"])
    g_n128_dir, m_n128_dir = _pick_best_seed_genome(n128_data["poet_n128_b128"]["mps_qd_direct_extreme"]["per_seed"])

    hand_params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
    arms: Dict[str, Dict[str, object]] = {
        "hand_baseline_oss": {
            "params": hand_params,
            "summary": _params_summary(hand_params),
            "meta": {"origin": "hand_tuned_sandbox_baseline"},
        },
        "default_adaptive_zero_rel": {
            "params": DEFAULT_ADAPTIVE_GENOME.to_living_params(),
            "summary": _params_summary(DEFAULT_ADAPTIVE_GENOME.to_living_params()),
            "meta": {"origin": "ADAPTIVE_PARAMS_default_k5"},
        },
        "gen0_naive_unevolved": {
            "params": GEN0_NAIVE_GENOME.to_living_params(),
            "summary": _params_summary(GEN0_NAIVE_GENOME.to_living_params()),
            "meta": {"origin": "GEN0_NAIVE_GENOME_pre_evolution"},
        },
        "evolved_n64_poet_best": {
            "params": g_n64_poet.to_living_params(),
            "summary": _params_summary(g_n64_poet.to_living_params()),
            "meta": {"origin": str(N64_RESULTS.name), **m_n64_poet},
        },
        "evolved_n128_poet_best": {
            "params": g_n128_poet.to_living_params(),
            "summary": _params_summary(g_n128_poet.to_living_params()),
            "meta": {"origin": str(N128_RESULTS.name), **m_n128_poet},
        },
        "evolved_n128_direct_best": {
            "params": g_n128_dir.to_living_params(),
            "summary": _params_summary(g_n128_dir.to_living_params()),
            "meta": {"origin": str(N128_RESULTS.name), **m_n128_dir},
        },
    }
    return arms


def make_gen5_kernel_source() -> str:
    src = GEN0_KERNEL_SOURCE
    for op in range(5):
        src, ok = apply_self_ast_mutation(src, op)
        assert ok, f"Failed to apply Gen 5 AST mutation op={op}"
    return src


def _eval_oss_arm_seed(job: Tuple[str, LivingParams, int]) -> Dict[str, object]:
    arm_name, params, seed = job
    t0 = time.perf_counter()
    ksrc = make_gen5_kernel_source()
    with ImmutableOSSPytestGate() as gate, tempfile.TemporaryDirectory(prefix="fieldmind_xfer_oss_") as td:
        kp = Path(td) / "gen5_kernel.py"
        kp.write_text(ksrc, encoding="utf-8")
        ok_b = gate.verify_integrity()
        dev_rep = _run_oss_kernel_session(kp, gate.gate_dir, seed=seed, mode="dev", field_params=params)
        ood_rep = _run_oss_kernel_session(kp, gate.gate_dir, seed=seed, mode="ood", field_params=params)
        ok_a = gate.verify_integrity()
    return {
        "arm": arm_name,
        "seed": int(seed),
        "integrity_ok": bool(ok_b and ok_a),
        "dev_score": float(dev_rep["dev_score"]),
        "iniconfig": float(dev_rep["iniconfig"]),
        "shk": float(dev_rep["shk"]),
        "idna": float(dev_rep["idna"]),
        "iniconfig_ret": float(dev_rep["iniconfig_ret"]),
        "ood_packaging": float(ood_rep["ood_score"]),
        "n_slots": int(dev_rep["n_slots"]),
        "n_macros": int(dev_rep["n_macros"]),
        "n_macros_ood": int(ood_rep["n_macros_ood"]),
        "pytest_subprocesses": int(dev_rep["pytest_subprocesses"]) + int(ood_rep["pytest_subprocesses"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _eval_code_arm_seed(job: Tuple[str, LivingParams, int]) -> Dict[str, object]:
    arm_name, params, seed = job
    t0 = time.perf_counter()
    ksrc = make_gen5_kernel_source()
    with tempfile.TemporaryDirectory(prefix="fieldmind_xfer_code_") as td:
        kp = Path(td) / "gen5_kernel.py"
        kp.write_text(ksrc, encoding="utf-8")
        dev_rep = _build_and_run_kernel_session(kp, seed=seed, mode="dev", field_params=params)
        tv = dev_rep.get("grown_macros", [])
        ood_rep = _build_and_run_kernel_session(
            kp,
            seed=seed,
            mode="ood",
            transfer_vocab=tv if isinstance(tv, list) else [],
            field_params=params,
        )
    return {
        "arm": arm_name,
        "seed": int(seed),
        "integrity_ok": True,
        "dev_score": float(dev_rep["dev_score"]),
        "a1": float(dev_rep["a1"]),
        "reg": float(dev_rep["reg"]),
        "shk": float(dev_rep["shk"]),
        "b1": float(dev_rep["b1"]),
        "c1": float(dev_rep["c1"]),
        "a_ret": float(dev_rep["a_ret"]),
        "ood_delta": float(ood_rep["ood_score"]),
        "ood_d": float(ood_rep["ood_d"]),
        "ood_reg": float(ood_rep["ood_reg"]),
        "ood_shk": float(ood_rep["ood_shk"]),
        "n_slots": int(dev_rep["n_slots"]),
        "n_macros": int(dev_rep["n_macros"]),
        "subprocesses": int(dev_rep["subprocesses"]) + int(ood_rep["subprocesses"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _aggregate_suite(rows: Sequence[Dict[str, object]], metric_keys: Sequence[str]) -> Dict[str, Dict[str, object]]:
    out: Dict[str, Dict[str, object]] = {}
    for arm in ARM_ORDER:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        mean_m = {k: round(float(np.mean([float(r[k]) for r in sub])), 4) for k in metric_keys}
        mean_m["integrity_all_ok"] = float(all(bool(r["integrity_ok"]) for r in sub))
        out[arm] = {"mean": mean_m, "per_seed": sub}
    return out


def run_evolved_params_transfer_benchmark(
    seeds: Sequence[int] = (0, 1),
    *,
    max_workers: int = 4,
    arm_names: Sequence[str] = ARM_ORDER,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    arms = load_transfer_param_arms()
    print("=== Zero-Shot Transfer of MPS-Evolved LivingParams -> Real Code & OSS Pytest Sandboxes ===", flush=True)
    for name in arm_names:
        s = arms[name]["summary"]
        m = arms[name]["meta"]
        assert isinstance(s, dict) and isinstance(m, dict)
        print(
            f"  [{name:26s}] beta={s['beta']:.2f} k_rel={s['k_adapt_rel']:.2f} q0={s['q0_rel']:.2f} "
            f"eta={s['eta_tag']:.2f} lam={s['lambda_tag']:.2f} c_fl={s['c_floor']:.3f} | {m}",
            flush=True,
        )

    oss_jobs: List[Tuple[str, LivingParams, int]] = [
        (name, arms[name]["params"], int(s))  # type: ignore[misc]
        for name in arm_names
        for s in seeds
    ]
    code_jobs: List[Tuple[str, LivingParams, int]] = [
        (name, arms[name]["params"], int(s))  # type: ignore[misc]
        for name in arm_names
        for s in seeds
    ]

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        oss_rows = list(ex.map(_eval_oss_arm_seed, oss_jobs))
    oss_keys = ("dev_score", "iniconfig", "shk", "idna", "iniconfig_ret", "ood_packaging", "n_macros", "elapsed_sec")
    oss_agg = _aggregate_suite(oss_rows, oss_keys)
    print("\n--- Suite 1: Real PyPI OSS `pytest` (`iniconfig 2.3.1` + `idna 3.20` + unseen `packaging 26.3`) ---", flush=True)
    for name in arm_names:
        m = oss_agg[name]["mean"]
        print(
            f"  {name:26s}: DEV={m['dev_score']:.3f} (ini={m['iniconfig']:.3f} shk={m['shk']:.3f} "
            f"idna={m['idna']:.3f} ret={m['iniconfig_ret']:.3f}) | OOD_pkg={m['ood_packaging']:.3f} "
            f"| mac={m['n_macros']:.1f} ({m['elapsed_sec']:.1f}s)",
            flush=True,
        )

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        code_rows = list(ex.map(_eval_code_arm_seed, code_jobs))
    code_keys = ("dev_score", "a1", "reg", "shk", "b1", "c1", "a_ret", "ood_delta", "ood_d", "ood_reg", "ood_shk", "n_macros", "elapsed_sec")
    code_agg = _aggregate_suite(code_rows, code_keys)
    print("\n--- Suite 2: Real Multi-File Code Repos (`alpha` + `beta` + `gamma` + unseen `delta_finance`) ---", flush=True)
    for name in arm_names:
        m = code_agg[name]["mean"]
        print(
            f"  {name:26s}: DEV={m['dev_score']:.3f} (a1={m['a1']:.3f} reg={m['reg']:.3f} shk={m['shk']:.3f} "
            f"b1={m['b1']:.3f} c1={m['c1']:.3f} ret={m['a_ret']:.3f}) | OOD_D={m['ood_delta']:.3f} "
            f"| mac={m['n_macros']:.1f} ({m['elapsed_sec']:.1f}s)",
            flush=True,
        )

    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "arms_params": {k: {"summary": arms[k]["summary"], "meta": arms[k]["meta"]} for k in arm_names},
        "real_oss_pytest": oss_agg,
        "real_code_repo": code_agg,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results to {OUTPUT} ({payload['elapsed_sec']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_evolved_params_transfer_benchmark()
