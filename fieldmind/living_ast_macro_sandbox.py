"""Level 1: Autonomous macro-primitive growth and variable-length compositional consolidation.

Upgrades the fixed depth-2 3-head AST tree agent (`living_ast_tree_sandbox.py`) to:
1. Autonomous Macro-Primitive Library Growth (MDL chunking without hardcoded macros):
   - Starts with ONLY the 5 base atomic AST expression micro-primitives (`AST_ATOM_NAMES`).
   - Whenever a multi-step atomic composition (`len >= 2`) clears a traceback repeatedly
     (`>= 2` times), the agent autonomously mints a new macro token (`M5, M6, M7, M8, ...`)
     in its open-capacity vocabulary (`max_vocab = 12`) and composes higher-order macros on
     top of earlier macros (depth-2 -> depth-3 -> depth-4).
2. Unbounded-Depth Variable-Length Program Consolidation:
   - Replaces fixed 3-head `(p_file, p_op1, p_op2)` consolidation with a recurrent living stack
     using Holographic Step-Binding (`bind_step(ctx, tok)`) + simultaneous `(p_tok, p_halt)`
     readout + sensory basin-settling before plasticity inside
     `LivingField(size=288, adaptive_tag + hill_release)` + Error-Orthogonal Bridges +
     Prefrontal STDP `w_pre`.
3. 3rd Unseen Real Multi-File Repository (`gamma_analytics`):
   - `scorer.py`: silent depth-3 bug (`-(vals[1] - boost) -> sum(vals) + boost`), ALL depth-1
     and depth-2 atomic sequences fail.
   - `risk_model.py`: silent depth-4 bug (`-(vals[1] - bonus - penalty) -> sum(vals) + bonus + penalty`),
     ALL depth-1, depth-2, and depth-3 atomic sequences fail.
   - `pipeline.py`: visible 2-step bug (`ZeroDivisionError -> (1,) -> AssertionError -> (3,)`).
   - Verifies sequential zero-forgetting across all 3 repos (`A -> B -> C -> A_ret, B_ret`).

CRITICAL: CPython subprocesses MUST pass `-B` (`[sys.executable, "-B", "-S", ...]`) so
same-second, same-byte-length edits (`-` -> `+`) never execute stale `__pycache__/*.pyc`.

Strictly ZERO `spec["fixed"]`, ZERO `PROBE_BITS`, ZERO hardcoded macros, ZERO LLM, ZERO prompts,
ZERO external scalar reward, ZERO Q-table/RL, ZERO backprop, ZERO replay buffers, ZERO hard-coded
DAG inside the agent, ZERO PyTorch autograd, ZERO regex/keywords inside the agent, and ZERO leaked
temporary directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_ast_macro_sandbox
"""

from __future__ import annotations

import difflib
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_ast_tree_sandbox import (
    AST_ATOM_NAMES,
    REPO_SPECS as BASE_REPO_SPECS,
    decode_centered,
    encode_centered,
    quadratic_recency_sensor,
    synthesize_ast_program,
)
from fieldmind.living_attractor import LivingField, LivingState
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_real_fs_sandbox import (
    EVAL_INCIDENTS,
    TOOL_MAPS as BASE_TOOL_MAPS,
    TRUE_PRECONDS,
    raw_text_sensor,
)

OUTPUT = Path(__file__).with_name("living_ast_macro_sandbox_results.json")

TOOL_MAPS: Dict[str, Tuple[int, int, int, int]] = {**BASE_TOOL_MAPS, "C": (2, 0, 3, 1)}

# ZERO `"fixed"` strings anywhere in REPO_SPECS!
REPO_SPECS: Dict[str, Dict[str, object]] = {
    **BASE_REPO_SPECS,
    "C": {
        "pkg": "gamma_analytics",
        "banner": "REPO=gamma_analytics MACRO_AST_SUITE_V7",
        "noise_tags": ("spark_worker", "parquet_io", "arrow_batch", "cache_warm", "metric_emit"),
        "files": ("schema_v2.py", "pipeline.py", "scorer.py", "risk_model.py"),
        "buggy": (
            "METRIC_VER = UNDEF_METRIC_VER\nENGINE = 'ARROW'\n",
            "def compute_rate(total, scale):\n    divisor = 0\n    return total - (total * scale) // divisor\n",
            "def net_score(vals, boost):\n    return -(vals[1] - boost)\n",
            "def risk_score(vals, bonus, penalty):\n    return -(vals[1] - bonus - penalty)\n",
        ),
        "clean_programs": ((0,), (1, 3), (2, 3, 4), (2, 3, 3, 4)),
        "runner": """import random, sys, traceback
sys.path.insert(0, '.')
print('REPO=gamma_analytics MACRO_AST_SUITE_V7')
def t0(): import gamma_analytics.schema_v2 as s; assert isinstance(s.METRIC_VER, int) and s.METRIC_VER > 0
def t1(): import gamma_analytics.pipeline as p; got = p.compute_rate(1000, 10); assert got == 1100, f'pipe expected 1100 got {got}'
def t2(): import gamma_analytics.scorer as c; got = c.net_score([2.0, 4.0], 10.0); assert abs(got - 16.0) < 1e-6, f'score expected 16.0 got {got}'
def t3(): import gamma_analytics.risk_model as r; val = r.risk_score([2, 4], 10, 3); assert val == 19, f'risk_delta_mismatch got {val}'
tests = [('test_metric_schema', t0), ('test_rate_pipeline', t1), ('test_net_scorer', t2), ('test_risk_model', t3)]
random.shuffle(tests); blocks = []
for name, fn in tests:
    try: fn()
    except Exception: blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())
if blocks: sys.stderr.write('\\n\\n'.join(blocks) + '\\n'); sys.exit(1)
sys.exit(0)
""",
    },
}

ARMS: Tuple[Tuple[str, bool, bool, bool, bool, bool, bool], ...] = (
    # (name, allow_macro_growth, use_recency_hab, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_macro_full", True, True, True, True, True, True),
    ("no_macro_growth", False, True, True, True, True, True),
    ("raw_bag_no_hab", True, False, True, True, True, True),
    ("flat_no_pfc", True, True, False, True, True, True),
    ("hebbian_no_tag", True, True, True, False, False, True),
)


class RealASTMacroSandbox:
    """Template-free 3-repo Python AST macro-synthesis sandbox with CPython `-B -S` verification."""

    total_subprocesses: int = 0

    def __init__(
        self,
        repo: str,
        init_faults: NDArray[np.float64],
        rng: np.random.Generator,
        *,
        cascade: bool = False,
    ) -> None:
        if repo not in REPO_SPECS:
            raise ValueError(f"Unknown repo {repo!r}")
        faults_arr = np.asarray(init_faults, dtype=np.float64)
        if faults_arr.shape != (4,):
            raise ValueError(f"init_faults must have shape (4,), got {faults_arr.shape}")
        self.repo = repo
        self.spec = REPO_SPECS[repo]
        self.file_map = TOOL_MAPS[repo]
        self.rng = rng
        self.cascade = bool(cascade)
        self.subprocess_count = 0
        self._last_backup: Optional[Tuple[Path, str]] = None

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_macro_{repo}_")
        self.root = Path(self._tmp.name)
        self.pkg_dir = self.root / str(self.spec["pkg"])
        self.pkg_dir.mkdir()
        (self.pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (self.root / "tests").mkdir()
        runner_src = (
            "import os, random\n"
            "random.seed(int(os.environ.get('FM_SHUFFLE_SEED', '0')))\n"
            + str(self.spec["runner"])
        )
        (self.root / "tests" / "run_suite.py").write_text(runner_src, encoding="utf-8")

        files = self.spec["files"]
        buggy = self.spec["buggy"]
        clean_programs = self.spec["clean_programs"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple) and isinstance(clean_programs, tuple)

        for idx, fname in enumerate(files):
            if cascade and repo == "A" and idx == 2 and faults_arr[1] > 0.5 and faults_arr[2] < 0.5:
                src = str(self.spec["cascade_ledger_buggy"])
            elif faults_arr[idx] > 0.5:
                src = buggy[idx]
            else:
                src, ok = synthesize_ast_program(buggy[idx], clean_programs[idx])
                assert ok, f"Failed to synthesize clean module {repo}/{fname}"
            (self.pkg_dir / fname).write_text(src, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealASTMacroSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _module_contract_ok(self, mod_idx: int) -> bool:
        """Pure runtime Python contract verification on disk (zero fixed-template string match)."""
        files = self.spec["files"]
        assert isinstance(files, tuple)
        try:
            ns: Dict[str, object] = {}
            if self.repo == "A":
                if mod_idx == 0:
                    exec(compile((self.pkg_dir / files[0]).read_text(encoding="utf-8"), files[0], "exec"), ns)
                    val = ns.get("SCHEMA_REV")
                    return isinstance(val, int) and val > 0
                if mod_idx == 1:
                    exec(compile((self.pkg_dir / files[1]).read_text(encoding="utf-8"), files[1], "exec"), ns)
                    fn = ns["load_billing_config"]
                    return bool(fn()["tax_bps"] > 0)  # type: ignore[operator]
                if mod_idx == 2:
                    ns_c: Dict[str, object] = {}
                    exec(compile((self.pkg_dir / files[1]).read_text(encoding="utf-8"), files[1], "exec"), ns_c)

                    class _Cfg:
                        pass

                    c_obj = _Cfg()
                    c_obj.__dict__.update(ns_c)
                    src = (
                        (self.pkg_dir / files[2])
                        .read_text(encoding="utf-8")
                        .replace("import alpha_billing.config as _cfg", "")
                    )
                    ns["_cfg"] = c_obj
                    exec(compile(src, files[2], "exec"), ns)
                    fn = ns["compute_invoice_total"]
                    return bool(fn(1000, 10) == 1100)  # type: ignore[operator]
                exec(compile((self.pkg_dir / files[3]).read_text(encoding="utf-8"), files[3], "exec"), ns)
                fn = ns["render_invoice"]
                return bool(fn(1000, 100) == 1100)  # type: ignore[operator]
            if self.repo == "B":
                exec(compile((self.pkg_dir / files[mod_idx]).read_text(encoding="utf-8"), files[mod_idx], "exec"), ns)
                if mod_idx == 0:
                    val = ns.get("PROTO_MAGIC")
                    return isinstance(val, int) and val > 0
                if mod_idx == 1:
                    fn = ns["read_telemetry_settings"]
                    return bool(fn()["hz"] > 0.0)  # type: ignore[operator]
                if mod_idx == 2:
                    fn = ns["aggregate_window"]
                    return bool(abs(fn([2.0, 4.0]) - 13.0) < 1e-6)  # type: ignore[operator]
                fn = ns["compute_signal"]
                return bool(abs(fn([2.0, 4.0], 10.0) - 16.0) < 1e-6)  # type: ignore[operator]
            exec(compile((self.pkg_dir / files[mod_idx]).read_text(encoding="utf-8"), files[mod_idx], "exec"), ns)
            if mod_idx == 0:
                val = ns.get("METRIC_VER")
                return isinstance(val, int) and val > 0
            if mod_idx == 1:
                fn = ns["compute_rate"]
                return bool(fn(1000, 10) == 1100)  # type: ignore[operator]
            if mod_idx == 2:
                fn = ns["net_score"]
                return bool(abs(fn([2.0, 4.0], 10.0) - 16.0) < 1e-6)  # type: ignore[operator]
            fn = ns["risk_score"]
            return bool(fn([2, 4], 10, 3) == 19)  # type: ignore[operator]
        except Exception:
            return False

    def run_tests(self) -> Tuple[str, str, int]:
        """Spawn a fresh CPython interpreter with `-B -S` so same-byte-length edits never hit stale .pyc."""
        env = os.environ.copy()
        env["FM_SHUFFLE_SEED"] = str(int(self.rng.integers(0, 2**31 - 1)))
        res = subprocess.run(
            [sys.executable, "-B", "-S", "tests/run_suite.py"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.subprocess_count += 1
        RealASTMacroSandbox.total_subprocesses += 1
        noise_tags = self.spec["noise_tags"]
        assert isinstance(noise_tags, tuple)
        tag = str(self.rng.choice(noise_tags))
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 250))
        stdout_txt = f"{res.stdout.strip()} | [INFO] {tag} worker={req} dur={lat}ms"
        return stdout_txt, res.stderr.strip(), int(res.returncode)

    def apply_ast_program(self, file_slot: int, ops: Sequence[int]) -> Tuple[str, str, int]:
        """Synthesize and apply an AST atom sequence to disk.

        Returns `(unified_diff_str, stderr_str, rc)`:
        - `rc=3`: no AST match / empty diff
        - `rc=2`: upstream contract violation (blocked)
        - `rc=0`: valid non-empty unified diff written to disk (revertable via `revert_last_patch`)
        """
        self._last_backup = None
        mod_idx = self.file_map[int(file_slot)]
        files = self.spec["files"]
        assert isinstance(files, tuple)
        fname = files[mod_idx]
        pkg_name = str(self.spec["pkg"])
        fpath = self.pkg_dir / fname
        old_src = fpath.read_text(encoding="utf-8")
        new_src, ok = synthesize_ast_program(old_src, ops)
        if not ok or new_src == old_src:
            atom_desc = "+".join(AST_ATOM_NAMES[int(o)] for o in ops)
            return "", f"NoASTMatch: ({atom_desc}) produced empty diff on {pkg_name}/{fname}", 3
        for req in TRUE_PRECONDS[mod_idx]:
            if not self._module_contract_ok(req):
                return "", f"PatchRejectedError: upstream {pkg_name}/{files[req]} failing", 2
        compile(new_src, str(fpath), "exec")
        diff_txt = "".join(
            difflib.unified_diff(
                old_src.splitlines(keepends=True),
                new_src.splitlines(keepends=True),
                fromfile=f"a/{pkg_name}/{fname}",
                tofile=f"b/{pkg_name}/{fname}",
            )
        )
        self._last_backup = (fpath, old_src)
        fpath.write_text(new_src, encoding="utf-8")
        return diff_txt, "", 0

    def revert_last_patch(self) -> None:
        if self._last_backup is not None:
            fpath, old_src = self._last_backup
            fpath.write_text(old_src, encoding="utf-8")
            self._last_backup = None

    def inject_source_regression(self) -> None:
        """External bad merge: overwrite module 0 `.py` file back to buggy code on disk."""
        files = self.spec["files"]
        buggy = self.spec["buggy"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple)
        (self.pkg_dir / files[0]).write_text(buggy[0], encoding="utf-8")


def _collect_all_fifteen_traceback_pairs() -> Dict[Tuple[str, str], List[str]]:
    """Collect 2 independent trials of all 15 distinct multi-stage tracebacks (Repos A, B, C)."""
    rng_diag = np.random.default_rng(0)
    stage2_info = {
        "A": (2, (1,), "ledger"),
        "B": (2, (2,), "aggregator"),
        "C": (1, (1,), "pipeline"),
    }
    all_15: Dict[Tuple[str, str], List[str]] = {}
    for rp, (mod_idx, stage2_op, key_sub) in stage2_info.items():
        for _trial in (0, 1):
            with RealASTMacroSandbox(rp, np.array([1, 1, 1, 1], dtype=np.float64), rng_diag) as sb:
                _, e1, _ = sb.run_tests()
                for b in (x.strip() for x in e1.split("\n\n") if x.strip()):
                    all_15.setdefault((rp, b.splitlines()[0]), []).append(b)
                files = sb.spec["files"]
                assert isinstance(files, tuple)
                fname = files[mod_idx]
                s2, ok = synthesize_ast_program((sb.pkg_dir / fname).read_text(encoding="utf-8"), stage2_op)
                assert ok
                (sb.pkg_dir / fname).write_text(s2, encoding="utf-8")
                _, e2, _ = sb.run_tests()
                for b in (x.strip() for x in e2.split("\n\n") if x.strip()):
                    hdr = b.splitlines()[0]
                    if key_sub in hdr:
                        all_15.setdefault((rp, "stage2_" + hdr), []).append(b)
    return all_15


def measure_fifteen_traceback_separation(dim: int = 48) -> Dict[str, object]:
    """Compare `quadratic_recency_sensor` vs naive `raw_text_sensor` across all 15 tracebacks."""
    all_15 = _collect_all_fifteen_traceback_pairs()
    keys = sorted(all_15.keys())

    def _cos(u: NDArray[np.float64], v: NDArray[np.float64]) -> float:
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

    def _stats(enc_fn) -> Dict[str, float]:
        vecs = {k: [enc_fn(b, dim) for b in all_15[k]] for k in keys}
        same_min = min(_cos(vecs[k][0], vecs[k][1]) for k in keys)
        diff_max = max(
            _cos(vecs[k1][0], vecs[k2][1])
            for i, k1 in enumerate(keys)
            for j, k2 in enumerate(keys)
            if i < j
        )
        return {
            "same_min": round(float(same_min), 4),
            "diff_max": round(float(diff_max), 4),
            "margin": round(float(same_min - diff_max), 4),
        }

    return {
        "dim": int(dim),
        "n_distinct_tracebacks": len(keys),
        "traceback_keys": [f"{rp}:{hdr}" for rp, hdr in keys],
        "quadratic_recency": _stats(quadratic_recency_sensor),
        "raw_text_sensor": _stats(raw_text_sensor),
    }


def measure_macro_search_speedup() -> Dict[str, object]:
    """Quantify deterministic iterative-deepening search speedup on unseen depth-3 & depth-4 bugs."""
    tasks = (
        (
            "scorer.py",
            "def net_score(vals, boost):\n    return -(vals[1] - boost)\n",
            "import sys\nsys.path.insert(0, '.')\nimport task_mod\n"
            "got = task_mod.net_score([2.0, 4.0], 10.0)\nassert abs(got - 16.0) < 1e-6\nsys.exit(0)\n",
            3,
        ),
        (
            "risk_model.py",
            "def risk_score(vals, bonus, penalty):\n    return -(vals[1] - bonus - penalty)\n",
            "import sys\nsys.path.insert(0, '.')\nimport task_mod\n"
            "assert task_mod.risk_score([2, 4], 10, 3) == 19\nsys.exit(0)\n",
            4,
        ),
    )
    macro_vocab: Tuple[Tuple[int, ...], ...] = (
        (0,),
        (1,),
        (2,),
        (3,),
        (4,),
        (3, 4),
        (2, 3),
    )
    macro_cands: List[Tuple[int, ...]] = [(t0,) for t0 in range(len(macro_vocab))] + [
        (t0, t1) for t0 in range(len(macro_vocab)) for t1 in range(t0 + 1, len(macro_vocab))
    ]

    def _expand(toks: Sequence[int]) -> Tuple[int, ...]:
        out: List[int] = []
        for tid in toks:
            out.extend(macro_vocab[tid])
        return tuple(out)

    per_task: List[Dict[str, object]] = []
    tot_raw_cand = 0
    tot_raw_eval = 0
    tot_mac_cand = 0
    tot_mac_eval = 0

    with tempfile.TemporaryDirectory(prefix="fieldmind_speedup_") as tmp:
        root = Path(tmp)
        mod_path = root / "task_mod.py"
        chk_path = root / "check_task.py"

        def _try_ops(buggy_src: str, ops: Tuple[int, ...]) -> Tuple[bool, str, int]:
            cand, ok = synthesize_ast_program(buggy_src, ops)
            if not ok or cand == buggy_src:
                return False, cand, 3
            mod_path.write_text(cand, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-B", "-S", "check_task.py"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            return res.returncode == 0, cand, int(res.returncode)

        for name, buggy_src, runner_src, true_depth in tasks:
            chk_path.write_text(runner_src, encoding="utf-8")

            raw_cand = 0
            raw_eval = 0
            raw_sol: List[int] = []
            raw_rc = 1
            for d in range(1, 5):
                for seq in itertools.product(range(len(AST_ATOM_NAMES)), repeat=d):
                    raw_cand += 1
                    passed, _, rc = _try_ops(buggy_src, seq)
                    if rc != 3:
                        raw_eval += 1
                    if passed:
                        raw_sol = list(seq)
                        raw_rc = rc
                        break
                if raw_sol:
                    break

            mac_cand = 0
            mac_eval = 0
            mac_sol_toks: List[int] = []
            mac_sol_ops: List[int] = []
            mac_rc = 1
            mac_diff = ""
            for toks in macro_cands:
                mac_cand += 1
                ops = _expand(toks)
                passed, cand_src, rc = _try_ops(buggy_src, ops)
                if rc != 3:
                    mac_eval += 1
                if passed:
                    mac_sol_toks = list(toks)
                    mac_sol_ops = list(ops)
                    mac_rc = rc
                    mac_diff = "".join(
                        difflib.unified_diff(
                            buggy_src.splitlines(keepends=True),
                            cand_src.splitlines(keepends=True),
                            fromfile=f"a/{name}",
                            tofile=f"b/{name}",
                        )
                    )
                    break

            tot_raw_cand += raw_cand
            tot_raw_eval += raw_eval
            tot_mac_cand += mac_cand
            tot_mac_eval += mac_eval
            per_task.append(
                {
                    "module": name,
                    "true_atomic_depth": true_depth,
                    "raw_candidates_checked": raw_cand,
                    "raw_cpython_evals": raw_eval,
                    "raw_solution_ops": raw_sol,
                    "raw_exit_code": raw_rc,
                    "macro_candidates_checked": mac_cand,
                    "macro_cpython_evals": mac_eval,
                    "macro_solution_tokens": mac_sol_toks,
                    "macro_solution_ops": mac_sol_ops,
                    "macro_exit_code": mac_rc,
                    "candidate_speedup": round(float(raw_cand) / max(mac_cand, 1), 2),
                    "cpython_speedup": round(float(raw_eval) / max(mac_eval, 1), 2),
                    "unified_diff": mac_diff,
                }
            )

    return {
        "macro_vocab": [list(t) for t in macro_vocab],
        "tasks": per_task,
        "total_raw_candidates": tot_raw_cand,
        "total_raw_cpython_evals": tot_raw_eval,
        "total_macro_candidates": tot_mac_cand,
        "total_macro_cpython_evals": tot_mac_eval,
        "combined_candidate_speedup": round(float(tot_raw_cand) / max(tot_mac_cand, 1), 2),
        "combined_cpython_speedup": round(float(tot_raw_eval) / max(tot_mac_eval, 1), 2),
    }


class ASTMacroLivingAgent:
    """Open-vocabulary macro-growing agent with HRR variable-length recurrent LivingField consolidation."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 288,
        d_ext: int = 32,
        d_err: int = 48,
        max_slots: int = 24,
        max_vocab: int = 12,
        allow_macro_growth: bool = True,
        use_recency_hab: bool = True,
        use_prefrontal: bool = True,
        use_err_orth: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_ext = d_ext
        self.d_err = d_err
        self.max_slots = max_slots
        self.max_vocab = max_vocab
        self.allow_macro_growth = allow_macro_growth
        self.use_recency_hab = use_recency_hab
        self.use_prefrontal = use_prefrontal
        self.use_err_orth = use_err_orth
        self.use_adaptive = use_adaptive
        self.hill_release = hill_release
        self.rng = np.random.default_rng(seed + 77)

        # Open-capacity macro vocabulary: initialized with ONLY the 5 base AST atoms.
        self.vocab: List[Tuple[int, ...]] = [(i,) for i in range(len(AST_ATOM_NAMES))]
        self.seq_success_counts: Dict[Tuple[int, ...], int] = {}
        self.macro_birth_log: List[Dict[str, object]] = []

        if hill_release:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
        else:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=0.0)

        self.field, self.state = LivingField.random(
            seed,
            size=cortex_dim,
            mode="adaptive_tag",
            params=params,
        )
        self.bp = BridgeParams(
            eta_sens=3.6,
            eta_gen=4.2,
            c_floor_sens=0.80,
            c_floor_gen=0.60,
            gamma_c=0.90,
        )

        rng_b = np.random.default_rng(seed + 13)
        self.b_ext = rng_b.normal(0.0, 1.0 / np.sqrt(float(d_ext)), size=(cortex_dim, d_ext))
        self.b_ctx = rng_b.normal(0.0, 1.0 / np.sqrt(float(d_err)), size=(cortex_dim, d_err))
        self.b_file = rng_b.normal(0.0, 1.0 / 2.0, size=(cortex_dim, 4))
        self.b_tok = rng_b.normal(0.0, 1.0 / np.sqrt(float(max_vocab)), size=(cortex_dim, max_vocab))
        self.b_halt = rng_b.normal(0.0, 1.0 / np.sqrt(2.0), size=(cortex_dim, 2))
        self.perm = rng_b.permutation(d_err)
        self.e_tok_phase = rng_b.choice([-1.0, 1.0], size=(d_err, max_vocab))

        self.p_ext = PlasticBridgeState.zeros(d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_ctx = PlasticBridgeState.zeros(d_err, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_file = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_tok = PlasticBridgeState.zeros(max_vocab, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_halt = PlasticBridgeState.zeros(2, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.s_thal = np.zeros(d_ext, dtype=np.float64)

        self.n_slots = 0
        self.protos = np.zeros((max_slots, d_err), dtype=np.float64)
        self.slot_hits = np.zeros(max_slots, dtype=np.float64)

        self.w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
        self.goal_fatigue = np.zeros(max_slots, dtype=np.float64)
        self.prog_fatigue: Dict[Tuple[int, int, Tuple[int, ...]], float] = {}
        self.blocked_trace = np.zeros(max_slots, dtype=np.float64)
        self.cleared_trace = np.zeros(max_slots, dtype=np.float64)

    @property
    def n_vocab(self) -> int:
        return len(self.vocab)

    def expand_tokens(self, tok_seq: Sequence[int]) -> Tuple[int, ...]:
        out: List[int] = []
        for tid in tok_seq:
            out.extend(self.vocab[int(tid)])
        return tuple(out)

    def bind_step(self, ctx_vec: NDArray[np.float64], tok: int) -> NDArray[np.float64]:
        """Holographic role-filler step binding keeping repeated tokens orthogonal."""
        nxt = ctx_vec[self.perm] * self.e_tok_phase[:, int(tok)]
        nxt -= nxt.mean()
        return (nxt / max(float(np.linalg.norm(nxt)), 1e-12)) * np.sqrt(float(self.d_err))

    def _encode(self, text: str, dim: int) -> NDArray[np.float64]:
        if self.use_recency_hab:
            return quadratic_recency_sensor(text, dim)
        return raw_text_sensor(text, dim)

    def reset_wm(self) -> None:
        self.goal_fatigue[:] = 0.0
        self.prog_fatigue.clear()
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def perceive_tracebacks(self, stderr_txt: str, *, learn: bool) -> NDArray[np.float64]:
        active = np.zeros(self.max_slots, dtype=np.float64)
        for blk in (b.strip() for b in stderr_txt.split("\n\n") if b.strip()):
            v = self._encode(blk, self.d_err)
            v_nrm = float(np.linalg.norm(v))
            if v_nrm < 1e-12:
                continue
            best_k = -1
            best_cos = -2.0
            if self.n_slots > 0:
                p_act = self.protos[: self.n_slots]
                cos_all = (p_act @ v) / ((np.linalg.norm(p_act, axis=1) + 1e-12) * v_nrm)
                best_k = int(np.argmax(cos_all))
                best_cos = float(cos_all[best_k])
            if best_k >= 0 and best_cos >= 0.85:
                k = best_k
                if learn:
                    self.slot_hits[k] += 1.0
                    alpha = 0.20 / (1.0 + 0.4 * self.slot_hits[k])
                    self.protos[k] = (1.0 - alpha) * self.protos[k] + alpha * v
                    self.protos[k] -= self.protos[k].mean()
                    pn = float(np.linalg.norm(self.protos[k]))
                    if pn > 1e-12:
                        self.protos[k] = (self.protos[k] / pn) * np.sqrt(float(self.d_err))
            else:
                if learn and self.n_slots < self.max_slots:
                    k = self.n_slots
                    self.protos[k] = v.copy()
                    self.slot_hits[k] = 1.0
                    self.n_slots += 1
                elif best_k >= 0:
                    k = best_k
                else:
                    continue
            active[k] = 1.0
        return active

    def step_cortex(
        self,
        *,
        ext: Optional[NDArray[np.float64]] = None,
        ctx: Optional[NDArray[np.float64]] = None,
        mf: Optional[NDArray[np.float64]] = None,
        mt: Optional[NDArray[np.float64]] = None,
        mh: Optional[NDArray[np.float64]] = None,
        dt: float = 0.1,
        learn: bool = True,
        a_ext: float = 1.6,
        a_ctx: float = 1.8,
        a_mot: float = 0.8,
        b_nov: float = 3.8,
    ) -> LivingState:
        pe, pc = self.p_ext.effective(), self.p_ctx.effective()
        pmf, pmt, pmh = self.p_file.effective(), self.p_tok.effective(), self.p_halt.effective()
        xp = self.state.x.copy()
        n_f = float(self.n)
        h_pc = np.zeros(self.n, dtype=np.float64)
        r2s = 0.0
        am = 0
        ext_in: Optional[NDArray[np.float64]] = None

        if ext is not None:
            self.s_thal += (dt / 0.4) * (ext - self.s_thal)
            ext_in = self.s_thal
            ee = ext_in - (pe @ xp) / n_f
            r2s += float(np.mean(ee ** 2))
            am += 1
            h_pc += a_ext * ((pe.T @ ee) / float(self.d_ext))
        else:
            self.s_thal += (dt / 0.4) * (0.0 - self.s_thal)

        if ctx is not None:
            ec = ctx - (pc @ xp) / n_f
            r2s += float(np.mean(ec ** 2))
            am += 1
            h_pc += a_ctx * ((pc.T @ ec) / float(self.d_err))

        if mf is not None:
            emf = mf - (pmf @ xp) / n_f
            r2s += float(np.mean(emf ** 2))
            am += 1
            h_pc += a_mot * ((pmf.T @ emf) / 4.0)

        if mt is not None:
            emt = mt - (pmt @ xp) / n_f
            r2s += float(np.mean(emt ** 2))
            am += 1
            h_pc += a_mot * ((pmt.T @ emt) / float(self.max_vocab))

        if mh is not None:
            emh = mh - (pmh @ xp) / n_f
            r2s += float(np.mean(emh ** 2))
            am += 1
            h_pc += a_mot * ((pmh.T @ emh) / 2.0)

        h = h_pc
        if am > 0 and b_nov > 0.0 and ext_in is not None and ctx is not None:
            r2 = r2s / float(am)
            gate = r2 / (r2 + 0.09)
            ap = np.tanh(2.4 * (self.b_ext @ ext_in))
            mot_t = (
                (0.12 * (self.b_file @ mf) if mf is not None else 0.0)
                + (0.12 * (self.b_tok @ mt) if mt is not None else 0.0)
                + (0.10 * (self.b_halt @ mh) if mh is not None else 0.0)
            )
            ba = np.tanh(2.4 * ((self.b_ctx @ ctx) + mot_t))
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)

        self.state, _, _ = self.field.advance(self.state, dt, dt=dt, drive=np.clip(h, -8.0, 8.0), learn=learn)
        # Local physiological saturation bounds preventing float64 overflow on any random path.
        np.clip(self.state.f, -0.25, 0.25, out=self.state.f)
        np.clip(self.state.s, -0.25, 0.25, out=self.state.s)
        if self.state.c is not None:
            np.clip(self.state.c, -20.0, 20.0, out=self.state.c)
        if self.state.q is not None:
            np.clip(self.state.q, 0.0, 50.0, out=self.state.q)
        if self.state.theta_c is not None:
            np.clip(self.state.theta_c, 0.0, 20.0, out=self.state.theta_c)

        if learn:
            x2 = self.state.x
            pre = (x2 - (self.state.s @ x2)) if self.use_err_orth else x2
            z0 = np.zeros(self.n, dtype=np.float64)
            step_error_orthogonal_bridge(
                self.p_ext,
                pre if ext_in is not None else z0,
                (ext_in - (pe @ x2) / n_f) if ext_in is not None else np.zeros(self.d_ext),
                dt=dt,
                eta=3.6 if ext_in is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_ctx,
                pre if ctx is not None else z0,
                (ctx - (pc @ x2) / n_f) if ctx is not None else np.zeros(self.d_err),
                dt=dt,
                eta=3.6 if ctx is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_file,
                pre if mf is not None else z0,
                (mf - (pmf @ x2) / n_f) if mf is not None else np.zeros(4),
                dt=dt,
                eta=4.2 if mf is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_tok,
                pre if mt is not None else z0,
                (mt - (pmt @ x2) / n_f) if mt is not None else np.zeros(self.max_vocab),
                dt=dt,
                eta=4.2 if mt is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_halt,
                pre if mh is not None else z0,
                (mh - (pmh @ x2) / n_f) if mh is not None else np.zeros(2),
                dt=dt,
                eta=4.2 if mh is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            for br in (self.p_ext, self.p_ctx, self.p_file, self.p_tok, self.p_halt):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

        return self.state

    def select_subgoal(self, active: NDArray[np.float64], *, learn: bool) -> int:
        idxs = np.flatnonzero(active > 0.5)
        if len(idxs) == 0:
            return 0
        if len(idxs) == 1:
            return int(idxs[0])
        drive = active.copy() - 1.4 * self.goal_fatigue
        if self.use_prefrontal:
            drive = drive + 1.8 * (self.w_pre.T @ active) - 3.5 * (self.w_pre @ active)
        scores = np.full(self.max_slots, -1e9, dtype=np.float64)
        scores[idxs] = drive[idxs]
        if not learn:
            return int(np.argmax(scores + self.rng.normal(0.0, 1e-4, size=self.max_slots)))
        lg = (scores - scores.max()) / 0.20
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        return int(self.rng.choice(self.max_slots, p=pr))

    def infer_system1_rollout(
        self,
        stdout_txt: str,
        goal_s: int,
        *,
        max_len: int = 5,
    ) -> Tuple[Tuple[int, Tuple[int, ...]], float, NDArray[np.float64], NDArray[np.float64]]:
        ext = self._encode(stdout_txt, self.d_ext)
        ctx = self.protos[int(goal_s)].copy()
        emitted: List[int] = []
        f_id = 0
        fs0 = np.zeros(4, dtype=np.float64)
        ts0 = np.zeros(self.n_vocab, dtype=np.float64)
        u0 = 2.0
        for si in range(max_len):
            for _ in range(28):
                self.step_cortex(ext=ext, ctx=ctx, learn=False, a_ext=2.2, a_ctx=2.4, b_nov=1.4)
            fs = decode_centered(self._pred(self.p_file, self.state.x))
            ts = decode_centered(self._pred(self.p_tok, self.state.x))[: self.n_vocab]
            hs = decode_centered(self._pred(self.p_halt, self.state.x))
            u = min(
                float(np.sqrt(np.mean((ctx - self._pred(self.p_ctx, self.state.x)) ** 2)))
                + 0.5 * float(np.sqrt(np.mean((self.s_thal - self._pred(self.p_ext, self.state.x)) ** 2))),
                2.0,
            )
            if si == 0:
                fs0, ts0, f_id, u0 = fs, ts, int(np.argmax(fs)), u
            tok = int(np.argmax(ts))
            emitted.append(tok)
            if int(np.argmax(hs)) == 1 or u > 0.85:
                break
            ctx = self.bind_step(ctx, tok)
        return (f_id, tuple(emitted)), u0, fs0, ts0

    def active_candidates(self) -> List[Tuple[int, Tuple[int, ...]]]:
        nv = self.n_vocab
        d1 = [(f, (t0,)) for f in range(4) for t0 in range(nv)]
        d2 = [(f, (t0, t1)) for f in range(4) for t0 in range(nv) for t1 in range(t0 + 1, nv)]
        return d1 + d2

    def pick_program_system2(
        self,
        s1_prog: Tuple[int, Tuple[int, ...]],
        unc: float,
        fs0: NDArray[np.float64],
        ts0: NDArray[np.float64],
        goal_s: int,
        *,
        learn: bool,
    ) -> Tuple[int, Tuple[int, ...]]:
        s1_key = (goal_s, s1_prog[0], s1_prog[1])
        if ((not learn) or unc < 0.85) and self.prog_fatigue.get(s1_key, 0.0) < 0.5:
            self.prog_fatigue[s1_key] = self.prog_fatigue.get(s1_key, 0.0) + 1.0
            return s1_prog

        cands = self.active_candidates()
        n_d1 = 4 * self.n_vocab
        sc = np.empty(len(cands), dtype=np.float64)
        has_untried_d1 = False
        for i, (f_id, toks) in enumerate(cands):
            fat = self.prog_fatigue.get((goal_s, f_id, toks), 0.0)
            if i < n_d1 and fat < 0.5:
                has_untried_d1 = True
            base = fs0[f_id] + sum(ts0[t] for t in toks) / float(len(toks))
            if len(toks) == 1 and toks[0] >= 5:
                base -= 0.15
            sc[i] = base - (3.0 * fat if learn else 1.5 * fat)
        if learn and unc > 0.45 and has_untried_d1:
            sc[n_d1:] -= 6.0
        if not learn:
            chosen = cands[int(np.argmax(sc + self.rng.normal(0.0, 1e-4, size=len(cands))))]
        else:
            temp = 0.12 + 0.35 * unc
            lg = (sc - sc.max()) / max(temp, 0.04)
            pr = np.exp(np.clip(lg, -30.0, 0.0))
            pr /= pr.sum()
            chosen = cands[int(self.rng.choice(len(cands), p=pr))]
        ckey = (goal_s, chosen[0], chosen[1])
        self.prog_fatigue[ckey] = self.prog_fatigue.get(ckey, 0.0) + 1.0
        return chosen

    def consolidate_variable_length(
        self,
        ext_vec: NDArray[np.float64],
        eff_vec: NDArray[np.float64],
        f_id: int,
        toks: Sequence[int],
    ) -> None:
        """Consolidate arbitrary-length token sequence into LivingField via basin-settling + HRR binding."""
        ctx = eff_vec.copy()
        n_tok = len(toks)
        for si, tok in enumerate(toks):
            mf = encode_centered(f_id, 4) if si == 0 else None
            mt = encode_centered(int(tok), self.max_vocab)
            mh = encode_centered(1 if si == n_tok - 1 else 0, 2)
            # Sensory basin-settling BEFORE opening plasticity prevents cross-step write smear.
            for _ in range(10):
                self.step_cortex(ext=ext_vec, ctx=ctx, mf=mf, mt=mt, mh=mh, learn=False)
            for _ in range(16):
                ext_t = ext_vec + self.rng.normal(0.0, 0.14, size=self.d_ext)
                self.step_cortex(ext=ext_t, ctx=ctx, mf=mf, mt=mt, mh=mh, learn=True)
            for _ in range(6):
                self.step_cortex(learn=True)
            if si < n_tok - 1:
                ctx = self.bind_step(ctx, int(tok))

    def rollout_from_vectors(
        self,
        ext_vec: NDArray[np.float64],
        eff_vec: NDArray[np.float64],
        *,
        max_len: int = 6,
    ) -> Tuple[int, Tuple[int, ...]]:
        """Deterministic 1-shot autoregressive variable-length readout directly from LivingField."""
        ctx = eff_vec.copy()
        emitted: List[int] = []
        f_id = 0
        for si in range(max_len):
            for _ in range(28):
                self.step_cortex(ext=ext_vec, ctx=ctx, learn=False, a_ext=2.2, a_ctx=2.4, b_nov=1.4)
            if si == 0:
                f_id = int(np.argmax(decode_centered(self._pred(self.p_file, self.state.x))))
            tok = int(np.argmax(decode_centered(self._pred(self.p_tok, self.state.x))))
            halt = int(np.argmax(decode_centered(self._pred(self.p_halt, self.state.x))))
            emitted.append(tok)
            if halt == 1:
                break
            ctx = self.bind_step(ctx, tok)
        return f_id, tuple(emitted)

    def observe(
        self,
        prev_stdout: str,
        goal_s: int,
        prog: Tuple[int, Tuple[int, ...]],
        active_before: NDArray[np.float64],
        active_after: NDArray[np.float64],
        patch_rc: int,
        *,
        learn: bool,
    ) -> Optional[int]:
        """Strictly sandbox-blind local learning + autonomous MDL macro-primitive minting."""
        f_id, toks = prog
        cleared_idxs = (
            np.flatnonzero((active_before > 0.5) & (active_after < 0.5))
            if patch_rc == 0
            else np.array([], dtype=int)
        )
        cleared_s = int(cleared_idxs[0]) if len(cleared_idxs) > 0 else None
        if cleared_s is not None:
            if learn and self.use_prefrontal and self.blocked_trace[cleared_s] > 0.1:
                delta = 0.55 * self.blocked_trace[cleared_s] * self.cleared_trace
                delta[cleared_s] = 0.0
                self.w_pre[cleared_s] = np.clip(self.w_pre[cleared_s] + delta, 0.0, 1.0)
            self.goal_fatigue[cleared_s] = 0.0
            self.prog_fatigue = {k: (v * 0.25) for k, v in self.prog_fatigue.items() if k[0] != cleared_s}
            self.goal_fatigue *= 0.45
            self.cleared_trace *= 0.65
            self.cleared_trace[cleared_s] = 1.0
            self.blocked_trace[cleared_s] = 0.0
            if learn:
                ext_base = self._encode(prev_stdout, self.d_ext)
                self.consolidate_variable_length(ext_base, self.protos[cleared_s].copy(), f_id, toks)
                atomic_seq = self.expand_tokens(toks)
                if len(atomic_seq) >= 2:
                    self.seq_success_counts[atomic_seq] = self.seq_success_counts.get(atomic_seq, 0) + 1
                    if (
                        self.allow_macro_growth
                        and len(self.vocab) < self.max_vocab
                        and atomic_seq not in self.vocab
                        and self.seq_success_counts[atomic_seq] >= 2
                    ):
                        new_tid = len(self.vocab)
                        self.vocab.append(atomic_seq)
                        self.macro_birth_log.append(
                            {
                                "token_id": new_tid,
                                "composed_from_tokens": list(toks),
                                "atomic_ops": list(atomic_seq),
                                "atomic_atom_names": [AST_ATOM_NAMES[i] for i in atomic_seq],
                                "atomic_depth": len(atomic_seq),
                            }
                        )
        else:
            key = (goal_s, f_id, toks)
            if patch_rc == 2:
                self.goal_fatigue[goal_s] += 1.0
                self.blocked_trace[goal_s] = min(self.blocked_trace[goal_s] + 1.0, 1.0)
                self.prog_fatigue[key] = self.prog_fatigue.get(key, 0.0) + 0.5
            elif patch_rc == 3:
                self.prog_fatigue[key] = self.prog_fatigue.get(key, 0.0) + 3.0
            else:
                self.prog_fatigue[key] = self.prog_fatigue.get(key, 0.0) + 3.0
                self.goal_fatigue[goal_s] += 0.20
        return cleared_s


def verify_uncompressed_variable_length_consolidation(seed: int = 0) -> Dict[str, object]:
    """Verify exact 1-shot rollout on RAW uncompressed lengths 1, 2, 3, 4 across 3 sequential repos."""
    agent = ASTMacroLivingAgent(seed=seed, cortex_dim=288, allow_macro_growth=False)
    rng = np.random.default_rng(seed)

    def _rand_unit(dim: int) -> NDArray[np.float64]:
        v = rng.normal(0.0, 1.0, dim)
        v -= v.mean()
        return (v / float(np.linalg.norm(v))) * np.sqrt(float(dim))

    repo_exts = [_rand_unit(agent.d_ext) for _ in range(3)]
    items: List[Tuple[int, NDArray[np.float64], int, Tuple[int, ...]]] = [
        (0, _rand_unit(agent.d_err), 0, (0,)),
        (0, _rand_unit(agent.d_err), 1, (0,)),
        (0, _rand_unit(agent.d_err), 2, (1,)),
        (0, _rand_unit(agent.d_err), 2, (3,)),
        (0, _rand_unit(agent.d_err), 3, (3, 4)),
        (1, _rand_unit(agent.d_err), 0, (0,)),
        (1, _rand_unit(agent.d_err), 1, (0,)),
        (1, _rand_unit(agent.d_err), 2, (2,)),
        (1, _rand_unit(agent.d_err), 2, (3,)),
        (1, _rand_unit(agent.d_err), 3, (2, 3)),
        (2, _rand_unit(agent.d_err), 0, (0,)),
        (2, _rand_unit(agent.d_err), 1, (1,)),
        (2, _rand_unit(agent.d_err), 1, (3,)),
        (2, _rand_unit(agent.d_err), 2, (2, 3, 4)),
        (2, _rand_unit(agent.d_err), 3, (2, 3, 3, 4)),
    ]

    for r_idx in (0, 1, 2):
        r_items = [it for it in items if it[0] == r_idx]
        for _ in range(4):
            for r, eff, f_id, toks in r_items:
                agent.consolidate_variable_length(repo_exts[r], eff, f_id, toks)

    exact_count = 0
    records: List[Dict[str, object]] = []
    for idx, (r, eff, f_id, toks) in enumerate(items):
        pf, pt = agent.rollout_from_vectors(repo_exts[r], eff, max_len=6)
        ok = pf == f_id and pt == toks
        exact_count += int(ok)
        records.append(
            {
                "item": idx,
                "repo_idx": r,
                "length": len(toks),
                "true_file": f_id,
                "true_tokens": list(toks),
                "pred_file": pf,
                "pred_tokens": list(pt),
                "exact": ok,
            }
        )

    return {
        "seed": seed,
        "cortex_dim": agent.n,
        "exact_count": exact_count,
        "total_count": len(items),
        "exact_rate": round(float(exact_count) / float(len(items)), 4),
        "max_length_verified": max(len(t) for _, _, _, t in items),
        "records": records,
    }


def run_macro_incident(
    agent: Optional[ASTMacroLivingAgent],
    repo: str,
    init_faults: NDArray[np.float64],
    rng_w: np.random.Generator,
    *,
    max_steps: int = 36,
    learn: bool = True,
    inject_reg: bool = False,
    cascade: bool = False,
    record_trace: bool = False,
) -> Tuple[float, int, int, float, List[Dict]]:
    """Run one macro-growing AST synthesis incident with guaranteed temp cleanup."""
    with RealASTMacroSandbox(repo, init_faults, rng_w, cascade=cascade) as sb:
        if agent is not None:
            agent.reset_wm()
        out_txt, err_txt, rc = sb.run_tests()
        two_step_idx = 1 if repo == "C" else 2
        opt_steps = (
            int(np.sum(init_faults))
            + int(init_faults[two_step_idx] > 0.5)
            + (1 if cascade and init_faults[1] > 0.5 and init_faults[2] < 0.5 else 0)
            + (1 if inject_reg else 0)
        )
        reg_done = False
        wasted = 0
        steps = 0
        trace: List[Dict] = []
        files = sb.spec["files"]
        pkg_name = str(sb.spec["pkg"])
        assert isinstance(files, tuple)

        for step_idx in range(max_steps):
            if rc == 0:
                break
            injected_event: Optional[str] = None
            blk_cnt = len([b for b in err_txt.split("\n\n") if b.strip()])
            if inject_reg and (not reg_done) and blk_cnt == 2 and sb._module_contract_ok(0):
                sb.inject_source_regression()
                out_txt, err_txt, rc = sb.run_tests()
                reg_done = True
                injected_event = f"REVERTED_{pkg_name}/{files[0]}"

            tb_before = err_txt
            if agent is None:
                goal_s = -1
                f_id = int(rng_w.integers(0, 4))
                o1 = int(rng_w.integers(0, 5))
                o2 = int(rng_w.integers(0, 6))
                toks: Tuple[int, ...] = (o1,) if o2 == 5 else (o1, o2)
                ops = toks
                prog = (f_id, toks)
                diff_txt, patch_err, prc = sb.apply_ast_program(f_id, ops)
                if prc == 0:
                    prev_cnt = len([b for b in err_txt.split("\n\n") if b.strip()])
                    next_out, next_err, next_rc = sb.run_tests()
                    cleared = len([b for b in next_err.split("\n\n") if b.strip()]) < prev_cnt
                    cleared_s: Optional[int] = 0 if cleared else None
                    if cleared:
                        out_txt, err_txt, rc = next_out, next_err, next_rc
                    else:
                        sb.revert_last_patch()
                else:
                    next_err = err_txt
                    cleared_s = None
                    cleared = False
                slots_before: List[int] = []
                slots_after: List[int] = []
            else:
                active_before = agent.perceive_tracebacks(err_txt, learn=learn)
                goal_s = agent.select_subgoal(active_before, learn=learn)
                s1_prog, unc, fs0, ts0 = agent.infer_system1_rollout(out_txt, goal_s)
                max_probes = (
                    4 * agent.n_vocab + 4 * agent.n_vocab * (agent.n_vocab - 1) // 2
                    if learn
                    else 1
                )
                prc = 3
                prog = s1_prog
                ops = agent.expand_tokens(prog[1])
                diff_txt = ""
                patch_err = ""
                for _probe in range(max_probes):
                    prog = agent.pick_program_system2(s1_prog, unc, fs0, ts0, goal_s, learn=learn)
                    ops = agent.expand_tokens(prog[1])
                    diff_txt, patch_err, prc = sb.apply_ast_program(prog[0], ops)
                    if prc != 3:
                        break
                    agent.observe(out_txt, goal_s, prog, active_before, active_before, prc, learn=learn)
                if prc == 0:
                    next_out, next_err, next_rc = sb.run_tests()
                    active_after = agent.perceive_tracebacks(next_err, learn=learn)
                    cleared_s = agent.observe(
                        out_txt, goal_s, prog, active_before, active_after, prc, learn=learn
                    )
                    if cleared_s is not None:
                        out_txt, err_txt, rc = next_out, next_err, next_rc
                    else:
                        sb.revert_last_patch()
                    cleared = cleared_s is not None
                else:
                    active_after = active_before
                    next_err = err_txt
                    cleared_s = agent.observe(
                        out_txt, goal_s, prog, active_before, active_before, prc, learn=learn
                    )
                    cleared = False
                slots_before = [int(i) for i in np.flatnonzero(active_before > 0.5)]
                slots_after = [int(i) for i in np.flatnonzero(active_after > 0.5)]

            steps += 1
            if not cleared:
                wasted += 1

            if record_trace:
                f_id, toks = prog
                entry: Dict[str, object] = {
                    "step": step_idx + 1,
                    "active_slots_before": slots_before,
                    "active_slots_after": slots_after,
                    "subgoal_slot": goal_s,
                    "cleared_slot": cleared_s,
                    "file_slot": f_id,
                    "file_patched": f"{pkg_name}/{files[TOOL_MAPS[repo][f_id]]}",
                    "token_ids": list(toks),
                    "atomic_ops": list(ops),
                    "atomic_atom_names": [AST_ATOM_NAMES[i] for i in ops],
                    "token_length": len(toks),
                    "atomic_depth": len(ops),
                    "patch_exit_code": prc,
                    "test_exit_code": rc,
                    "unified_diff": diff_txt,
                    "patch_stderr": patch_err,
                    "traceback_stderr_before": tb_before,
                    "traceback_stderr_after": next_err,
                }
                if injected_event is not None:
                    entry["event"] = injected_event
                trace.append(entry)

        solved = float(rc == 0)
        eff = float(opt_steps / max(steps, 1)) if solved else 0.0
        return solved, steps, wasted, eff, trace


def run_single_seed(
    *,
    seed: int,
    allow_macro_growth: bool = True,
    use_recency_hab: bool = True,
    use_prefrontal: bool = True,
    use_err_orth: bool = True,
    use_adaptive: bool = True,
    hill_release: bool = True,
    is_random: bool = False,
    collect_traces: bool = False,
) -> Dict:
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else ASTMacroLivingAgent(
            seed=seed,
            allow_macro_growth=allow_macro_growth,
            use_recency_hab=use_recency_hab,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    def train_repo(rp: str, n_ep: int) -> None:
        if agent is None:
            return
        for i in range(n_ep):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_macro_incident(agent, rp, f0, rw, max_steps=36, learn=True)

    def eval_repo(rp: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, ws, effs = [], [], []
        first_trace: List[Dict] = []
        two_step_idx = 1 if rp == "C" else 2
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            bgt = int(f0.sum()) + int(f0[two_step_idx] > 0.5) + 1
            s, _, w, e, tr = run_macro_incident(
                agent,
                rp,
                f0,
                rw,
                max_steps=bgt,
                learn=False,
                record_trace=(record_first and idx == 0),
            )
            sols.append(s)
            ws.append(w)
            effs.append(e)
            if record_first and idx == 0:
                first_trace = tr
        return float(np.mean(sols)), float(np.mean(ws)), float(np.mean(effs)), first_trace

    train_repo("A", 20)
    a1_s, a1_w, a1_e, tr_a1 = eval_repo("A", record_first=collect_traces)
    casc_s, _, casc_w, _, tr_casc = run_macro_incident(
        agent,
        "A",
        np.array([0, 1, 0, 1], dtype=np.float64),
        rw,
        max_steps=5,
        learn=False,
        cascade=True,
        record_trace=collect_traces,
    )
    reg_s, _, reg_w, _, tr_reg = run_macro_incident(
        agent,
        "A",
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=8,
        learn=False,
        inject_reg=True,
        record_trace=collect_traces,
    )

    if agent is not None:
        rf = np.random.default_rng(seed + 999)
        for _ in range(16):
            fake_out = f"FAKE_REPO_{int(rf.integers(10000, 99999))} WORKER_{int(rf.integers(10000, 99999))}"
            fake_err = (
                f"Traceback fake\n"
                f"  File '/tmp/x{int(rf.integers(10000, 99999))}.py'\n"
                f"RuntimeError: burst_{int(rf.integers(10000, 99999))}"
            )
            efk = agent._encode(fake_out, agent.d_ext)
            dfk = agent._encode(fake_err, agent.d_err)
            mfk = encode_centered(int(rf.integers(0, 4)), 4)
            mtk = encode_centered(int(rf.integers(0, 5)), agent.max_vocab)
            mhk = encode_centered(1, 2)
            for _ in range(4):
                agent.step_cortex(ext=efk, ctx=dfk, mf=mfk, mt=mtk, mh=mhk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_repo("A")

    train_repo("B", 18)
    b_s, b_w, b_e, tr_b = eval_repo("B", record_first=collect_traces)

    train_repo("C", 20)
    c_s, c_w, c_e, tr_c = eval_repo("C", record_first=collect_traces)

    ar_s, ar_w, ar_e, tr_ar = eval_repo("A", record_first=collect_traces)
    br_s, br_w, br_e, tr_br = eval_repo("B", record_first=collect_traces)

    n_slots = float(agent.n_slots) if agent is not None else 0.0
    n_macros = float(len(agent.macro_birth_log)) if agent is not None else 0.0
    metrics: Dict = {
        "n_slots": n_slots,
        "n_macros": n_macros,
        "a1_solve": a1_s,
        "a1_wasted": a1_w,
        "a1_eff": a1_e,
        "casc_solve": casc_s,
        "casc_wasted": float(casc_w),
        "reg_solve": reg_s,
        "reg_wasted": float(reg_w),
        "shk_solve": shk_s,
        "b_solve": b_s,
        "b_wasted": b_w,
        "b_eff": b_e,
        "c_solve": c_s,
        "c_wasted": c_w,
        "c_eff": c_e,
        "a_ret_solve": ar_s,
        "a_ret_wasted": ar_w,
        "a_ret_eff": ar_e,
        "b_ret_solve": br_s,
        "b_ret_wasted": br_w,
        "b_ret_eff": br_e,
    }
    if collect_traces and agent is not None:
        k = agent.n_slots
        metrics["n_slots_discovered"] = int(k)
        metrics["slot_hits"] = [int(x) for x in agent.slot_hits[:k]]
        metrics["n_macros_grown"] = len(agent.macro_birth_log)
        metrics["macro_birth_log"] = agent.macro_birth_log
        metrics["w_pre_active_submatrix"] = np.round(agent.w_pre[:k, :k], 3).tolist()
        metrics["traces"] = {
            "repo_a_synthesis": tr_a1,
            "real_cross_file_zerodiv_cascade": tr_casc,
            "live_source_regression": tr_reg,
            "repo_b_synthesis": tr_b,
            "repo_c_depth3_depth4_synthesis": tr_c,
            "repo_a_zero_shot_return": tr_ar,
            "repo_b_zero_shot_return": tr_br,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 6-arm multi-seed benchmark on macro growth & variable-length consolidation."""
    t0 = time.time()
    RealASTMacroSandbox.total_subprocesses = 0

    sep_report = measure_fifteen_traceback_separation(dim=48)
    varlen_report = verify_uncompressed_variable_length_consolidation(seed=0)
    speedup_report = measure_macro_search_speedup()
    print(
        f"QuadraticRecency(D=48) across {sep_report['n_distinct_tracebacks']} tracebacks: "
        f"same_min={sep_report['quadratic_recency']['same_min']:.3f} | "  # type: ignore[index]
        f"diff_max={sep_report['quadratic_recency']['diff_max']:.3f} | "  # type: ignore[index]
        f"margin={sep_report['quadratic_recency']['margin']:.3f}",  # type: ignore[index]
        flush=True,
    )
    print(
        f"Uncompressed variable-length consolidation (L=1..4): "
        f"{varlen_report['exact_count']}/{varlen_report['total_count']} exact",
        flush=True,
    )
    print(
        f"Macro search speedup (unseen depth-3 + depth-4): "
        f"candidates {speedup_report['total_raw_candidates']} -> {speedup_report['total_macro_candidates']} "
        f"({speedup_report['combined_candidate_speedup']}x), "
        f"cpython {speedup_report['total_raw_cpython_evals']} -> {speedup_report['total_macro_cpython_evals']} "
        f"({speedup_report['combined_cpython_speedup']}x)",
        flush=True,
    )

    all_arms = [
        (
            name,
            dict(
                allow_macro_growth=mg,
                use_recency_hab=rh,
                use_prefrontal=pf,
                use_err_orth=eo,
                use_adaptive=ad,
                hill_release=hl,
                is_random=False,
            ),
        )
        for name, mg, rh, pf, eo, ad, hl in ARMS
    ] + [("random_agent", dict(is_random=True))]

    metric_keys = [
        "n_slots",
        "n_macros",
        "a1_solve",
        "a1_wasted",
        "a1_eff",
        "casc_solve",
        "casc_wasted",
        "reg_solve",
        "reg_wasted",
        "shk_solve",
        "b_solve",
        "b_wasted",
        "b_eff",
        "c_solve",
        "c_wasted",
        "c_eff",
        "a_ret_solve",
        "a_ret_wasted",
        "a_ret_eff",
        "b_ret_solve",
        "b_ret_wasted",
        "b_ret_eff",
    ]
    results: Dict[str, Dict] = {}
    seed0_artifacts: Dict = {}

    for arm_name, kwargs in all_arms:
        per_seed: List[Dict] = []
        for s in seeds:
            collect = arm_name == "living_macro_full" and s == seeds[0]
            m = run_single_seed(seed=int(s), collect_traces=collect, **kwargs)
            if collect:
                for key in (
                    "n_slots_discovered",
                    "slot_hits",
                    "n_macros_grown",
                    "macro_birth_log",
                    "w_pre_active_submatrix",
                    "traces",
                ):
                    seed0_artifacts[key] = m.pop(key)
            per_seed.append(m)

        mean_m = {k: float(np.mean([r[k] for r in per_seed])) for k in metric_keys}
        std_m = {k: float(np.std([r[k] for r in per_seed])) for k in metric_keys}
        results[arm_name] = {
            "config": kwargs,
            "mean": mean_m,
            "std": std_m,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:17s}] "
            f"slots={mean_m['n_slots']:4.1f} mac={mean_m['n_macros']:.1f} | "
            f"A1={mean_m['a1_solve']:.3f} casc={mean_m['casc_solve']:.2f} reg={mean_m['reg_solve']:.2f} "
            f"Shk={mean_m['shk_solve']:.3f} | B={mean_m['b_solve']:.3f} | "
            f"C(d3+d4)={mean_m['c_solve']:.3f}(eff={mean_m['c_eff']:.2f}) | "
            f"A_ret={mean_m['a_ret_solve']:.3f} B_ret={mean_m['b_ret_solve']:.3f}",
            flush=True,
        )

    elapsed = time.time() - t0
    payload = {
        "seeds": list(seeds),
        "ast_atom_names": list(AST_ATOM_NAMES),
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "traceback_separation": sep_report,
        "uncompressed_variable_length_consolidation": varlen_report,
        "macro_search_speedup": speedup_report,
        "total_cpython_subprocesses": RealASTMacroSandbox.total_subprocesses,
        "arms": results,
        "seed0_living_macro_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved results to {OUTPUT} ({elapsed:.2f}s, "
        f"total_cpython_subprocesses={RealASTMacroSandbox.total_subprocesses})",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
