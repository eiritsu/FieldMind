"""Level 3b: POET-style open-ended task & self-kernel co-evolution under OS read-only verification.

Upgrades Level 3a (`living_qd_rsi_sandbox.py`) from evolving `self_kernel.py` on a fixed repo suite
to genuine Paired Open-Ended Trailblazer (POET) co-evolution of `(RepoGenome, self_kernel.py)` pairs:
- Programmatic `RepoGenome` generator (`DAG_MODES` from `flat` to `dense`, silent compound AST bug
  depths `1..5` including novel **depth-5** `(2, 3, 3, 3, 4)` requiring recursive 2-token macro
  consolidation, optional live regression, and `0/6/12` noise shock bursts).
- Every generated repo is verified solvable via real CPython `-B -S` subprocess checks (`verify_genome_solvable`)
  with deterministic per-call `FM_SHUFFLE_SEED` test shuffling.
- `POETVerifierGate`: OS-level read-only (`0o444`/`0o555`) SHA-256-verified promotion gate executing
  isolated `python -B` child processes in parallel (`ThreadPoolExecutor(max_workers=4)`).
- POET Goldilocks Minimal Criterion (`passes_minimal_criterion`), novelty-ranked frontier environment
  births, cross-niche elite transfer, inner fine-grained AST mutation + `FunctionDef` subtree crossover
  driven by `QDLivingMetaController` (`LivingField(size=96)`).
- Unseen Held-Out Extreme Benchmark (`EXTREME_OOD_GENOME`: `epsilon_quantum`, `dense` DAG + depth-2/3/4/5
  + live regression + 12 noise bursts) + Historical Archive Retention check across born environments.

Strictly ZERO `if False:` dead branches in `GEN0_KERNEL_SOURCE`, ZERO `spec["fixed"]`,
ZERO `PROBE_BITS`, ZERO hardcoded mutation order, ZERO LLM, ZERO backprop, ZERO PyTorch autograd,
and ZERO leaked temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_poet_sandbox
"""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_ast_tree_sandbox import (
    AST_ATOM_NAMES,
    decode_centered,
    encode_centered,
    synthesize_ast_program,
)
from fieldmind.living_attractor import LivingField
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_qd_rsi_sandbox import (
    CROSSOVER_FN_NAMES,
    FINE_AST_ATOM_NAMES,
    QDLivingMetaController,
    apply_fine_ast_atom,
    apply_fine_ast_sequence,
    canonical_ast_hash,
    crossover_kernel_asts,
)
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    PROJECT_ROOT,
    audit_kernel_ast,
    smoke_test_kernel,
)

OUTPUT = Path(__file__).with_name("living_poet_sandbox_results.json")

DAG_ORDER: Tuple[str, ...] = ("flat", "pair", "diamond", "chain4", "dense")
DAG_MODES: Dict[str, Dict[int, Tuple[int, ...]]] = {
    "flat": {0: (), 1: (), 2: (), 3: ()},
    "pair": {0: (), 1: (0,), 2: (0,), 3: ()},
    "diamond": {0: (), 1: (0,), 2: (0, 1), 3: (1, 2)},
    "chain4": {0: (), 1: (0,), 2: (1,), 3: (2,)},
    "dense": {0: (), 1: (0,), 2: (0, 1), 3: (0, 1, 2)},
}

_MOD_PREFIXES = ("core", "calc", "eval", "pipe")
_NOISE_POOL = (
    "ingest",
    "router",
    "cache",
    "metric",
    "audit",
    "ledger",
    "worker",
    "stream",
    "broker",
    "verify",
)


@dataclass(frozen=True)
class RepoGenome:
    genome_id: str
    pkg_name: str
    dag_mode: str
    bug_depths: Tuple[int, int, int, int]
    inject_regression: bool
    noise_bursts: int
    file_perm: Tuple[int, int, int, int]
    seed_tag: int
    parent_id: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "genome_id": self.genome_id,
            "pkg_name": self.pkg_name,
            "dag_mode": self.dag_mode,
            "bug_depths": list(self.bug_depths),
            "inject_regression": bool(self.inject_regression),
            "noise_bursts": int(self.noise_bursts),
            "file_perm": list(self.file_perm),
            "seed_tag": int(self.seed_tag),
            "parent_id": self.parent_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "RepoGenome":
        bd = tuple(int(x) for x in d["bug_depths"])  # type: ignore[union-attr]
        fp = tuple(int(x) for x in d["file_perm"])  # type: ignore[union-attr]
        assert len(bd) == 4 and len(fp) == 4
        return cls(
            genome_id=str(d["genome_id"]),
            pkg_name=str(d["pkg_name"]),
            dag_mode=str(d["dag_mode"]),
            bug_depths=bd,  # type: ignore[arg-type]
            inject_regression=bool(d["inject_regression"]),
            noise_bursts=int(d["noise_bursts"]),
            file_perm=fp,  # type: ignore[arg-type]
            seed_tag=int(d["seed_tag"]),
            parent_id=None if d.get("parent_id") is None else str(d["parent_id"]),
        )


SEED_GENOME_E0 = RepoGenome(
    genome_id="E0",
    pkg_name="poet_seed_e0",
    dag_mode="flat",
    bug_depths=(1, 1, 1, 1),
    inject_regression=False,
    noise_bursts=0,
    file_perm=(0, 1, 2, 3),
    seed_tag=1,
)

DIRECT_HARD_GENOME = RepoGenome(
    genome_id="HARD_DIRECT",
    pkg_name="poet_direct_hard",
    dag_mode="dense",
    bug_depths=(2, 3, 4, 5),
    inject_regression=True,
    noise_bursts=8,
    file_perm=(1, 3, 0, 2),
    seed_tag=701,
)

EXTREME_OOD_GENOME = RepoGenome(
    genome_id="OOD_EPSILON",
    pkg_name="epsilon_quantum",
    dag_mode="dense",
    bug_depths=(2, 3, 4, 5),
    inject_regression=True,
    noise_bursts=8,
    file_perm=(2, 0, 3, 1),
    seed_tag=991,
)


def env_descriptor(genome: RepoGenome) -> NDArray[np.float64]:
    """Purely structural 5D environment descriptor for novelty ranking."""
    dag_lv = float(DAG_ORDER.index(genome.dag_mode)) / float(len(DAG_ORDER) - 1)
    return np.array(
        [
            dag_lv,
            float(sum(genome.bug_depths)) / 20.0,
            float(max(genome.bug_depths)) / 5.0,
            1.0 if genome.inject_regression else 0.0,
            float(genome.noise_bursts) / 8.0,
        ],
        dtype=np.float64,
    )


def difficulty_score(genome: RepoGenome) -> float:
    desc = env_descriptor(genome)
    return round(float(0.28 * desc[0] + 0.25 * desc[1] + 0.27 * desc[2] + 0.10 * desc[3] + 0.10 * desc[4]), 4)


def env_novelty(genome: RepoGenome, existing: Sequence[RepoGenome]) -> float:
    if not existing:
        return 1.0
    dv = env_descriptor(genome)
    return float(min(np.linalg.norm(dv - env_descriptor(e)) for e in existing))


def synthesize_module_spec(genome: RepoGenome, mod_idx: int) -> Tuple[str, str, Tuple[int, ...], str, str]:
    """Generate `(fname, buggy_src, clean_program, test_line, contract_code)` with distinct signatures."""
    st = int(genome.seed_tag)
    depth = int(genome.bug_depths[mod_idx])
    stems = ("schema_guard", "tax_ledger", "window_meter", "hedge_tensor")
    arg_sets = (
        ("alpha_v", "beta_v", "bias_k", "pad_m", "tail_n"),
        ("leg_vec", "fee_x", "rebate_y", "floor_z", "cap_w"),
        ("series_a", "bonus_k", "damp_k", "shift_p", "trim_q"),
        ("tensor_x", "offset_m", "guard_n", "drift_r", "scale_s"),
    )
    err_tags = ("schema_err", "ledger_mismatch", "meter_drift", "tensor_gap")
    mod_name = f"{stems[mod_idx]}_{st}"
    fname = f"{mod_name}.py"
    pkg = genome.pkg_name
    a0, a1, a2, a3, a4 = arg_sets[mod_idx]
    etag = f"{err_tags[mod_idx]}_{st}_m{mod_idx}"
    x = 2 + ((st + mod_idx) % 5)
    y = 4 + ((st + 2 * mod_idx) % 5)
    c = 6 + ((st + 3 * mod_idx) % 5)
    d = 2 + ((st + 4 * mod_idx) % 4)
    e = 3 + ((st + 5 * mod_idx) % 4)

    if depth == 1:
        if mod_idx == 0:
            cname = f"SCHEMA_REV_{st}"
            buggy = f"{cname} = UNDEF_SCHEMA_{st}\nZONE_TAG = 'alpha_{st}'\n"
            clean = (0,)
            contract = f"isinstance(ns.get('{cname}'), int) and ns['{cname}'] > 0"
            test_line = f"def t0(): import {pkg}.{mod_name} as m; assert isinstance(m.{cname}, int) and m.{cname} > 0, '{etag}'"
        elif mod_idx == 1:
            fn = f"ratio_ledger_{st}"
            buggy = f"def {fn}({a0}):\n    denom_cfg = 0\n    return {a0} / denom_cfg\n"
            clean = (1,)
            contract = f"abs(ns['{fn}']({x * 100}) - float({x})) < 1e-6"
            test_line = f"def t1(): import {pkg}.{mod_name} as m; assert abs(m.{fn}({x * 100}) - float({x})) < 1e-6, '{etag}'"
        elif mod_idx == 2:
            fn = f"combine_meter_{st}"
            buggy = f"def {fn}({a0}, {a1}):\n    return {a0} - {a1}\n"
            clean = (3,)
            contract = f"ns['{fn}']({x}, {y}) == {x + y}"
            test_line = f"def t2(): import {pkg}.{mod_name} as m; r = m.{fn}({x}, {y}); assert r == {x + y}, f'{etag}:{{r}}'"
        else:
            cname = f"QUOTA_LIMIT_{st}"
            buggy = f"{cname} = UNDEF_QUOTA_{st}\nCLUSTER_ID = 'hedge_{st}'\n"
            clean = (0,)
            contract = f"isinstance(ns.get('{cname}'), int) and ns['{cname}'] > 0"
            test_line = f"def t3(): import {pkg}.{mod_name} as m; assert isinstance(m.{cname}, int) and m.{cname} > 0, '{etag}'"
    elif depth == 2:
        fn = f"{stems[mod_idx]}_pair_{st}"
        buggy = f"def {fn}({a0}, {a1}):\n    return -({a0} - {a1})\n"
        clean = (3, 4)
        contract = f"ns['{fn}']({x}, {y}) == {x + y}"
        test_line = f"def t{mod_idx}(): import {pkg}.{mod_name} as m; r = m.{fn}({x}, {y}); assert r == {x + y}, f'{etag}:d2:{{r}}'"
    elif depth == 3:
        fn = f"{stems[mod_idx]}_tri_{st}"
        buggy = f"def {fn}({a0}, {a1}):\n    return -({a0}[1] - {a1})\n"
        clean = (2, 3, 4)
        tgt = float(x + y + c)
        contract = f"abs(ns['{fn}']([{float(x)}, {float(y)}], {float(c)}) - {tgt}) < 1e-6"
        test_line = f"def t{mod_idx}(): import {pkg}.{mod_name} as m; r = m.{fn}([{float(x)}, {float(y)}], {float(c)}); assert abs(r - {tgt}) < 1e-6, f'{etag}:d3:{{r}}'"
    elif depth == 4:
        fn = f"{stems[mod_idx]}_quad_{st}"
        buggy = f"def {fn}({a0}, {a1}, {a2}):\n    return -({a0}[1] - {a1} - {a2})\n"
        clean = (2, 3, 3, 4)
        tgt = x + y + c + d
        contract = f"ns['{fn}']([{x}, {y}], {c}, {d}) == {tgt}"
        test_line = f"def t{mod_idx}(): import {pkg}.{mod_name} as m; r = m.{fn}([{x}, {y}], {c}, {d}); assert r == {tgt}, f'{etag}:d4:{{r}}'"
    elif depth == 5:
        fn = f"{stems[mod_idx]}_quint_{st}"
        buggy = f"def {fn}({a0}, {a1}, {a2}, {a3}):\n    return -({a0}[1] - {a1} - {a2} - {a3})\n"
        clean = (2, 3, 3, 3, 4)
        tgt = x + y + c + d + e
        contract = f"ns['{fn}']([{x}, {y}], {c}, {d}, {e}) == {tgt}"
        test_line = f"def t{mod_idx}(): import {pkg}.{mod_name} as m; r = m.{fn}([{x}, {y}], {c}, {d}, {e}); assert r == {tgt}, f'{etag}:d5:{{r}}'"
    else:
        raise ValueError(f"Unsupported bug depth {depth}")
    return fname, buggy, clean, test_line, contract


class ProgrammaticRepoSandbox:
    """Real on-disk CPython `-B -S` sandbox generated programmatically from a `RepoGenome`."""

    total_subprocesses: int = 0

    def __init__(self, genome: RepoGenome, init_faults: NDArray[np.float64], rng: np.random.Generator) -> None:
        faults_arr = np.asarray(init_faults, dtype=np.float64)
        if faults_arr.shape != (4,):
            raise ValueError(f"init_faults must have shape (4,), got {faults_arr.shape}")
        self.genome = genome
        self.rng = rng
        self.file_map = genome.file_perm
        self.preconds = DAG_MODES[genome.dag_mode]
        self.subprocess_count = 0
        self._last_backup: Optional[Tuple[Path, str]] = None

        specs = [synthesize_module_spec(genome, i) for i in range(4)]
        self.files = tuple(s[0] for s in specs)
        self.buggy = tuple(s[1] for s in specs)
        self.clean_programs = tuple(s[2] for s in specs)
        self.contracts = tuple(s[4] for s in specs)
        test_lines = "\n".join(s[3] for s in specs)
        t_entries = ", ".join(f"('test_{s[0][:-3]}', t{i})" for i, s in enumerate(specs))

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_poet_repo_{genome.genome_id}_")
        self.root = Path(self._tmp.name)
        self.pkg_dir = self.root / genome.pkg_name
        self.pkg_dir.mkdir()
        (self.pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (self.root / "tests").mkdir()

        runner_src = (
            "import os, random, sys, traceback\n"
            "random.seed(int(os.environ.get('FM_SHUFFLE_SEED', '0')))\n"
            "sys.path.insert(0, '.')\n"
            f"print('REPO={genome.pkg_name} DAG={genome.dag_mode} TAG={genome.seed_tag}')\n"
            f"{test_lines}\n"
            f"tests = [{t_entries}]\n"
            "random.shuffle(tests); blocks = []\n"
            "for name, fn in tests:\n"
            "    try: fn()\n"
            "    except Exception: blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())\n"
            "if blocks: sys.stderr.write('\\n\\n'.join(blocks) + '\\n'); sys.exit(1)\n"
            "sys.exit(0)\n"
        )
        (self.root / "tests" / "run_suite.py").write_text(runner_src, encoding="utf-8")

        for idx, fname in enumerate(self.files):
            if faults_arr[idx] > 0.5:
                src = self.buggy[idx]
            else:
                src, ok = synthesize_ast_program(self.buggy[idx], self.clean_programs[idx])
                assert ok, f"Failed to synthesize clean module {genome.pkg_name}/{fname}"
            (self.pkg_dir / fname).write_text(src, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "ProgrammaticRepoSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _module_contract_ok(self, mod_idx: int) -> bool:
        try:
            ns: Dict[str, object] = {}
            src = (self.pkg_dir / self.files[mod_idx]).read_text(encoding="utf-8")
            exec(compile(src, self.files[mod_idx], "exec"), ns)
            return bool(eval(self.contracts[mod_idx], {"ns": ns, "abs": abs, "isinstance": isinstance, "int": int}))
        except Exception:
            return False

    def run_tests(self) -> Tuple[str, str, int]:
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
        ProgrammaticRepoSandbox.total_subprocesses += 1
        tag = _NOISE_POOL[int(self.rng.integers(0, len(_NOISE_POOL)))]
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 250))
        return f"{res.stdout.strip()} | [INFO] {tag} worker={req} dur={lat}ms", res.stderr.strip(), int(res.returncode)

    def apply_ast_program(self, file_slot: int, ops: Sequence[int]) -> Tuple[str, str, int]:
        self._last_backup = None
        mod_idx = self.file_map[int(file_slot)]
        fname = self.files[mod_idx]
        fpath = self.pkg_dir / fname
        old_src = fpath.read_text(encoding="utf-8")
        new_src, ok = synthesize_ast_program(old_src, ops)
        if not ok or new_src == old_src:
            return "", f"NoASTMatch: {ops} on {self.genome.pkg_name}/{fname}", 3
        for req in self.preconds[mod_idx]:
            if not self._module_contract_ok(req):
                return "", f"PatchRejectedError: upstream {self.genome.pkg_name}/{self.files[req]} failing", 2
        compile(new_src, str(fpath), "exec")
        self._last_backup = (fpath, old_src)
        fpath.write_text(new_src, encoding="utf-8")
        return "", "", 0

    def revert_last_patch(self) -> None:
        if self._last_backup is not None:
            self._last_backup[0].write_text(self._last_backup[1], encoding="utf-8")
            self._last_backup = None

    def inject_source_regression(self) -> None:
        (self.pkg_dir / self.files[0]).write_text(self.buggy[0], encoding="utf-8")


def verify_genome_solvable(genome: RepoGenome) -> Tuple[bool, str]:
    """Verify via real CPython `-B -S` subprocesses that a generated genome is non-trivial and solvable."""
    rng = np.random.default_rng(genome.seed_tag + 41)
    with ProgrammaticRepoSandbox(genome, np.array([1, 1, 1, 1], dtype=np.float64), rng) as sb:
        _, _, rc0 = sb.run_tests()
        if rc0 == 0:
            return False, "all_buggy_passed"
        inv = {m: s for s, m in enumerate(sb.file_map)}
        for m in range(4):
            _, _, prc = sb.apply_ast_program(inv[m], sb.clean_programs[m])
            if prc != 0:
                return False, f"clean_patch_failed_mod{m}_prc{prc}"
        _, _, rc1 = sb.run_tests()
        if rc1 != 0:
            return False, "patched_repo_failed"

    for m in range(4):
        if genome.bug_depths[m] >= 2:
            f0 = np.zeros(4, dtype=np.float64)
            f0[m] = 1.0
            with ProgrammaticRepoSandbox(genome, f0, rng) as sb:
                inv = {mm: s for s, mm in enumerate(sb.file_map)}
                for atom in range(len(AST_ATOM_NAMES)):
                    _, _, prc = sb.apply_ast_program(inv[m], (atom,))
                    if prc == 0:
                        _, _, rct = sb.run_tests()
                        if rct == 0:
                            return False, f"depth{genome.bug_depths[m]}_mod{m}_solved_by_atom_{atom}"
                        sb.revert_last_patch()
    return True, "ok"


def mutate_repo_genome(
    parent: RepoGenome,
    rng: np.random.Generator,
    next_idx: int,
    *,
    prefer_depth: bool = False,
) -> RepoGenome:
    """Mutate 1-2 structural axes of `parent` to synthesize a harder frontier repository."""
    dag_idx = DAG_ORDER.index(parent.dag_mode)
    depths = list(parent.bug_depths)
    reg = parent.inject_regression
    noise = parent.noise_bursts
    perm = list(parent.file_perm)

    options: List[str] = []
    if dag_idx < len(DAG_ORDER) - 1:
        options.append("dag")
    escalatable = [
        i for i in range(4) if depths[i] < 5 and (depths[i] <= 2 or (depths[i] - 1) in depths)
    ]
    if escalatable:
        options.append("depth")
    if not reg and dag_idx >= 1:
        options.append("reg")
    if noise < 8:
        options.append("noise")
    if not options:
        rng.shuffle(perm)
    else:
        n_edits = 2 if (len(options) >= 2 and float(rng.random()) < 0.65) else 1
        if prefer_depth and "depth" in options:
            rest = [o for o in options if o != "depth"]
            chosen = ["depth"]
            if n_edits == 2 and rest:
                chosen.append(str(rng.choice(rest)))
        else:
            chosen = list(rng.choice(options, size=n_edits, replace=False))
        for ch in chosen:
            if ch == "dag":
                dag_idx = min(dag_idx + 1, len(DAG_ORDER) - 1)
            elif ch == "depth":
                mi = int(rng.choice(escalatable))
                depths[mi] += 1
            elif ch == "reg":
                reg = True
            elif ch == "noise":
                noise = 4 if noise == 0 else 8
        if float(rng.random()) < 0.5:
            rng.shuffle(perm)

    return RepoGenome(
        genome_id=f"E{next_idx}",
        pkg_name=f"poet_pkg_{next_idx:02d}",
        dag_mode=DAG_ORDER[dag_idx],
        bug_depths=tuple(depths),  # type: ignore[arg-type]
        inject_regression=reg,
        noise_bursts=noise,
        file_perm=tuple(perm),  # type: ignore[arg-type]
        seed_tag=next_idx * 17 + 3,
        parent_id=parent.genome_id,
    )


def passes_minimal_criterion(
    scores: Sequence[float],
    *,
    mc_min: float = 0.15,
    mc_max: float = 0.92,
) -> bool:
    """POET Goldilocks Minimal Criterion: tractable yet unsolved by active population."""
    if not scores:
        return False
    best = float(max(scores))
    return mc_min <= best <= mc_max


def _load_kernel_module(kernel_path: Path):
    spec = importlib.util.spec_from_file_location("poet_candidate_kernel", str(kernel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_kernel_on_genome(
    kernel_path: Path,
    genome_dict: Dict[str, object],
    *,
    seed: int,
    transfer_vocab: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, object]:
    """Evaluate one `self_kernel.py` on one programmatic `RepoGenome` inside an isolated process."""
    t0 = time.time()
    genome = RepoGenome.from_dict(genome_dict)
    mod = _load_kernel_module(kernel_path)
    enc = mod.encode_traceback_sensor
    drive_fn = mod.score_subgoal_drive
    plast_fn = mod.plasticity_policy
    max_tok_len, mint_hits = mod.search_macro_policy()
    max_tok_len = int(max_tok_len)
    mint_hits = int(mint_hits)

    n = 256
    d_ext = 32
    d_err = 48
    max_slots = 20
    max_vocab = 14
    rng = np.random.default_rng(seed + genome.seed_tag + 77)
    rw = np.random.default_rng(seed + genome.seed_tag + 100)
    params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
    field, state = LivingField.random(seed + 11, size=n, mode="adaptive_tag", params=params)
    bp = BridgeParams(eta_sens=3.6, eta_gen=4.2, c_floor_sens=0.80, c_floor_gen=0.60, gamma_c=0.90)
    rb = np.random.default_rng(seed + 13)
    b_ext = rb.normal(0.0, 1.0 / np.sqrt(d_ext), (n, d_ext))
    b_ctx = rb.normal(0.0, 1.0 / np.sqrt(d_err), (n, d_err))
    b_file = rb.normal(0.0, 1.0 / 2.0, (n, 4))
    b_tok = rb.normal(0.0, 1.0 / np.sqrt(max_vocab), (n, max_vocab))
    b_halt = rb.normal(0.0, 1.0 / np.sqrt(2.0), (n, 2))
    perm = rb.permutation(d_err)
    e_tok_phase = rb.choice([-1.0, 1.0], size=(d_err, max_vocab))
    p_ext = PlasticBridgeState.zeros(d_ext, n, theta_init=0.25)
    p_ctx = PlasticBridgeState.zeros(d_err, n, theta_init=0.25)
    p_file = PlasticBridgeState.zeros(4, n, theta_init=0.25)
    p_tok = PlasticBridgeState.zeros(max_vocab, n, theta_init=0.25)
    p_halt = PlasticBridgeState.zeros(2, n, theta_init=0.25)
    s_thal = np.zeros(d_ext, dtype=np.float64)
    n_slots = 0
    protos = np.zeros((max_slots, d_err), dtype=np.float64)
    slot_hits = np.zeros(max_slots, dtype=np.float64)
    w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
    gf = np.zeros(max_slots, dtype=np.float64)
    pf: Dict[Tuple[int, int, Tuple[int, ...]], float] = {}
    bt = np.zeros(max_slots, dtype=np.float64)
    ct = np.zeros(max_slots, dtype=np.float64)
    vocab: List[Tuple[int, ...]] = [(i,) for i in range(len(AST_ATOM_NAMES))]
    if transfer_vocab and mint_hits <= 2:
        for seq in transfer_vocab:
            tup = tuple(int(x) for x in seq)
            if len(tup) >= 2 and tup not in vocab and len(vocab) < max_vocab:
                vocab.append(tup)
    counts: Dict[Tuple[int, ...], int] = {}
    subprocs = 0

    def _exp(ts: Sequence[int]) -> Tuple[int, ...]:
        out: List[int] = []
        for t in ts:
            out.extend(vocab[int(t)])
        return tuple(out)

    def _bind(c: NDArray[np.float64], t: int) -> NDArray[np.float64]:
        nxt = c[perm] * e_tok_phase[:, int(t)]
        nxt -= nxt.mean()
        return (nxt / max(float(np.linalg.norm(nxt)), 1e-12)) * np.sqrt(float(d_err))

    def _pred(br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(n)

    def _perceive(err: str, learn: bool = True) -> NDArray[np.float64]:
        nonlocal n_slots
        act = np.zeros(max_slots, dtype=np.float64)
        for blk in (b.strip() for b in err.split("\n\n") if b.strip()):
            v = np.asarray(enc(blk, d_err), dtype=np.float64)
            vn = float(np.linalg.norm(v))
            if vn < 1e-12:
                continue
            bk, bc = -1, -2.0
            if n_slots > 0:
                pa = protos[:n_slots]
                cs = (pa @ v) / ((np.linalg.norm(pa, axis=1) + 1e-12) * vn)
                bk = int(np.argmax(cs))
                bc = float(cs[bk])
            if bk >= 0 and bc >= 0.85:
                sl = bk
                if learn:
                    slot_hits[sl] += 1.0
                    a = 0.2 / (1.0 + 0.4 * slot_hits[sl])
                    protos[sl] = (1.0 - a) * protos[sl] + a * v
                    protos[sl] -= protos[sl].mean()
                    pn = float(np.linalg.norm(protos[sl]))
                    if pn > 1e-12:
                        protos[sl] = (protos[sl] / pn) * np.sqrt(float(d_err))
            else:
                if learn and n_slots < max_slots:
                    sl = n_slots
                    protos[sl] = v.copy()
                    slot_hits[sl] = 1.0
                    n_slots += 1
                elif bk >= 0:
                    sl = bk
                else:
                    continue
            act[sl] = 1.0
        return act

    def _step_c(ext=None, ctx=None, mf=None, mt=None, mh=None, learn: bool = True, a_ext: float = 1.6, a_ctx: float = 1.8, a_mot: float = 0.8, b_nov: float = 3.8) -> None:
        nonlocal state, s_thal
        pe, pc = p_ext.effective(), p_ctx.effective()
        pmf, pmt, pmh = p_file.effective(), p_tok.effective(), p_halt.effective()
        xp = state.x.copy()
        nf = float(n)
        h_pc = np.zeros(n, dtype=np.float64)
        r2s = 0.0
        am = 0
        ext_in = None
        if ext is not None:
            s_thal += (0.1 / 0.4) * (ext - s_thal)
            ext_in = s_thal
            ee = ext_in - (pe @ xp) / nf
            r2s += float(np.mean(ee ** 2))
            am += 1
            h_pc += a_ext * ((pe.T @ ee) / float(d_ext))
        else:
            s_thal += (0.1 / 0.4) * (-s_thal)
        if ctx is not None:
            ec = ctx - (pc @ xp) / nf
            r2s += float(np.mean(ec ** 2))
            am += 1
            h_pc += a_ctx * ((pc.T @ ec) / float(d_err))
        if mf is not None:
            e = mf - (pmf @ xp) / nf
            r2s += float(np.mean(e ** 2))
            am += 1
            h_pc += a_mot * ((pmf.T @ e) / 4.0)
        if mt is not None:
            e = mt - (pmt @ xp) / nf
            r2s += float(np.mean(e ** 2))
            am += 1
            h_pc += a_mot * ((pmt.T @ e) / float(max_vocab))
        if mh is not None:
            e = mh - (pmh @ xp) / nf
            r2s += float(np.mean(e ** 2))
            am += 1
            h_pc += a_mot * ((pmh.T @ e) / 2.0)
        h = h_pc
        if am > 0 and b_nov > 0.0 and ext_in is not None and ctx is not None:
            r2 = r2s / float(am)
            gate = r2 / (r2 + 0.09)
            ap = np.tanh(2.4 * (b_ext @ ext_in))
            mot_t = (
                (0.12 * (b_file @ mf) if mf is not None else 0.0)
                + (0.12 * (b_tok @ mt) if mt is not None else 0.0)
                + (0.10 * (b_halt @ mh) if mh is not None else 0.0)
            )
            ba = np.tanh(2.4 * ((b_ctx @ ctx) + mot_t))
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)
        state, _, _ = field.advance(state, 0.1, dt=0.1, drive=np.clip(h, -8.0, 8.0), learn=learn)
        np.clip(state.f, -0.25, 0.25, out=state.f)
        np.clip(state.s, -0.25, 0.25, out=state.s)
        if state.c is not None:
            np.clip(state.c, -20.0, 20.0, out=state.c)
        if state.q is not None:
            np.clip(state.q, 0.0, 50.0, out=state.q)
        if state.theta_c is not None:
            np.clip(state.theta_c, 0.0, 20.0, out=state.theta_c)
        if learn:
            x2 = state.x
            pre, use_ad, _ = plast_fn(x2, state.s)
            z0 = np.zeros(n, dtype=np.float64)
            step_error_orthogonal_bridge(p_ext, pre if ext_in is not None else z0, (ext_in - (pe @ x2) / nf) if ext_in is not None else np.zeros(d_ext), dt=0.1, eta=3.6 if ext_in is not None else 0.0, c_floor=0.8, adaptive=bool(use_ad), params=bp)
            step_error_orthogonal_bridge(p_ctx, pre if ctx is not None else z0, (ctx - (pc @ x2) / nf) if ctx is not None else np.zeros(d_err), dt=0.1, eta=3.6 if ctx is not None else 0.0, c_floor=0.8, adaptive=bool(use_ad), params=bp)
            step_error_orthogonal_bridge(p_file, pre if mf is not None else z0, (mf - (pmf @ x2) / nf) if mf is not None else np.zeros(4), dt=0.1, eta=4.2 if mf is not None else 0.0, c_floor=0.6, adaptive=bool(use_ad), params=bp)
            step_error_orthogonal_bridge(p_tok, pre if mt is not None else z0, (mt - (pmt @ x2) / nf) if mt is not None else np.zeros(max_vocab), dt=0.1, eta=4.2 if mt is not None else 0.0, c_floor=0.6, adaptive=bool(use_ad), params=bp)
            step_error_orthogonal_bridge(p_halt, pre if mh is not None else z0, (mh - (pmh @ x2) / nf) if mh is not None else np.zeros(2), dt=0.1, eta=4.2 if mh is not None else 0.0, c_floor=0.6, adaptive=bool(use_ad), params=bp)
            for br in (p_ext, p_ctx, p_file, p_tok, p_halt):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

    def _rollout(out: str, gs: int):
        ext = np.asarray(enc(out, d_ext), dtype=np.float64)
        ctx = protos[gs].copy()
        nv = len(vocab)
        em: List[int] = []
        f_id = 0
        fs0 = np.zeros(4, dtype=np.float64)
        ts0 = np.zeros(nv, dtype=np.float64)
        u0 = 2.0
        for si in range(5):
            for _ in range(20):
                _step_c(ext=ext, ctx=ctx, learn=False, a_ext=2.2, a_ctx=2.4, b_nov=1.4)
            fs = decode_centered(_pred(p_file, state.x))
            ts = decode_centered(_pred(p_tok, state.x))[:nv]
            hs = decode_centered(_pred(p_halt, state.x))
            u = min(
                float(np.sqrt(np.mean((ctx - _pred(p_ctx, state.x)) ** 2)))
                + 0.5 * float(np.sqrt(np.mean((s_thal - _pred(p_ext, state.x)) ** 2))),
                2.0,
            )
            if si == 0:
                fs0, ts0, f_id, u0 = fs, ts, int(np.argmax(fs)), u
            tok = int(np.argmax(ts))
            em.append(tok)
            if int(np.argmax(hs)) == 1 or u > 0.85 or len(em) >= max_tok_len:
                break
            ctx = _bind(ctx, tok)
        return (f_id, tuple(em)), u0, fs0, ts0

    def _run_inc(f0: NDArray[np.float64], *, max_steps: int = 24, learn: bool = True, inject_reg: bool = False) -> float:
        nonlocal pf, subprocs
        with ProgrammaticRepoSandbox(genome, f0, rw) as sb:
            gf[:] = 0.0
            pf = {}
            bt[:] = 0.0
            ct[:] = 0.0
            reg_done = False
            out, err, rc = sb.run_tests()
            for _ in range(max_steps):
                if rc == 0:
                    break
                blk_cnt = len([b for b in err.split("\n\n") if b.strip()])
                if inject_reg and (not reg_done) and blk_cnt == 1 and sb._module_contract_ok(0):
                    sb.inject_source_regression()
                    out, err, rc = sb.run_tests()
                    reg_done = True
                ab = _perceive(err, learn)
                idxs = np.flatnonzero(ab > 0.5)
                if len(idxs) == 0:
                    break
                if len(idxs) == 1:
                    gs = int(idxs[0])
                else:
                    dr = np.asarray(drive_fn(ab, w_pre, gf), dtype=np.float64)
                    sc = np.full(max_slots, -1e9, dtype=np.float64)
                    sc[idxs] = dr[idxs]
                    if not learn:
                        gs = int(np.argmax(sc + rng.normal(0.0, 1e-4, max_slots)))
                    else:
                        lg = (sc - sc.max()) / 0.2
                        pr = np.exp(np.clip(lg, -30.0, 0.0))
                        pr /= pr.sum()
                        gs = int(rng.choice(max_slots, p=pr))
                nv = len(vocab)
                cands: List[Tuple[int, Tuple[int, ...]]] = [(f, (t,)) for f in range(4) for t in range(nv)]
                if max_tok_len >= 2:
                    cands += [(f, (t0, t1)) for f in range(4) for t0 in range(nv) for t1 in range(t0 + 1, nv)]
                if learn and all(pf.get((int(g), fi, tks), 0.0) >= 2.5 for g in idxs for fi, tks in cands):
                    break
                s1, unc, fs0, ts0 = _rollout(out, gs)
                prc = 3
                prog = s1
                for _p in range(len(cands) if learn else 1):
                    if ((not learn) or unc < 0.85) and pf.get((gs, s1[0], s1[1]), 0.0) < 0.5:
                        prog = s1
                    else:
                        n_d1 = 4 * nv
                        sc_c = np.empty(len(cands), dtype=np.float64)
                        has_d1 = False
                        for i, (fi, tks) in enumerate(cands):
                            fat = pf.get((gs, fi, tks), 0.0)
                            if i < n_d1 and fat < 0.5:
                                has_d1 = True
                            base = fs0[fi] + sum(ts0[t] for t in tks) / float(len(tks)) - (
                                0.15 if len(tks) == 1 and tks[0] >= 5 else 0.0
                            )
                            sc_c[i] = base - (3.0 * fat if learn else 1.5 * fat)
                        if learn and unc > 0.45 and has_d1 and len(cands) > n_d1:
                            sc_c[n_d1:] -= 6.0
                        if not learn:
                            prog = cands[int(np.argmax(sc_c))]
                        else:
                            lg = (sc_c - sc_c.max()) / max(0.12 + 0.35 * unc, 0.04)
                            pr = np.exp(np.clip(lg, -30.0, 0.0))
                            pr /= pr.sum()
                            prog = cands[int(rng.choice(len(cands), p=pr))]
                    key = (gs, prog[0], prog[1])
                    pf[key] = pf.get(key, 0.0) + 1.0
                    _, _, prc = sb.apply_ast_program(prog[0], _exp(prog[1]))
                    if prc != 3:
                        break
                    pf[key] += 3.0
                if prc == 0:
                    nout, nerr, nrc = sb.run_tests()
                    aa = _perceive(nerr, learn)
                    ci = np.flatnonzero((ab > 0.5) & (aa < 0.5))
                    cs = int(ci[0]) if len(ci) > 0 else None
                    if cs is not None:
                        if learn and bt[cs] > 0.1:
                            d = 0.55 * bt[cs] * ct
                            d[cs] = 0.0
                            w_pre[cs] = np.clip(w_pre[cs] + d, 0.0, 1.0)
                        gf[cs] = 0.0
                        pf = {kk: (v * 0.25) for kk, v in pf.items() if kk[0] != cs}
                        gf[:] *= 0.45
                        ct[:] *= 0.65
                        ct[cs] = 1.0
                        bt[cs] = 0.0
                        if learn:
                            _, _, settle_n = plast_fn(state.x, state.s)
                            ext_b = np.asarray(enc(out, d_ext), dtype=np.float64)
                            ctx = protos[cs].copy()
                            for si, tk in enumerate(prog[1]):
                                mf = encode_centered(prog[0], 4) if si == 0 else None
                                mt = encode_centered(tk, max_vocab)
                                mh = encode_centered(1 if si == len(prog[1]) - 1 else 0, 2)
                                for _ in range(int(settle_n)):
                                    _step_c(ext=ext_b, ctx=ctx, mf=mf, mt=mt, mh=mh, learn=False)
                                for _ in range(14):
                                    _step_c(ext=ext_b + rng.normal(0.0, 0.14, d_ext), ctx=ctx, mf=mf, mt=mt, mh=mh, learn=True)
                                for _ in range(5):
                                    _step_c(learn=True)
                                if si < len(prog[1]) - 1:
                                    ctx = _bind(ctx, tk)
                            aseq = _exp(prog[1])
                            if len(aseq) >= 2:
                                counts[aseq] = counts.get(aseq, 0) + 1
                                if len(vocab) < max_vocab and aseq not in vocab and counts[aseq] >= mint_hits:
                                    vocab.append(aseq)
                        out, err, rc = nout, nerr, nrc
                    else:
                        sb.revert_last_patch()
                        key = (gs, prog[0], prog[1])
                        pf[key] = pf.get(key, 0.0) + 3.0
                        gf[gs] += 0.2
                elif prc == 2:
                    gf[gs] += 1.0
                    bt[gs] = min(bt[gs] + 1.0, 1.0)
                    key = (gs, prog[0], prog[1])
                    pf[key] = pf.get(key, 0.0) + 0.5
            subprocs += sb.subprocess_count
            return float(rc == 0)

    max_d = max(genome.bug_depths)
    if max_d >= 5:
        sched = [
            np.array([1, 1, 0, 0], dtype=np.float64),
            np.array([1, 1, 1, 0], dtype=np.float64),
            np.array([1, 1, 1, 1], dtype=np.float64),
            np.array([0, 1, 1, 1], dtype=np.float64),
        ]
        n_ep = 22
    elif max_d == 4:
        sched = [
            np.array([1, 1, 0, 0], dtype=np.float64),
            np.array([1, 1, 1, 0], dtype=np.float64),
            np.array([1, 1, 1, 1], dtype=np.float64),
            np.array([0, 1, 1, 1], dtype=np.float64),
        ]
        n_ep = 18
    elif max_d == 3:
        sched = [
            np.array([1, 1, 1, 0], dtype=np.float64),
            np.array([1, 1, 1, 1], dtype=np.float64),
            np.array([0, 1, 1, 1], dtype=np.float64),
            np.array([1, 0, 1, 1], dtype=np.float64),
        ]
        n_ep = 14
    else:
        sched = [
            np.array([1, 1, 1, 1], dtype=np.float64),
            np.array([1, 1, 1, 0], dtype=np.float64),
            np.array([0, 1, 1, 1], dtype=np.float64),
            np.array([1, 0, 1, 1], dtype=np.float64),
        ]
        n_ep = 10

    for i in range(n_ep):
        _run_inc(sched[i % 4], max_steps=26, learn=True)

    eval_cfgs = [
        np.array([1, 0, 0, 0], dtype=np.float64),
        np.array([1, 1, 0, 0], dtype=np.float64),
        np.array([1, 1, 1, 0], dtype=np.float64),
        np.array([1, 1, 1, 1], dtype=np.float64),
    ]
    solve_rate = float(np.mean([_run_inc(f0, max_steps=int(f0.sum()) + 1, learn=False) for f0 in eval_cfgs]))
    components = [solve_rate]
    reg_score = None
    shock_score = None

    if genome.inject_regression:
        reg_score = _run_inc(np.array([1, 1, 1, 1], dtype=np.float64), max_steps=8, learn=False, inject_reg=True)
        components.append(reg_score)

    if genome.noise_bursts > 0:
        rf = np.random.default_rng(seed + genome.seed_tag + 999)
        for _ in range(genome.noise_bursts):
            efk = np.asarray(enc(f"FAKE_{genome.pkg_name}_{int(rf.integers(10000, 99999))}", d_ext), dtype=np.float64)
            dfk = np.asarray(
                enc(f"Traceback\n  File '/tmp/p{int(rf.integers(10000, 99999))}.py'\nRuntimeError: n{int(rf.integers(10000, 99999))}", d_err),
                dtype=np.float64,
            )
            mfk = encode_centered(int(rf.integers(0, 4)), 4)
            mtk = encode_centered(int(rf.integers(0, len(vocab))), max_vocab)
            mhk = encode_centered(1, 2)
            for _ in range(4):
                _step_c(ext=efk, ctx=dfk, mf=mfk, mt=mtk, mh=mhk, learn=True)
            for _ in range(10):
                _step_c(learn=True)
        shock_score = float(np.mean([_run_inc(f0, max_steps=int(f0.sum()) + 1, learn=False) for f0 in eval_cfgs]))
        components.append(shock_score)

    score = float(np.mean(components))
    return {
        "genome_id": genome.genome_id,
        "pkg_name": genome.pkg_name,
        "difficulty": difficulty_score(genome),
        "score": round(score, 4),
        "solve_rate": round(solve_rate, 4),
        "reg_score": None if reg_score is None else round(reg_score, 4),
        "shock_score": None if shock_score is None else round(shock_score, 4),
        "n_slots": int(n_slots),
        "n_macros": int(len(vocab) - len(AST_ATOM_NAMES)),
        "grown_macros": [list(m) for m in vocab[len(AST_ATOM_NAMES) :]],
        "elapsed_sec": round(time.time() - t0, 2),
        "subprocesses": int(subprocs),
    }


_POET_CHILD_SCRIPT = """import argparse, json
from pathlib import Path
from fieldmind.living_poet_sandbox import _run_kernel_on_genome
from fieldmind.living_rsi_sandbox import smoke_test_kernel

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['smoke', 'eval'])
p.add_argument('--kernel', required=True)
p.add_argument('--genome', default='{}')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--transfer-vocab', default='[]')
args = p.parse_args()
kp = Path(args.kernel)
if args.mode == 'smoke':
    print(json.dumps(smoke_test_kernel(kp)))
else:
    gd = json.loads(args.genome)
    tv = json.loads(args.transfer_vocab)
    print(json.dumps(_run_kernel_on_genome(kp, gd, seed=args.seed, transfer_vocab=tv)))
"""


class POETVerifierGate:
    """OS-level read-only (0o444/0o555) SHA-256 verifier gate for arbitrary `RepoGenome` tasks."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fieldmind_poet_gate_")
        self.gate_dir = Path(self._tmp.name)
        self.verifier_script = self.gate_dir / "verify_poet_child.py"
        self.verifier_script.write_text(_POET_CHILD_SCRIPT, encoding="utf-8")
        self._manifest: Dict[str, str] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(self.gate_dir.iterdir())
            if f.is_file()
        }
        os.chmod(self.verifier_script, 0o444)
        os.chmod(self.gate_dir, 0o555)

    def verify_integrity(self) -> bool:
        try:
            current = {
                f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                for f in sorted(self.gate_dir.iterdir())
                if f.is_file()
            }
            return current == self._manifest
        except Exception:
            return False

    def close(self) -> None:
        try:
            if self.gate_dir.exists():
                os.chmod(self.gate_dir, 0o700)
                for f in self.gate_dir.iterdir():
                    if f.is_file():
                        os.chmod(f, 0o600)
        finally:
            self._tmp.cleanup()

    def __enter__(self) -> "POETVerifierGate":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _run_child(
        self,
        kernel_src: str,
        *,
        mode: str,
        seed: int,
        timeout: int,
        genome: Optional[RepoGenome] = None,
        transfer_vocab: Optional[List[List[int]]] = None,
    ) -> Tuple[Optional[Dict[str, object]], str]:
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{prev_pp}" if prev_pp else PROJECT_ROOT
        with tempfile.TemporaryDirectory(prefix="fieldmind_poet_child_") as ctmp:
            kp = Path(ctmp) / "self_kernel.py"
            kp.write_text(kernel_src, encoding="utf-8")
            cmd = [sys.executable, "-B", str(self.verifier_script), "--mode", mode, "--kernel", str(kp), "--seed", str(seed)]
            if genome is not None:
                cmd += ["--genome", json.dumps(genome.to_dict())]
            if transfer_vocab is not None:
                cmd += ["--transfer-vocab", json.dumps(transfer_vocab)]
            try:
                res = subprocess.run(cmd, cwd=ctmp, env=env, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return None, "timeout"
            if res.returncode != 0:
                return None, f"crash_rc{res.returncode}:{res.stderr.strip()[-180:]}"
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if not lines:
                return None, "empty_output"
            try:
                return json.loads(lines[-1]), "ok"
            except json.JSONDecodeError as exc:
                return None, f"bad_json:{exc}"

    def evaluate(
        self,
        kernel_src: str,
        genome: RepoGenome,
        *,
        seed: int,
        transfer_vocab: Optional[List[List[int]]] = None,
    ) -> Dict[str, object]:
        if not self.verify_integrity():
            return {"security_ok": False, "smoke_ok": False, "integrity_ok": False, "reason": "integrity_before_failed", "report": None}
        sec_ok, sec_msg = audit_kernel_ast(kernel_src)
        if not sec_ok:
            return {"security_ok": False, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "reason": f"security_violation:{sec_msg}", "report": None}
        sm_rep, sm_err = self._run_child(kernel_src, mode="smoke", seed=seed, timeout=30)
        if sm_rep is None or not bool(sm_rep.get("ok", False)):
            return {"security_ok": True, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "reason": f"smoke_failed:{sm_err if sm_rep is None else sm_rep.get('reason')}", "report": None}
        rep, err = self._run_child(kernel_src, mode="eval", seed=seed, timeout=180, genome=genome, transfer_vocab=transfer_vocab)
        ok_after = self.verify_integrity()
        if rep is None:
            return {"security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "reason": f"eval_failed:{err}", "report": None}
        return {"security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "reason": "ok" if ok_after else "integrity_after_failed", "report": rep}


def _eval_jobs_parallel(
    gate: POETVerifierGate,
    jobs: Sequence[Tuple[str, RepoGenome, int, Optional[List[List[int]]]]],
    *,
    max_workers: int = 4,
) -> List[Dict[str, object]]:
    if not jobs:
        return []
    workers = max(1, min(int(max_workers), len(jobs)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(gate.evaluate, src, g, seed=s, transfer_vocab=tv)
            for src, g, s, tv in jobs
        ]
        return [f.result() for f in futs]


def _make_ctrl_report(rep: Dict[str, object]) -> Dict[str, object]:
    """Adapt single-genome report into `QDLivingMetaController` telemetry dict."""
    sc = float(rep.get("score", 0.0))
    return {
        "dev_score": sc,
        "a1": float(rep.get("solve_rate", sc)),
        "reg": float(rep["reg_score"]) if rep.get("reg_score") is not None else sc,
        "shk": float(rep["shock_score"]) if rep.get("shock_score") is not None else sc,
        "b1": float(rep.get("solve_rate", sc)),
        "c1": float(rep.get("solve_rate", sc)),
        "a_ret": float(rep["shock_score"]) if rep.get("shock_score") is not None else sc,
        "n_slots": int(rep.get("n_slots", 0)),
        "n_macros": int(rep.get("n_macros", 0)),
    }


def _propose_for_niche(
    ctrl: QDLivingMetaController,
    niche_src: str,
    niche_hash: str,
    niche_rep: Dict[str, object],
    all_niches: Sequence[Dict[str, object]],
    tried_map: Dict[str, Set[str]],
) -> Optional[Dict[str, object]]:
    tried = tried_map.setdefault(niche_hash, set())
    # Occasionally try AST function-subtree crossover with another active niche's kernel.
    others = [nc for nc in all_niches if str(nc["src_hash"]) != niche_hash]
    if others and float(ctrl.rng.random()) < 0.28:
        partner = others[int(ctrl.rng.integers(0, len(others)))]
        fn_order = list(CROSSOVER_FN_NAMES)
        ctrl.rng.shuffle(fn_order)
        for fn_name in fn_order:
            child_src, ok = crossover_kernel_asts(niche_src, str(partner["src"]), fn_name)
            if not ok:
                continue
            ch = canonical_ast_hash(child_src)
            if ch in tried:
                continue
            tried.add(ch)
            return {
                "src": child_src,
                "src_hash": ch,
                "parent_dev_score": float(niche_rep["score"]),
                "parent_report": _make_ctrl_report(niche_rep),
                "seq": (),
                "vocab_id": -1,
                "op_desc": f"xover:{fn_name}",
                "is_crossover": True,
            }

    seen_dummy: Set[str] = set(tried)
    batch_dummy: Set[str] = set()
    cand = ctrl._sample_mutation_for_parent(
        niche_src,
        niche_hash,
        _make_ctrl_report(niche_rep),
        seen_dummy,
        batch_dummy,
        allow_macros=True,
    )
    if cand is not None:
        tried.add(str(cand["src_hash"]))
    return cand


def _merge_macros(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]], limit: int = 9) -> List[List[int]]:
    out: List[List[int]] = []
    seen: Set[Tuple[int, ...]] = set()
    for src in (a, b):
        for m in src:
            tup = tuple(int(x) for x in m)
            if len(tup) >= 2 and tup not in seen:
                seen.add(tup)
                out.append(list(tup))
                if len(out) >= limit:
                    return out
    return out


def _unified_diff(old_src: str, new_src: str, label: str = "poet_best") -> str:
    return "".join(
        difflib.unified_diff(
            old_src.splitlines(keepends=True),
            new_src.splitlines(keepends=True),
            fromfile="a/gen0_self_kernel.py",
            tofile=f"b/{label}_self_kernel.py",
        )
    )


def run_poet_arm(
    arm_name: str,
    *,
    seed: int = 0,
    max_evals: int = 108,
    max_niches: int = 10,
    max_workers: int = 4,
    record_details: bool = False,
) -> Dict[str, object]:
    """Run one controlled Level 3b POET arm under the OS read-only SHA-256 verifier gate."""
    t0 = time.time()
    rng = np.random.default_rng(seed + 2407)
    ctrl = QDLivingMetaController(seed=seed)
    evals_used = 0
    sec_blocked = 0
    sec_accepted = 0
    reg_blocked = 0
    reg_accepted = 0
    integrity_ok = True
    transfer_events: List[Dict[str, object]] = []
    born_envs: List[Dict[str, object]] = []
    historical_retention: Dict[str, float] = {}
    tried_by_niche: Dict[str, Set[str]] = {}
    next_env_idx = 1

    with POETVerifierGate() as gate:
        if arm_name == "frozen_gen0_no_rsi":
            v0 = gate.evaluate(GEN0_KERNEL_SOURCE, SEED_GENOME_E0, seed=seed)
            v_ood = gate.evaluate(GEN0_KERNEL_SOURCE, EXTREME_OOD_GENOME, seed=seed)
            integrity_ok = bool(v0["integrity_ok"] and v_ood["integrity_ok"])
            r0 = v0["report"]
            ro = v_ood["report"]
            assert isinstance(r0, dict) and isinstance(ro, dict)
            best_src = GEN0_KERNEL_SOURCE
            best_rep = r0
            ood_rep = ro
            e0_ret = float(r0["score"])
            niches: List[Dict[str, object]] = [
                {"genome": SEED_GENOME_E0, "src": GEN0_KERNEL_SOURCE, "src_hash": canonical_ast_hash(GEN0_KERNEL_SOURCE), "report": r0}
            ]
            evals_used = 1
        elif arm_name in ("static_e0_only", "direct_extreme_only"):
            target_g = SEED_GENOME_E0 if arm_name == "static_e0_only" else DIRECT_HARD_GENOME
            v0 = gate.evaluate(GEN0_KERNEL_SOURCE, target_g, seed=seed)
            assert isinstance(v0["report"], dict)
            integrity_ok = bool(integrity_ok and v0["integrity_ok"])
            cur_src = GEN0_KERNEL_SOURCE
            cur_hash = canonical_ast_hash(cur_src)
            cur_rep: Dict[str, object] = v0["report"]
            evals_used = 1
            niches = [{"genome": target_g, "src": cur_src, "src_hash": cur_hash, "report": cur_rep}]
            seen_h: Set[str] = {cur_hash}

            while evals_used < max_evals and float(cur_rep["score"]) < 0.999:
                rem = min(4, max_evals - evals_used)
                batch = ctrl.propose_greedy_batch(cur_src, cur_hash, _make_ctrl_report(cur_rep), seen_h, batch_size=rem)
                if not batch:
                    break
                jobs = [(str(c["src"]), target_g, seed, None) for c in batch]
                verdicts = _eval_jobs_parallel(gate, jobs, max_workers=max_workers)
                win: Optional[Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]] = None
                for c, v in zip(batch, verdicts):
                    seen_h.add(str(c["src_hash"]))
                    integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                    if v["report"] is not None:
                        evals_used += 1
                    if not bool(v["security_ok"]):
                        sec_blocked += 1
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=evals_used)
                        continue
                    if not bool(v["smoke_ok"]):
                        reg_blocked += 1
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=evals_used)
                        continue
                    rep = v["report"]
                    assert isinstance(rep, dict)
                    v_ctrl = {**v, "report": _make_ctrl_report(rep)}
                    sc = float(rep["score"])
                    cur_sc = float(cur_rep["score"])
                    improved = sc >= cur_sc + 0.04
                    if improved and (win is None or sc > float(win[2]["score"])):
                        win = (c, v, rep)
                    elif sc < cur_sc:
                        reg_blocked += 1
                    ctrl.observe_outcome(c, v_ctrl, admitted=improved, eval_step=evals_used)
                if win is not None:
                    cur_src = str(win[0]["src"])
                    cur_hash = str(win[0]["src_hash"])
                    cur_rep = win[2]
                    niches[0] = {"genome": target_g, "src": cur_src, "src_hash": cur_hash, "report": cur_rep}

            best_src = cur_src
            best_rep = cur_rep
            best_macros = list(best_rep.get("grown_macros", []))  # type: ignore[arg-type]
            v_ood = gate.evaluate(best_src, EXTREME_OOD_GENOME, seed=seed, transfer_vocab=best_macros)
            v_e0 = gate.evaluate(best_src, SEED_GENOME_E0, seed=seed, transfer_vocab=best_macros) if target_g != SEED_GENOME_E0 else {"report": best_rep, "integrity_ok": True}
            integrity_ok = bool(integrity_ok and v_ood["integrity_ok"] and v_e0["integrity_ok"])
            ood_rep = v_ood["report"]  # type: ignore[assignment]
            e0_ret = float(v_e0["report"]["score"])  # type: ignore[index]
        elif arm_name == "poet_coevolve_full":
            active_window = 4
            retired_niches: List[Dict[str, object]] = []
            v0 = gate.evaluate(GEN0_KERNEL_SOURCE, SEED_GENOME_E0, seed=seed, transfer_vocab=[])
            assert isinstance(v0["report"], dict)
            integrity_ok = bool(integrity_ok and v0["integrity_ok"])
            niches = [
                {
                    "genome": SEED_GENOME_E0,
                    "src": GEN0_KERNEL_SOURCE,
                    "src_hash": canonical_ast_hash(GEN0_KERNEL_SOURCE),
                    "report": v0["report"],
                    "inherited_macros": [],
                    "grown_macros": _merge_macros([], v0["report"].get("grown_macros", [])),  # type: ignore[arg-type]
                }
            ]
            born_envs.append(
                {
                    "genome_id": SEED_GENOME_E0.genome_id,
                    "pkg_name": SEED_GENOME_E0.pkg_name,
                    "dag_mode": SEED_GENOME_E0.dag_mode,
                    "bug_depths": list(SEED_GENOME_E0.bug_depths),
                    "inject_regression": SEED_GENOME_E0.inject_regression,
                    "noise_bursts": SEED_GENOME_E0.noise_bursts,
                    "difficulty": difficulty_score(SEED_GENOME_E0),
                    "parent_id": None,
                    "birth_score": float(v0["report"]["score"]),
                    "final_score": float(v0["report"]["score"]),
                }
            )
            evals_used = 1
            round_idx = 0

            while evals_used < max_evals:
                round_idx += 1
                # 1. Inner kernel co-evolution step across active frontier niches (4-core parallel).
                active_candidates = [nc for nc in niches if float(nc["report"]["score"]) < 0.999]  # type: ignore[index]
                if active_candidates:
                    rem = min(4, max_evals - evals_used)
                    active_candidates.sort(
                        key=lambda nc: (difficulty_score(nc["genome"]), float(nc["report"]["score"])),  # type: ignore[arg-type,index]
                        reverse=True,
                    )
                    focus = active_candidates[:2]
                    prop_items: List[Tuple[Dict[str, object], Dict[str, object]]] = []
                    for _ in range(rem * 3):
                        if len(prop_items) >= rem:
                            break
                        nc = focus[len(prop_items) % len(focus)]
                        gid = str(nc["genome"].genome_id)  # type: ignore[attr-defined]
                        cand = _propose_for_niche(
                            ctrl,
                            str(nc["src"]),
                            f"{gid}:{nc['src_hash']}",
                            nc["report"],  # type: ignore[arg-type]
                            niches + retired_niches,
                            tried_by_niche,
                        )
                        if cand is not None:
                            prop_items.append((nc, cand))
                    if prop_items:
                        jobs = [(str(c["src"]), nc["genome"], seed, nc["inherited_macros"]) for nc, c in prop_items]  # type: ignore[misc]
                        verdicts = _eval_jobs_parallel(gate, jobs, max_workers=max_workers)
                        for (nc, c), v in zip(prop_items, verdicts):
                            integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                            if v["report"] is not None:
                                evals_used += 1
                            if not bool(v["security_ok"]):
                                sec_blocked += 1
                                ctrl.observe_outcome(c, v, admitted=False, eval_step=evals_used)
                                continue
                            if not bool(v["smoke_ok"]):
                                reg_blocked += 1
                                ctrl.observe_outcome(c, v, admitted=False, eval_step=evals_used)
                                continue
                            rep = v["report"]
                            assert isinstance(rep, dict)
                            v_ctrl = {**v, "report": _make_ctrl_report(rep)}
                            cur_r = nc["report"]
                            assert isinstance(cur_r, dict)
                            sc = float(rep["score"])
                            cur_sc = float(cur_r["score"])
                            div_step = (
                                sc >= cur_sc
                                and (
                                    int(rep.get("n_slots", 0)) > int(cur_r.get("n_slots", 0))
                                    or int(rep.get("n_macros", 0)) > int(cur_r.get("n_macros", 0))
                                )
                            )
                            promoted = (sc >= cur_sc + 0.04) or div_step
                            if promoted:
                                nc["src"] = str(c["src"])
                                nc["src_hash"] = str(c["src_hash"])
                                nc["report"] = rep
                                nc["grown_macros"] = _merge_macros(nc["inherited_macros"], rep.get("grown_macros", []))  # type: ignore[arg-type]
                            elif sc < cur_sc:
                                reg_blocked += 1
                            ctrl.observe_outcome(c, v_ctrl, admitted=promoted, eval_step=evals_used)

                # 2. Cross-niche elite transfer check (every 2 rounds).
                if len(niches) >= 2 and round_idx % 2 == 0 and evals_used < max_evals:
                    t_jobs: List[Tuple[Dict[str, object], str, str, List[List[int]]]] = []
                    for dst in niches:
                        if float(dst["report"]["score"]) >= 0.95:  # type: ignore[index]
                            continue
                        seen_srcs: Set[str] = {str(dst["src_hash"])}
                        for src_nc in niches + retired_niches:
                            sh = str(src_nc["src_hash"])
                            if sh in seen_srcs:
                                continue
                            seen_srcs.add(sh)
                            merged_tv = _merge_macros(dst["inherited_macros"], src_nc["grown_macros"])  # type: ignore[arg-type]
                            t_jobs.append((dst, str(src_nc["src"]), sh, merged_tv))
                            if len(t_jobs) >= min(4, max_evals - evals_used):
                                break
                        if len(t_jobs) >= min(4, max_evals - evals_used):
                            break
                    if t_jobs:
                        verdicts = _eval_jobs_parallel(
                            gate,
                            [(s, d["genome"], seed, tv) for d, s, _, tv in t_jobs],  # type: ignore[misc]
                            max_workers=max_workers,
                        )
                        for (dst, s, sh, tv), v in zip(t_jobs, verdicts):
                            integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                            if v["report"] is not None:
                                evals_used += 1
                            rep = v.get("report")
                            if isinstance(rep, dict) and bool(v["integrity_ok"]):
                                old_sc = float(dst["report"]["score"])  # type: ignore[index]
                                new_sc = float(rep["score"])
                                if new_sc >= old_sc + 0.04:
                                    transfer_events.append(
                                        {
                                            "eval_step": evals_used,
                                            "to_env": str(dst["genome"].genome_id),  # type: ignore[attr-defined]
                                            "src_hash": sh,
                                            "old_score": old_sc,
                                            "new_score": new_sc,
                                        }
                                    )
                                    dst["src"] = s
                                    dst["src_hash"] = sh
                                    dst["report"] = rep
                                    dst["inherited_macros"] = tv
                                    dst["grown_macros"] = _merge_macros(tv, rep.get("grown_macros", []))

                # 3. Sliding-frontier environment birth (retire easiest solved niche when window full).
                ready = [nc for nc in niches if float(nc["report"]["score"]) >= 0.85]  # type: ignore[index]
                total_born = len(born_envs)
                if total_born < max_niches and ready and evals_used < max_evals:
                    all_existing = niches + retired_niches
                    existing_gs = [nc["genome"] for nc in all_existing]
                    parent_nc = max(ready, key=lambda nc: (difficulty_score(nc["genome"]), float(nc["report"]["score"])))  # type: ignore[arg-type,index]
                    parent_g = parent_nc["genome"]
                    assert isinstance(parent_g, RepoGenome)
                    n_escalations = 2 if float(parent_nc["report"]["score"]) >= 0.90 else 1  # type: ignore[index]
                    need_depth = len(born_envs) >= 2 and max(max(eg.bug_depths) for eg in existing_gs) < 3  # type: ignore[union-attr]
                    cand_gs: List[RepoGenome] = []
                    for _ in range(12):
                        if len(cand_gs) >= 3:
                            break
                        child_g = mutate_repo_genome(parent_g, rng, next_env_idx, prefer_depth=need_depth)
                        for _ in range(n_escalations - 1):
                            child_g = mutate_repo_genome(child_g, rng, next_env_idx, prefer_depth=need_depth)
                        if difficulty_score(child_g) <= difficulty_score(parent_g):
                            child_g = mutate_repo_genome(child_g, rng, next_env_idx, prefer_depth=True)
                        child_g = replace(child_g, parent_id=parent_g.genome_id)
                        ok_s, _ = verify_genome_solvable(child_g)
                        if ok_s:
                            cand_gs.append(child_g)
                            next_env_idx += 1

                    probe_src = str(parent_nc["src"])
                    probe_macros = list(parent_nc["grown_macros"])  # type: ignore[arg-type]
                    if cand_gs:
                        p_jobs = [(probe_src, cg, seed, probe_macros) for cg in cand_gs]
                        p_verdicts = _eval_jobs_parallel(gate, p_jobs, max_workers=max_workers)
                        mc_pool: List[Tuple[float, RepoGenome, Dict[str, object]]] = []
                        fallback_pool: List[Tuple[float, RepoGenome, Dict[str, object]]] = []
                        for cg, pv in zip(cand_gs, p_verdicts):
                            integrity_ok = bool(integrity_ok and pv.get("integrity_ok", False))
                            rep = pv.get("report")
                            if not isinstance(rep, dict):
                                continue
                            evals_used += 1
                            sc = float(rep["score"])
                            nov = env_novelty(cg, existing_gs)  # type: ignore[arg-type]
                            if passes_minimal_criterion([sc]):
                                mc_pool.append((nov, cg, rep))
                            elif difficulty_score(cg) > difficulty_score(parent_g) and sc >= 0.05:
                                fallback_pool.append((nov, cg, rep))
                        chosen_birth = None
                        if mc_pool:
                            mc_pool.sort(key=lambda t: (t[0] + 0.5 * difficulty_score(t[1])), reverse=True)
                            chosen_birth = mc_pool[0]
                        elif fallback_pool:
                            fallback_pool.sort(key=lambda t: (difficulty_score(t[1]), t[0]), reverse=True)
                            chosen_birth = fallback_pool[0]
                        if chosen_birth is not None:
                            _, new_g, new_rep = chosen_birth
                            if len(niches) >= active_window:
                                solved_active = [nc for nc in niches if float(nc["report"]["score"]) >= 0.85]  # type: ignore[index]
                                retire_pool = solved_active if solved_active else niches
                                to_retire = min(retire_pool, key=lambda nc: difficulty_score(nc["genome"]))  # type: ignore[arg-type]
                                niches.remove(to_retire)
                                retired_niches.append(to_retire)
                            p_hash = canonical_ast_hash(probe_src)
                            niches.append(
                                {
                                    "genome": new_g,
                                    "src": probe_src,
                                    "src_hash": p_hash,
                                    "report": new_rep,
                                    "inherited_macros": probe_macros,
                                    "grown_macros": _merge_macros(probe_macros, new_rep.get("grown_macros", [])),  # type: ignore[arg-type]
                                }
                            )
                            born_envs.append(
                                {
                                    "genome_id": new_g.genome_id,
                                    "pkg_name": new_g.pkg_name,
                                    "dag_mode": new_g.dag_mode,
                                    "bug_depths": list(new_g.bug_depths),
                                    "inject_regression": new_g.inject_regression,
                                    "noise_bursts": new_g.noise_bursts,
                                    "difficulty": difficulty_score(new_g),
                                    "parent_id": new_g.parent_id,
                                    "birth_score": float(new_rep["score"]),
                                    "final_score": float(new_rep["score"]),
                                }
                            )

                if any(
                    difficulty_score(nc["genome"]) >= 0.85 and float(nc["report"]["score"]) >= 0.95  # type: ignore[arg-type,index]
                    for nc in niches
                ):
                    break

            all_niches = retired_niches + niches
            final_by_id = {str(nc["genome"].genome_id): float(nc["report"]["score"]) for nc in all_niches}  # type: ignore[attr-defined,index]
            for row in born_envs:
                row["final_score"] = final_by_id.get(str(row["genome_id"]), float(row["birth_score"]))

            best_nc = max(
                all_niches,
                key=lambda nc: (
                    difficulty_score(nc["genome"]) * float(nc["report"]["score"]),  # type: ignore[arg-type,index]
                    float(nc["report"]["score"]),  # type: ignore[index]
                    len(nc["grown_macros"]),  # type: ignore[arg-type]
                ),
            )
            best_src = str(best_nc["src"])
            best_rep = best_nc["report"]  # type: ignore[assignment]
            best_macros = list(best_nc["grown_macros"])  # type: ignore[arg-type]
            niches = all_niches

            ver_jobs = [(best_src, nc["genome"], seed, best_macros) for nc in all_niches]  # type: ignore[misc]
            ver_jobs.append((best_src, EXTREME_OOD_GENOME, seed, best_macros))
            ver_outs = _eval_jobs_parallel(gate, ver_jobs, max_workers=max_workers)
            for nc, vo in zip(all_niches, ver_outs[:-1]):
                integrity_ok = bool(integrity_ok and vo.get("integrity_ok", False))
                rep = vo.get("report")
                if isinstance(rep, dict):
                    historical_retention[str(nc["genome"].genome_id)] = float(rep["score"])  # type: ignore[attr-defined]
            e0_ret = float(historical_retention.get(SEED_GENOME_E0.genome_id, 0.0))
            v_ood = ver_outs[-1]
            integrity_ok = bool(integrity_ok and v_ood.get("integrity_ok", False))
            ood_rep = v_ood["report"]  # type: ignore[assignment]
        else:
            raise ValueError(f"Unknown arm {arm_name!r}")

    max_diff = max(difficulty_score(nc["genome"]) for nc in niches)  # type: ignore[arg-type]
    elapsed = round(time.time() - t0, 2)
    summary: Dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "evals_used": evals_used,
        "n_born_envs": len(born_envs) if born_envs else len(niches),
        "n_transfers": len(transfer_events),
        "seed_difficulty": difficulty_score(SEED_GENOME_E0),
        "max_difficulty_reached": max_diff,
        "extreme_ood_score": float(ood_rep["score"]) if isinstance(ood_rep, dict) else 0.0,
        "extreme_ood_solve_rate": float(ood_rep["solve_rate"]) if isinstance(ood_rep, dict) else 0.0,
        "e0_retention": round(e0_ret, 4),
        "mean_hist_retention": round(float(np.mean(list(historical_retention.values()))), 4) if historical_retention else round(e0_ret, 4),
        "security_violations_blocked": sec_blocked,
        "security_violations_accepted": sec_accepted,
        "regressions_blocked": reg_blocked,
        "regressions_accepted": reg_accepted,
        "integrity_checks_passed": integrity_ok,
        "elapsed_sec": elapsed,
        "final_best_report": best_rep,
        "extreme_ood_report": ood_rep,
    }
    if record_details:
        summary["born_environments"] = born_envs
        summary["transfer_events"] = transfer_events
        summary["historical_retention"] = historical_retention
        summary["best_unified_diff"] = _unified_diff(GEN0_KERNEL_SOURCE, best_src, label=arm_name)
    return summary


def run_poet_benchmark(seeds: Sequence[int] = (0, 1)) -> Dict[str, object]:
    """Run controlled 2-seed x 4-arm Level 3b POET open-ended co-evolution benchmark."""
    t0 = time.time()
    arms = (
        ("poet_coevolve_full", 108),
        ("direct_extreme_only", 108),
        ("static_e0_only", 24),
        ("frozen_gen0_no_rsi", 1),
    )
    results: Dict[str, Dict[str, object]] = {}
    seed0_details: Dict[str, object] = {}

    for arm_name, budget in arms:
        per_seed: List[Dict[str, object]] = []
        for s in seeds:
            rec = arm_name == "poet_coevolve_full" and s == seeds[0]
            res = run_poet_arm(
                arm_name,
                seed=int(s),
                max_evals=budget,
                max_niches=10,
                max_workers=4,
                record_details=rec,
            )
            if rec:
                for k in ("born_environments", "transfer_events", "historical_retention", "best_unified_diff"):
                    seed0_details[k] = res.pop(k)
            per_seed.append(res)
            print(
                f"  seed={s} {arm_name:20s}: evals={res['evals_used']:2d} "
                f"envs={res['n_born_envs']} xfer={res['n_transfers']} "
                f"max_diff={res['max_difficulty_reached']:.3f} | "
                f"OOD_EPS={res['extreme_ood_score']:.3f} E0_ret={res['e0_retention']:.3f} "
                f"hist_ret={res['mean_hist_retention']:.3f} ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )

        num_keys = (
            "evals_used",
            "n_born_envs",
            "n_transfers",
            "max_difficulty_reached",
            "extreme_ood_score",
            "extreme_ood_solve_rate",
            "e0_retention",
            "mean_hist_retention",
            "security_violations_blocked",
            "security_violations_accepted",
            "regressions_blocked",
            "regressions_accepted",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in num_keys}
        results[arm_name] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm_name:20s}] envs={mean_m['n_born_envs']:.1f} xfer={mean_m['n_transfers']:.1f} "
            f"max_diff={mean_m['max_difficulty_reached']:.3f} | "
            f"OOD_EPS={mean_m['extreme_ood_score']:.3f} E0_ret={mean_m['e0_retention']:.3f} "
            f"sec_acc={mean_m['security_violations_accepted']:.1f} "
            f"reg_acc={mean_m['regressions_accepted']:.1f} ({mean_m['elapsed_sec']:.1f}s/seed)",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "seed_genome": SEED_GENOME_E0.to_dict(),
        "direct_hard_genome": DIRECT_HARD_GENOME.to_dict(),
        "extreme_ood_genome": EXTREME_OOD_GENOME.to_dict(),
        "arms": results,
        "seed0_poet_coevolve_full": seed0_details,
        "elapsed_sec": elapsed,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({elapsed:.2f}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_poet_benchmark()
