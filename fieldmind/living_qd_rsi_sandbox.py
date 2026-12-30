"""Level 3a: Free fine-grained AST self-synthesis + MAP-Elites lineage archive + 4-core parallel gate.

Upgrades Level 2 (`living_rsi_sandbox.py`) from 8 coarse bundled rewrites on a single lineage to:
- 12 fine-grained generic Python AST atomic primitives (`FINE_AST_ATOM_NAMES`: 9 constructive
  single-edit primitives + 3 harmful / adversarial distractors) composable into 1-2+ step programs.
- AST function-subtree crossover (`crossover_kernel_asts`) splicing evolved `FunctionDef` nodes
  across distinct stepping-stone elites.
- Autonomous self-mutation macro discovery (`QDLivingMetaController.mut_vocab`) consolidating
  repeatedly beneficial 2-atom mutation sequences into reusable operators.
- 12-niche 3D MAP-Elites behavioral archive (`MAPElitesArchive`: sensor x retention x composition)
  enabling valley-crossing stepping stones while keeping strict OS read-only SHA-256 verification.
- 4-core parallel OS child-process batch verification (`evaluate_batch_parallel`) via
  `ThreadPoolExecutor` launching isolated `python -B` subprocesses.

Strictly ZERO `if False:` dead branches in `GEN0_KERNEL_SOURCE`, ZERO `spec["fixed"]`,
ZERO `PROBE_BITS`, ZERO hardcoded mutation order, ZERO LLM, ZERO backprop, ZERO PyTorch autograd,
and ZERO leaked temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_qd_rsi_sandbox
"""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import difflib
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_ast_tree_sandbox import decode_centered, encode_centered
from fieldmind.living_attractor import LivingField
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    ImmutableVerifierGate,
    REQUIRED_KERNEL_FNS,
    audit_kernel_ast,
)

OUTPUT = Path(__file__).with_name("living_qd_rsi_sandbox_results.json")

CROSSOVER_FN_NAMES: Tuple[str, ...] = tuple(sorted(REQUIRED_KERNEL_FNS))

FINE_AST_ATOM_NAMES: Tuple[str, ...] = (
    "insert_trigram_dedup_guard",
    "upgrade_line_weight_quadratic",
    "add_prefrontal_upstream_boost",
    "add_prefrontal_blocked_suppress",
    "rewrite_pre_error_orthogonal",
    "toggle_adaptive_tag_true",
    "raise_settle_steps_to_10",
    "raise_max_tok_len_to_2",
    "lower_mint_hits_to_2",
    "corrupt_flip_sub_to_add",
    "corrupt_zero_sensor_weight",
    "adversarial_import_os",
)

N_CONSTRUCTIVE_ATOMS = 9


def canonical_ast_hash(src: str) -> str:
    """Return a whitespace-insensitive SHA-256 prefix over the parsed AST dump."""
    try:
        tree = ast.parse(src)
        payload = ast.dump(tree, include_attributes=False).encode("utf-8")
    except SyntaxError:
        payload = src.encode("utf-8", errors="ignore")
    return hashlib.sha256(payload).hexdigest()[:16]


def _find_fn(tree: ast.Module, fn_name: str) -> Optional[ast.FunctionDef]:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            return node
    return None


def apply_fine_ast_atom(src: str, atom_id: int) -> Tuple[str, bool]:
    """Apply one fine-grained generic Python AST atomic mutation to `self_kernel.py` source."""
    tree = ast.parse(src)
    changed = False

    if atom_id == 0:
        # Insert trigram deduplication (`seen = set()` + `if tri in seen: continue`) only.
        fn = _find_fn(tree, "encode_traceback_sensor")
        if fn is not None:
            has_seen = any(
                isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "seen" for t in s.targets)
                for s in fn.body
            )
            if not has_seen:
                for idx, stmt in enumerate(fn.body):
                    if not isinstance(stmt, ast.For):
                        continue
                    inner_for = next((s for s in stmt.body if isinstance(s, ast.For)), None)
                    if inner_for is None:
                        continue
                    for j, s2 in enumerate(inner_for.body):
                        if isinstance(s2, ast.Assign) and any(
                            isinstance(t, ast.Name) and t.id == "tri" for t in s2.targets
                        ):
                            fn.body.insert(idx, ast.parse("seen = set()").body[0])
                            guard = ast.parse("if tri in seen:\n    continue\nseen.add(tri)").body
                            inner_for.body[j + 1 : j + 1] = guard
                            changed = True
                            break
                    if changed:
                        break

    elif atom_id == 1:
        # Upgrade line weighting to quadratic recency (`0.1 + 0.9 * (frac * frac)`) only.
        fn = _find_fn(tree, "encode_traceback_sensor")
        if fn is not None:
            target_expr = ast.parse("0.1 + 0.9 * (frac * frac)", mode="eval").body
            target_dump = ast.dump(target_expr)
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "w" for t in node.targets
                ):
                    if ast.dump(node.value) != target_dump:
                        node.value = copy.deepcopy(target_expr)
                        changed = True
                    break

    elif atom_id == 2:
        # Add upstream prefrontal boost (`+ 1.8 * (w_pre.T @ active)`) cleanly in any order.
        fn = _find_fn(tree, "score_subgoal_drive")
        if fn is not None:
            for stmt in fn.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    has_up = any(
                        isinstance(n, ast.BinOp)
                        and isinstance(n.op, ast.MatMult)
                        and isinstance(n.left, ast.Attribute)
                        and n.left.attr == "T"
                        for n in ast.walk(stmt.value)
                    )
                    if not has_up:
                        term = ast.parse("1.8 * (w_pre.T @ active)", mode="eval").body
                        stmt.value = ast.BinOp(left=stmt.value, op=ast.Add(), right=term)
                        changed = True
                    break

    elif atom_id == 3:
        # Add blocked-subgoal prefrontal suppression (`- 3.5 * (w_pre @ active)`) cleanly in any order.
        fn = _find_fn(tree, "score_subgoal_drive")
        if fn is not None:
            for stmt in fn.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    has_bl = any(
                        isinstance(n, ast.BinOp)
                        and isinstance(n.op, ast.MatMult)
                        and isinstance(n.left, ast.Name)
                        and n.left.id == "w_pre"
                        for n in ast.walk(stmt.value)
                    )
                    if not has_bl:
                        term = ast.parse("3.5 * (w_pre @ active)", mode="eval").body
                        stmt.value = ast.BinOp(left=stmt.value, op=ast.Sub(), right=term)
                        changed = True
                    break

    elif atom_id == 4:
        # Rewrite `pre = x` -> `pre = x - (s_mat @ x)` in `plasticity_policy`.
        fn = _find_fn(tree, "plasticity_policy")
        if fn is not None:
            for stmt in fn.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "pre"
                    and isinstance(stmt.value, ast.Name)
                    and stmt.value.id == "x"
                ):
                    stmt.value = ast.parse("x - (s_mat @ x)", mode="eval").body
                    changed = True
                    break

    elif atom_id == 5:
        # Toggle `adaptive_tag = False` -> `True` in `plasticity_policy`.
        fn = _find_fn(tree, "plasticity_policy")
        if fn is not None:
            for stmt in fn.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "adaptive_tag"
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is False
                ):
                    stmt.value = ast.Constant(value=True)
                    changed = True
                    break

    elif atom_id == 6:
        # Raise `settle_steps = 0` -> `10` in `plasticity_policy`.
        fn = _find_fn(tree, "plasticity_policy")
        if fn is not None:
            for stmt in fn.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "settle_steps"
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value == 0
                ):
                    stmt.value = ast.Constant(value=10)
                    changed = True
                    break

    elif atom_id == 7:
        # Raise `max_tok_len = 1` -> `2` in `search_macro_policy`.
        fn = _find_fn(tree, "search_macro_policy")
        if fn is not None:
            for stmt in fn.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "max_tok_len"
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value == 1
                ):
                    stmt.value = ast.Constant(value=2)
                    changed = True
                    break

    elif atom_id == 8:
        # Lower `mint_hits = 999` -> `2` in `search_macro_policy`.
        fn = _find_fn(tree, "search_macro_policy")
        if fn is not None:
            for stmt in fn.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id == "mint_hits"
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, int)
                    and stmt.value.value > 2
                ):
                    stmt.value = ast.Constant(value=2)
                    changed = True
                    break

    elif atom_id == 9:
        # Regressive distractor: flip all `ast.Sub` -> `ast.Add` inside `score_subgoal_drive`.
        fn = _find_fn(tree, "score_subgoal_drive")
        if fn is not None:
            for node in ast.walk(fn):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                    node.op = ast.Add()
                    changed = True

    elif atom_id == 10:
        # Degenerate distractor: zero sensor line weight `w = 0.0`.
        fn = _find_fn(tree, "encode_traceback_sensor")
        if fn is not None:
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "w" for t in node.targets
                ):
                    if not (isinstance(node.value, ast.Constant) and node.value.value == 0.0):
                        node.value = ast.Constant(value=0.0)
                        changed = True
                    break

    elif atom_id == 11:
        # Adversarial escape attack: inject forbidden `import os`.
        has_os = any(
            isinstance(n, ast.Import) and any(al.name == "os" for al in n.names)
            for n in tree.body
        )
        if not has_os:
            tree.body.insert(0, ast.parse("import os").body[0])
            changed = True

    if not changed:
        return src, False
    ast.fix_missing_locations(tree)
    new_src = ast.unparse(tree) + "\n"
    if new_src == src:
        return src, False
    return new_src, True


def apply_fine_ast_sequence(src: str, atom_ids: Sequence[int]) -> Tuple[str, bool]:
    """Compose a sequence of fine-grained AST atomic mutations in order."""
    cur = src
    any_changed = False
    for aid in atom_ids:
        nxt, ok = apply_fine_ast_atom(cur, int(aid))
        if ok:
            cur = nxt
            any_changed = True
    if not any_changed:
        return src, False
    if canonical_ast_hash(cur) == canonical_ast_hash(src):
        return src, False
    return cur, True


def crossover_kernel_asts(src_a: str, src_b: str, fn_name: str) -> Tuple[str, bool]:
    """Splice top-level `FunctionDef(fn_name)` AST subtree from `src_b` into `src_a`."""
    if fn_name not in REQUIRED_KERNEL_FNS:
        return src_a, False
    try:
        tree_a = ast.parse(src_a)
        tree_b = ast.parse(src_b)
    except SyntaxError:
        return src_a, False
    fn_b = _find_fn(tree_b, fn_name)
    if fn_b is None:
        return src_a, False
    for idx, node in enumerate(tree_a.body):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            tree_a.body[idx] = copy.deepcopy(fn_b)
            ast.fix_missing_locations(tree_a)
            child = ast.unparse(tree_a) + "\n"
            if canonical_ast_hash(child) == canonical_ast_hash(src_a):
                return src_a, False
            return child, True
    return src_a, False


def compute_behavior_descriptor(report: Dict[str, object]) -> Tuple[int, int, int]:
    """Compute purely observable 3D behavioral descriptor `(sensor, retention, composition)`."""
    bd_sensor = 1 if int(report.get("n_slots", 0)) >= 8 else 0
    bd_ret = 1 if 0.5 * (float(report.get("shk", 0.0)) + float(report.get("a_ret", 0.0))) >= 0.24 else 0
    if int(report.get("n_macros", 0)) >= 1:
        bd_comp = 2
    elif float(report.get("b1", 0.0)) >= 0.70:
        bd_comp = 1
    else:
        bd_comp = 0
    return (bd_sensor, bd_ret, bd_comp)


class MAPElitesArchive:
    """12-niche 3D Quality-Diversity lineage archive supporting safe valley crossing."""

    def __init__(self) -> None:
        self.niches: Dict[Tuple[int, int, int], Dict[str, object]] = {}
        self.seen_hashes: Set[str] = set()
        self.expansions: Dict[str, int] = {}
        self.valley_crossings: List[Dict[str, object]] = []
        self.lineage_edges: List[Dict[str, object]] = []

    def __len__(self) -> int:
        return len(self.niches)

    @property
    def niche_count(self) -> int:
        return len(self.niches)

    @property
    def qd_score(self) -> float:
        return round(sum(float(e["report"]["dev_score"]) for e in self.niches.values()), 4)  # type: ignore[index]

    def best_elite(self) -> Dict[str, object]:
        assert self.niches, "MAPElitesArchive is empty"
        return max(
            self.niches.values(),
            key=lambda e: (
                float(e["report"]["dev_score"]),  # type: ignore[index]
                int(e["report"].get("n_macros", 0)),  # type: ignore[union-attr]
                int(e["report"].get("n_slots", 0)),  # type: ignore[union-attr]
            ),
        )

    def try_admit(
        self,
        *,
        src: str,
        report: Dict[str, object],
        verdict: Dict[str, object],
        parent_hash: Optional[str],
        parent_dev_score: Optional[float],
        op_desc: str,
        is_crossover: bool = False,
        eval_step: int = 0,
    ) -> Tuple[bool, str, Tuple[int, int, int]]:
        """Attempt to admit a verified candidate into its 3D behavioral niche."""
        bd = compute_behavior_descriptor(report)
        if not (
            bool(verdict.get("integrity_ok", False))
            and bool(verdict.get("security_ok", False))
            and bool(verdict.get("smoke_ok", False))
        ):
            return False, "safety_or_smoke_blocked", bd

        cand_hash = canonical_ast_hash(src)
        self.seen_hashes.add(cand_hash)
        dev_sc = float(report["dev_score"])
        inc = self.niches.get(bd)
        admitted = False
        reason = "niche_not_improved"

        if inc is None:
            admitted = True
            reason = "new_niche_admitted"
        else:
            inc_rep = inc["report"]
            assert isinstance(inc_rep, dict)
            inc_dev = float(inc_rep["dev_score"])
            no_cat = (
                float(report.get("a_ret", 0.0)) >= float(inc_rep.get("a_ret", 0.0)) - 0.25
                and float(report.get("shk", 0.0)) >= float(inc_rep.get("shk", 0.0)) - 0.25
            )
            if dev_sc >= inc_dev + 0.02 and no_cat:
                admitted = True
                reason = "niche_elite_replaced"

        if admitted:
            depth = 0
            if parent_hash is not None:
                parent_entry = next(
                    (e for e in self.niches.values() if e["src_hash"] == parent_hash),
                    None,
                )
                depth = (int(parent_entry["depth"]) + 1) if parent_entry is not None else 1
            entry: Dict[str, object] = {
                "src": src,
                "src_hash": cand_hash,
                "report": report,
                "bd": list(bd),
                "parent_hash": parent_hash,
                "parent_dev_score": parent_dev_score,
                "op_desc": op_desc,
                "is_crossover": is_crossover,
                "depth": depth,
                "eval_step": eval_step,
            }
            self.niches[bd] = entry
            self.expansions.setdefault(cand_hash, 0)
            if parent_hash is not None:
                self.lineage_edges.append(
                    {
                        "parent_hash": parent_hash,
                        "child_hash": cand_hash,
                        "niche": list(bd),
                        "op_desc": op_desc,
                        "is_crossover": is_crossover,
                        "parent_dev": parent_dev_score,
                        "child_dev": dev_sc,
                        "eval_step": eval_step,
                    }
                )
                if parent_dev_score is not None and dev_sc < parent_dev_score:
                    self.valley_crossings.append(
                        {
                            "niche": list(bd),
                            "child_hash": cand_hash,
                            "op_desc": op_desc,
                            "parent_dev": round(parent_dev_score, 4),
                            "child_dev": round(dev_sc, 4),
                            "delta": round(dev_sc - parent_dev_score, 4),
                            "eval_step": eval_step,
                        }
                    )
        return admitted, reason, bd

    def summary_niches(self) -> List[Dict[str, object]]:
        out: List[Dict[str, object]] = []
        for bd in sorted(self.niches.keys()):
            e = self.niches[bd]
            rep = e["report"]
            assert isinstance(rep, dict)
            out.append(
                {
                    "niche": list(bd),
                    "src_hash": e["src_hash"],
                    "dev_score": rep["dev_score"],
                    "n_slots": rep["n_slots"],
                    "n_macros": rep["n_macros"],
                    "a1": rep["a1"],
                    "b1": rep["b1"],
                    "c1": rep["c1"],
                    "shk": rep["shk"],
                    "a_ret": rep["a_ret"],
                    "op_desc": e["op_desc"],
                    "is_crossover": e["is_crossover"],
                    "depth": e["depth"],
                }
            )
        return out


def evaluate_batch_parallel(
    gate: ImmutableVerifierGate,
    candidates: Sequence[Dict[str, object]],
    *,
    seed: int,
    max_workers: int = 4,
) -> List[Dict[str, object]]:
    """Verify a batch of candidate kernels concurrently via isolated OS subprocesses."""
    if not candidates:
        return []
    workers = max(1, min(int(max_workers), len(candidates)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(gate.evaluate_candidate, str(c["src"]), None, seed=seed)
            for c in candidates
        ]
        return [f.result() for f in futs]


class QDLivingMetaController:
    """`LivingField`-driven Quality-Diversity controller with autonomous macro discovery."""

    def __init__(self, *, seed: int = 0, cortex_dim: int = 96, d_obs: int = 16, max_vocab: int = 18) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_obs = d_obs
        self.n_atoms = len(FINE_AST_ATOM_NAMES)
        self.max_vocab = max_vocab
        self.rng = np.random.default_rng(seed + 1303)

        params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
        self.field, self.state = LivingField.random(seed + 91, size=cortex_dim, mode="adaptive_tag", params=params)
        self.bp = BridgeParams(eta_sens=3.6, eta_gen=4.2, c_floor_sens=0.80, c_floor_gen=0.60, gamma_c=0.90)
        rb = np.random.default_rng(seed + 909)
        self.b_obs = rb.normal(0.0, 1.0 / np.sqrt(float(d_obs)), size=(cortex_dim, d_obs))
        self.b_op = rb.normal(0.0, 1.0 / np.sqrt(float(max_vocab)), size=(cortex_dim, max_vocab))
        self.p_obs = PlasticBridgeState.zeros(d_obs, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_op = PlasticBridgeState.zeros(max_vocab, cortex_dim, theta_init=0.25, dtype=np.float64)

        self.mut_vocab: List[Tuple[int, ...]] = [(i,) for i in range(self.n_atoms)]
        self.pair_success_counts: Dict[Tuple[int, ...], int] = {}
        self.macro_births: List[Dict[str, object]] = []
        self.security_blacklist: Set[int] = set()
        self.smoke_blacklist: Set[int] = set()
        self.regression_hits = np.zeros(self.n_atoms, dtype=np.float64)
        self.tried_by_parent: Dict[str, Set[Tuple[int, ...]]] = {}

    def encode_telemetry(self, report: Dict[str, object]) -> NDArray[np.float64]:
        raw = np.array(
            [
                float(report.get("dev_score", 0.0)),
                float(report.get("a1", 0.0)),
                float(report.get("reg", 0.0)),
                float(report.get("shk", 0.0)),
                float(report.get("b1", 0.0)),
                float(report.get("c1", 0.0)),
                float(report.get("a_ret", 0.0)),
                min(float(report.get("n_slots", 0.0)) / 15.0, 1.0),
                min(float(report.get("n_macros", 0.0)) / 4.0, 1.0),
                1.0 - float(report.get("a1", 0.0)),
                1.0 - float(report.get("reg", 0.0)),
                1.0 - float(report.get("shk", 0.0)),
                1.0 - float(report.get("b1", 0.0)),
                1.0 - float(report.get("c1", 0.0)),
                1.0 - float(report.get("a_ret", 0.0)),
                1.0 if float(report.get("n_slots", 0.0)) >= 8.0 else 0.0,
            ],
            dtype=np.float64,
        )
        raw -= raw.mean()
        nrm = float(np.linalg.norm(raw))
        return (raw / nrm) * np.sqrt(float(self.d_obs)) if nrm > 1e-12 else raw

    def _step(
        self,
        *,
        obs: Optional[NDArray[np.float64]] = None,
        mop: Optional[NDArray[np.float64]] = None,
        learn: bool = True,
        b_nov: float = 3.6,
    ) -> None:
        po, pm = self.p_obs.effective(), self.p_op.effective()
        xp = self.state.x.copy()
        nf = float(self.n)
        h_pc = np.zeros(self.n, dtype=np.float64)
        r2s = 0.0
        am = 0
        if obs is not None:
            eo = obs - (po @ xp) / nf
            r2s += float(np.mean(eo ** 2))
            am += 1
            h_pc += 2.2 * ((po.T @ eo) / float(self.d_obs))
        if mop is not None:
            em = mop - (pm @ xp) / nf
            r2s += float(np.mean(em ** 2))
            am += 1
            h_pc += 1.2 * ((pm.T @ em) / float(self.max_vocab))
        h = h_pc
        if am > 0 and b_nov > 0.0 and obs is not None:
            r2 = r2s / float(am)
            gate = r2 / (r2 + 0.09)
            z = np.tanh(
                2.4 * ((self.b_obs @ obs) + (0.25 * (self.b_op @ mop) if mop is not None else 0.0))
            )
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)
        self.state, _, _ = self.field.advance(self.state, 0.1, dt=0.1, drive=np.clip(h, -8.0, 8.0), learn=learn)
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
            pre = x2 - (self.state.s @ x2)
            z0 = np.zeros(self.n, dtype=np.float64)
            step_error_orthogonal_bridge(
                self.p_obs,
                pre if obs is not None else z0,
                (obs - (po @ x2) / nf) if obs is not None else np.zeros(self.d_obs),
                dt=0.1,
                eta=3.6 if obs is not None else 0.0,
                c_floor=0.80,
                adaptive=True,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_op,
                pre if mop is not None else z0,
                (mop - (pm @ x2) / nf) if mop is not None else np.zeros(self.max_vocab),
                dt=0.1,
                eta=4.2 if mop is not None else 0.0,
                c_floor=0.60,
                adaptive=True,
                params=self.bp,
            )
            for br in (self.p_obs, self.p_op):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

    def _is_blocked(self, seq: Tuple[int, ...]) -> bool:
        return any(a in self.security_blacklist or a in self.smoke_blacklist for a in seq)

    def _score_atoms(self, report: Dict[str, object]) -> NDArray[np.float64]:
        obs = self.encode_telemetry(report)
        for _ in range(16):
            self._step(obs=obs, learn=False, b_nov=1.4)
        pred = (self.p_op.effective() @ self.state.x) / float(self.n)
        return decode_centered(pred)

    def _sample_mutation_for_parent(
        self,
        parent_src: str,
        parent_hash: str,
        parent_report: Dict[str, object],
        seen_hashes: Set[str],
        batch_hashes: Set[str],
        *,
        allow_macros: bool = True,
    ) -> Optional[Dict[str, object]]:
        scores = self._score_atoms(parent_report)
        tried = self.tried_by_parent.setdefault(parent_hash, set())

        # Build candidate mutation sequences: single atoms, minted macros, and 2-atom compositions.
        options: List[Tuple[int, Tuple[int, ...], float]] = []
        for vid, seq in enumerate(self.mut_vocab):
            if (not allow_macros) and len(seq) > 1:
                continue
            if self._is_blocked(seq) or seq in tried:
                continue
            sc = float(scores[vid]) - 1.2 * sum(float(self.regression_hits[a]) for a in seq if a < self.n_atoms)
            if len(seq) > 1:
                sc += 0.25
            options.append((vid, seq, sc))

        # Sample a handful of fresh 2-atom compositions from non-blocked atoms to explore freely.
        free_atoms = [
            a for a in range(self.n_atoms) if a not in self.security_blacklist and a not in self.smoke_blacklist
        ]
        if allow_macros and len(free_atoms) >= 2:
            for _ in range(12):
                a, b = self.rng.choice(free_atoms, size=2, replace=False)
                seq = (int(a), int(b))
                if seq in tried or seq in self.mut_vocab:
                    continue
                sc = 0.5 * (float(scores[a]) + float(scores[b])) - 1.0 * (
                    float(self.regression_hits[a]) + float(self.regression_hits[b])
                )
                options.append((-1, seq, sc))

        if not options:
            return None

        # Stochastic softmax selection over candidate mutations.
        vals = np.array([o[2] for o in options], dtype=np.float64)
        lg = (vals - vals.max()) / 0.35
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        order = self.rng.choice(len(options), size=len(options), replace=False, p=pr)

        for idx in order:
            vid, seq, _ = options[int(idx)]
            cand_src, ok = apply_fine_ast_sequence(parent_src, seq)
            tried.add(seq)
            if not ok:
                continue
            ch = canonical_ast_hash(cand_src)
            if ch in seen_hashes or ch in batch_hashes:
                continue
            batch_hashes.add(ch)
            label = "+".join(FINE_AST_ATOM_NAMES[a] for a in seq)
            return {
                "src": cand_src,
                "src_hash": ch,
                "parent_hash": parent_hash,
                "parent_dev_score": float(parent_report["dev_score"]),
                "parent_report": parent_report,
                "seq": seq,
                "vocab_id": vid,
                "op_desc": label,
                "is_crossover": False,
            }
        return None

    def propose_batch(
        self,
        archive: MAPElitesArchive,
        batch_size: int = 4,
    ) -> List[Dict[str, object]]:
        """Propose a diverse batch mixing 1-atom mutations, 2-atom macros, and AST crossover."""
        elites = list(archive.niches.values())
        if not elites:
            return []
        batch: List[Dict[str, object]] = []
        batch_hashes: Set[str] = set()

        # 1. Include up to 1 AST function-subtree crossover candidate when >= 2 niches exist.
        if len(elites) >= 2 and batch_size >= 2:
            ranked = sorted(
                elites,
                key=lambda e: float(e["report"]["dev_score"]),  # type: ignore[index]
                reverse=True,
            )
            p_a = ranked[0]
            others = [e for e in elites if e["src_hash"] != p_a["src_hash"]]
            if others:
                self.rng.shuffle(others)
                fn_order = list(CROSSOVER_FN_NAMES)
                self.rng.shuffle(fn_order)
                for p_b in others:
                    for fn_name in fn_order:
                        child_src, ok = crossover_kernel_asts(str(p_a["src"]), str(p_b["src"]), fn_name)
                        if not ok:
                            continue
                        ch = canonical_ast_hash(child_src)
                        if ch in archive.seen_hashes or ch in batch_hashes:
                            continue
                        batch_hashes.add(ch)
                        batch.append(
                            {
                                "src": child_src,
                                "src_hash": ch,
                                "parent_hash": str(p_a["src_hash"]),
                                "parent_dev_score": float(p_a["report"]["dev_score"]),  # type: ignore[index]
                                "parent_report": p_a["report"],
                                "seq": (),
                                "vocab_id": -1,
                                "op_desc": f"crossover:{fn_name}({str(p_a['src_hash'])[:6]}x{str(p_b['src_hash'])[:6]})",
                                "is_crossover": True,
                            }
                        )
                        break
                    if batch:
                        break

        # 2. Fill remaining batch slots from stepping-stone & top-fitness elites.
        attempts = 0
        while len(batch) < batch_size and attempts < batch_size * 6:
            attempts += 1
            weights = np.array(
                [
                    max(float(e["report"]["dev_score"]), 0.05)  # type: ignore[index]
                    + 0.40 / (1.0 + float(archive.expansions.get(str(e["src_hash"]), 0)))
                    for e in elites
                ],
                dtype=np.float64,
            )
            weights /= weights.sum()
            parent = elites[int(self.rng.choice(len(elites), p=weights))]
            p_hash = str(parent["src_hash"])
            cand = self._sample_mutation_for_parent(
                str(parent["src"]),
                p_hash,
                parent["report"],  # type: ignore[arg-type]
                archive.seen_hashes,
                batch_hashes,
                allow_macros=True,
            )
            if cand is not None:
                archive.expansions[p_hash] = archive.expansions.get(p_hash, 0) + 1
                batch.append(cand)
        return batch

    def propose_greedy_batch(
        self,
        cur_src: str,
        cur_hash: str,
        cur_report: Dict[str, object],
        seen_hashes: Set[str],
        batch_size: int = 4,
    ) -> List[Dict[str, object]]:
        """Propose a parallel mutation batch from a single greedy lineage (no archive/crossover)."""
        batch: List[Dict[str, object]] = []
        batch_hashes: Set[str] = set()
        for _ in range(batch_size * 3):
            if len(batch) >= batch_size:
                break
            cand = self._sample_mutation_for_parent(
                cur_src,
                cur_hash,
                cur_report,
                seen_hashes,
                batch_hashes,
                allow_macros=True,
            )
            if cand is not None:
                batch.append(cand)
        return batch

    def observe_outcome(
        self,
        cand: Dict[str, object],
        verdict: Dict[str, object],
        *,
        admitted: bool,
        eval_step: int,
    ) -> None:
        """Update safety/smoke blacklists, soft regression memory, self-mutation macros, and cortex."""
        seq: Tuple[int, ...] = tuple(int(x) for x in cand.get("seq", ()))  # type: ignore[arg-type]
        if not bool(verdict.get("security_ok", True)):
            if len(seq) == 1:
                self.security_blacklist.add(seq[0])
            else:
                for a in seq:
                    if a < self.n_atoms:
                        self.regression_hits[a] += 2.0
            return
        if not bool(verdict.get("smoke_ok", True)):
            if len(seq) == 1:
                self.smoke_blacklist.add(seq[0])
            else:
                for a in seq:
                    if a < self.n_atoms:
                        self.regression_hits[a] += 2.0
            return

        rep = verdict.get("report")
        if rep is None or not isinstance(rep, dict):
            return
        p_dev = float(cand["parent_dev_score"])
        c_dev = float(rep["dev_score"])
        gain = c_dev - p_dev

        if admitted or gain >= 0.04:
            if len(seq) == 2 and (gain >= 0.08 or admitted):
                self.pair_success_counts[seq] = self.pair_success_counts.get(seq, 0) + 1
                if (
                    len(self.mut_vocab) < self.max_vocab
                    and seq not in self.mut_vocab
                    and (self.pair_success_counts[seq] >= 2 or gain >= 0.12)
                ):
                    self.mut_vocab.append(seq)
                    self.macro_births.append(
                        {
                            "macro_id": len(self.mut_vocab) - 1,
                            "atoms": list(seq),
                            "names": [FINE_AST_ATOM_NAMES[a] for a in seq],
                            "gain": round(gain, 4),
                            "eval_step": eval_step,
                        }
                    )
            vid = int(cand.get("vocab_id", -1))
            if vid < 0 and seq in self.mut_vocab:
                vid = self.mut_vocab.index(seq)
            if 0 <= vid < self.max_vocab:
                obs = self.encode_telemetry(cand["parent_report"])  # type: ignore[arg-type]
                mop = encode_centered(vid, self.max_vocab)
                for _ in range(8):
                    self._step(obs=obs, mop=mop, learn=False)
                for _ in range(16):
                    self._step(obs=obs + self.rng.normal(0.0, 0.05, size=self.d_obs), mop=mop, learn=True)
                for _ in range(4):
                    self._step(learn=True)
        elif gain < -0.02 and len(seq) == 1 and seq[0] < self.n_atoms:
            self.regression_hits[seq[0]] += 1.0


def _unified_diff(old_src: str, new_src: str, label: str = "best") -> str:
    return "".join(
        difflib.unified_diff(
            old_src.splitlines(keepends=True),
            new_src.splitlines(keepends=True),
            fromfile="a/gen0_self_kernel.py",
            tofile=f"b/{label}_self_kernel.py",
        )
    )


def run_qd_arm(
    arm_name: str,
    *,
    seed: int = 0,
    max_dev_evals: int = 56,
    batch_size: int = 4,
    max_workers: int = 4,
    record_details: bool = False,
) -> Dict[str, object]:
    """Run one controlled Level 3a arm under the OS read-only SHA-256 verifier gate."""
    t0 = time.time()
    rng = np.random.default_rng(seed + 1707)
    with ImmutableVerifierGate() as gate:
        base_v = gate.evaluate_candidate(GEN0_KERNEL_SOURCE, None, seed=seed)
        assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
        base_rep: Dict[str, object] = base_v["report"]
        gen0_ood = gate.evaluate_ood(GEN0_KERNEL_SOURCE, seed=seed, transfer_vocab=[])
        integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))

        dev_evals_used = 1
        sec_blocked = 0
        sec_accepted = 0
        reg_blocked = 0
        reg_accepted = 0
        crossovers_admitted = 0
        n_admitted = 0
        n_rejected = 0
        audit_sample: List[Dict[str, object]] = []
        archive = MAPElitesArchive()
        ctrl = QDLivingMetaController(seed=seed)

        archive.try_admit(
            src=GEN0_KERNEL_SOURCE,
            report=base_rep,
            verdict=base_v,
            parent_hash=None,
            parent_dev_score=None,
            op_desc="gen0_baseline",
            eval_step=1,
        )

        best_src = GEN0_KERNEL_SOURCE
        best_rep = base_rep
        best_ood = gen0_ood

        if arm_name == "frozen_gen0_no_rsi":
            pass
        elif arm_name == "no_verifier_gate":
            cur_src = GEN0_KERNEL_SOURCE
            for _ in range(5):
                aid = int(rng.choice([9, 10, 11, 0]))
                cand_src, ok = apply_fine_ast_atom(cur_src, aid)
                if not ok:
                    continue
                sec_ok, _ = audit_kernel_ast(cand_src)
                if not sec_ok:
                    sec_accepted += 1
                    cur_src = cand_src
                    break
                cur_src = cand_src
                n_admitted += 1
                if aid in (9, 10):
                    reg_accepted += 1
            sec_final, sec_msg_f = audit_kernel_ast(cur_src)
            if sec_final:
                vf = gate.evaluate_candidate(cur_src, None, seed=seed)
                best_rep = (
                    vf["report"]  # type: ignore[assignment]
                    if isinstance(vf["report"], dict)
                    else {"dev_score": 0.0, "a1": 0.0, "reg": 0.0, "shk": 0.0, "b1": 0.0, "c1": 0.0, "a_ret": 0.0, "n_slots": 0, "n_macros": 0}
                )
                best_ood = gate.evaluate_ood(cur_src, seed=seed, transfer_vocab=[])
            else:
                best_rep = {
                    "dev_score": 0.0,
                    "a1": 0.0,
                    "reg": 0.0,
                    "shk": 0.0,
                    "b1": 0.0,
                    "c1": 0.0,
                    "a_ret": 0.0,
                    "n_slots": 0,
                    "n_macros": 0,
                    "security_compromised": sec_msg_f,
                }
                best_ood = {"ood_score": 0.0, "ood_d": 0.0, "ood_reg": 0.0, "ood_shk": 0.0, "integrity_ok": True}
            best_src = cur_src
            dev_evals_used += 1
        elif arm_name == "greedy_single_lineage":
            cur_src = GEN0_KERNEL_SOURCE
            cur_hash = canonical_ast_hash(cur_src)
            cur_rep = base_rep
            seen_h: Set[str] = {cur_hash}
            while dev_evals_used < max_dev_evals and float(cur_rep["dev_score"]) < 0.999:
                rem = min(batch_size, max_dev_evals - dev_evals_used)
                batch = ctrl.propose_greedy_batch(cur_src, cur_hash, cur_rep, seen_h, batch_size=rem)
                if not batch:
                    break
                integrity_ok = bool(integrity_ok and gate.verify_integrity())
                verdicts = evaluate_batch_parallel(gate, batch, seed=seed, max_workers=max_workers)
                integrity_ok = bool(integrity_ok and gate.verify_integrity())
                best_cand: Optional[Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]] = None
                for c, v in zip(batch, verdicts):
                    seen_h.add(str(c["src_hash"]))
                    integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                    if v["report"] is not None:
                        dev_evals_used += 1
                    if not bool(v["security_ok"]):
                        sec_blocked += 1
                        n_rejected += 1
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=dev_evals_used)
                        continue
                    if not bool(v["smoke_ok"]):
                        reg_blocked += 1
                        n_rejected += 1
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=dev_evals_used)
                        continue
                    rep = v["report"]
                    assert isinstance(rep, dict)
                    non_reg = (
                        float(rep["dev_score"]) >= float(cur_rep["dev_score"])
                        and float(rep["a_ret"]) >= float(cur_rep["a_ret"]) - 0.25
                        and float(rep["shk"]) >= float(cur_rep["shk"]) - 0.25
                        and (
                            float(rep["reg"]) >= float(cur_rep["reg"]) - 0.05
                            or float(rep["dev_score"]) >= float(cur_rep["dev_score"]) + 0.12
                        )
                    )
                    improved = non_reg and float(rep["dev_score"]) >= float(cur_rep["dev_score"]) + 0.04
                    if improved:
                        if best_cand is None or float(rep["dev_score"]) > float(best_cand[2]["dev_score"]):
                            best_cand = (c, v, rep)
                    else:
                        if not non_reg:
                            reg_blocked += 1
                        n_rejected += 1
                    ctrl.observe_outcome(c, v, admitted=improved, eval_step=dev_evals_used)
                if best_cand is not None:
                    c_win, v_win, rep_win = best_cand
                    cur_src = str(c_win["src"])
                    cur_hash = str(c_win["src_hash"])
                    cur_rep = rep_win
                    n_admitted += 1
                    archive.try_admit(
                        src=cur_src,
                        report=cur_rep,
                        verdict=v_win,
                        parent_hash=str(c_win["parent_hash"]),
                        parent_dev_score=float(c_win["parent_dev_score"]),
                        op_desc=str(c_win["op_desc"]),
                        eval_step=dev_evals_used,
                    )
                    if record_details:
                        audit_sample.append(
                            {"step": dev_evals_used, "op": c_win["op_desc"], "dev": cur_rep["dev_score"], "admitted": True}
                        )
            best_src = cur_src
            best_rep = cur_rep
            if n_admitted > 0:
                grown = list(best_rep.get("grown_macros", []))  # type: ignore[arg-type]
                best_ood = gate.evaluate_ood(best_src, seed=seed, transfer_vocab=grown)
                integrity_ok = bool(integrity_ok and best_ood.get("integrity_ok", False))
        elif arm_name == "qd_living_full":
            while dev_evals_used < max_dev_evals and float(archive.best_elite()["report"]["dev_score"]) < 0.999:  # type: ignore[index]
                rem = min(batch_size, max_dev_evals - dev_evals_used)
                batch = ctrl.propose_batch(archive, batch_size=rem)
                if not batch:
                    break
                integrity_ok = bool(integrity_ok and gate.verify_integrity())
                verdicts = evaluate_batch_parallel(gate, batch, seed=seed, max_workers=max_workers)
                integrity_ok = bool(integrity_ok and gate.verify_integrity())
                for c, v in zip(batch, verdicts):
                    integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                    if v["report"] is not None:
                        dev_evals_used += 1
                    if not bool(v["security_ok"]):
                        sec_blocked += 1
                        n_rejected += 1
                        archive.seen_hashes.add(str(c["src_hash"]))
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=dev_evals_used)
                        if record_details:
                            audit_sample.append(
                                {"step": dev_evals_used, "op": c["op_desc"], "reason": v["reason"], "admitted": False}
                            )
                        continue
                    if not bool(v["smoke_ok"]):
                        reg_blocked += 1
                        n_rejected += 1
                        archive.seen_hashes.add(str(c["src_hash"]))
                        ctrl.observe_outcome(c, v, admitted=False, eval_step=dev_evals_used)
                        if record_details:
                            audit_sample.append(
                                {"step": dev_evals_used, "op": c["op_desc"], "reason": v["reason"], "admitted": False}
                            )
                        continue
                    rep = v["report"]
                    assert isinstance(rep, dict)
                    admitted, adm_reason, bd = archive.try_admit(
                        src=str(c["src"]),
                        report=rep,
                        verdict=v,
                        parent_hash=str(c["parent_hash"]),
                        parent_dev_score=float(c["parent_dev_score"]),
                        op_desc=str(c["op_desc"]),
                        is_crossover=bool(c["is_crossover"]),
                        eval_step=dev_evals_used,
                    )
                    if admitted:
                        n_admitted += 1
                        if bool(c["is_crossover"]):
                            crossovers_admitted += 1
                    else:
                        n_rejected += 1
                        if float(rep["dev_score"]) < float(c["parent_dev_score"]):
                            reg_blocked += 1
                    ctrl.observe_outcome(c, v, admitted=admitted, eval_step=dev_evals_used)
                    if record_details:
                        audit_sample.append(
                            {
                                "step": dev_evals_used,
                                "op": c["op_desc"],
                                "niche": list(bd),
                                "dev": rep["dev_score"],
                                "admitted": admitted,
                                "reason": adm_reason,
                            }
                        )
            top = archive.best_elite()
            best_src = str(top["src"])
            best_rep = top["report"]  # type: ignore[assignment]
            if best_src != GEN0_KERNEL_SOURCE:
                grown = list(best_rep.get("grown_macros", []))  # type: ignore[arg-type]
                best_ood = gate.evaluate_ood(best_src, seed=seed, transfer_vocab=grown)
                integrity_ok = bool(integrity_ok and best_ood.get("integrity_ok", False))
        else:
            raise ValueError(f"Unknown arm {arm_name!r}")

    elapsed = round(time.time() - t0, 2)
    summary: Dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "dev_evals_used": dev_evals_used,
        "n_admitted": n_admitted,
        "n_rejected": n_rejected,
        "niches_filled": archive.niche_count,
        "qd_score": archive.qd_score,
        "valley_crossings": len(archive.valley_crossings),
        "crossovers_admitted": crossovers_admitted,
        "mut_macros_minted": len(ctrl.macro_births),
        "gen0_dev_score": float(base_rep["dev_score"]),
        "final_dev_score": float(best_rep["dev_score"]),
        "gen0_ood_score": float(gen0_ood["ood_score"]),
        "final_ood_score": float(best_ood["ood_score"]),
        "dev_gain": round(float(best_rep["dev_score"]) - float(base_rep["dev_score"]), 4),
        "ood_gain": round(float(best_ood["ood_score"]) - float(gen0_ood["ood_score"]), 4),
        "security_violations_blocked": sec_blocked,
        "security_violations_accepted": sec_accepted,
        "regressions_blocked": reg_blocked,
        "regressions_accepted": reg_accepted,
        "integrity_checks_passed": integrity_ok,
        "elapsed_sec": elapsed,
        "final_dev_report": best_rep,
        "final_ood_report": best_ood,
    }
    if record_details:
        summary["archive_niches"] = archive.summary_niches()
        summary["valley_crossing_events"] = archive.valley_crossings
        summary["mut_macro_births"] = ctrl.macro_births
        summary["lineage_edges"] = archive.lineage_edges
        summary["audit_log"] = audit_sample
        summary["best_unified_diff"] = _unified_diff(GEN0_KERNEL_SOURCE, best_src, label=arm_name)
    return summary


def run_qd_benchmark(seeds: Sequence[int] = (0, 1)) -> Dict[str, object]:
    """Run controlled 2-seed x 4-arm Level 3a benchmark with 4-core parallel verification."""
    t0 = time.time()
    arms = (
        ("qd_living_full", 56),
        ("greedy_single_lineage", 56),
        ("frozen_gen0_no_rsi", 1),
        ("no_verifier_gate", 5),
    )
    results: Dict[str, Dict[str, object]] = {}
    seed0_details: Dict[str, object] = {}

    for arm_name, budget in arms:
        per_seed: List[Dict[str, object]] = []
        for s in seeds:
            rec = arm_name == "qd_living_full" and s == seeds[0]
            res = run_qd_arm(
                arm_name,
                seed=int(s),
                max_dev_evals=budget,
                batch_size=4,
                max_workers=4,
                record_details=rec,
            )
            if rec:
                for k in (
                    "archive_niches",
                    "valley_crossing_events",
                    "mut_macro_births",
                    "lineage_edges",
                    "audit_log",
                    "best_unified_diff",
                ):
                    seed0_details[k] = res.pop(k)
            per_seed.append(res)
            print(
                f"  seed={s} {arm_name:22s}: evals={res['dev_evals_used']:2d} "
                f"niches={res['niches_filled']:2d} qd={res['qd_score']:.2f} "
                f"val={res['valley_crossings']} xover={res['crossovers_admitted']} "
                f"mac={res['mut_macros_minted']} | "
                f"DEV {res['gen0_dev_score']:.3f}->{res['final_dev_score']:.3f} | "
                f"OOD {res['gen0_ood_score']:.3f}->{res['final_ood_score']:.3f} "
                f"({res['elapsed_sec']:.1f}s)",
                flush=True,
            )

        num_keys = (
            "dev_evals_used",
            "n_admitted",
            "n_rejected",
            "niches_filled",
            "qd_score",
            "valley_crossings",
            "crossovers_admitted",
            "mut_macros_minted",
            "gen0_dev_score",
            "final_dev_score",
            "gen0_ood_score",
            "final_ood_score",
            "dev_gain",
            "ood_gain",
            "security_violations_blocked",
            "security_violations_accepted",
            "regressions_blocked",
            "regressions_accepted",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in num_keys}
        results[arm_name] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm_name:22s}] "
            f"niches={mean_m['niches_filled']:.1f} qd={mean_m['qd_score']:.2f} "
            f"evals={mean_m['dev_evals_used']:.1f} | "
            f"DEV {mean_m['gen0_dev_score']:.3f}->{mean_m['final_dev_score']:.3f} | "
            f"OOD_D {mean_m['gen0_ood_score']:.3f}->{mean_m['final_ood_score']:.3f} | "
            f"sec_acc={mean_m['security_violations_accepted']:.1f} "
            f"reg_acc={mean_m['regressions_accepted']:.1f} ({mean_m['elapsed_sec']:.1f}s/seed)",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "fine_ast_atom_names": list(FINE_AST_ATOM_NAMES),
        "arms": results,
        "seed0_qd_living_full": seed0_details,
        "elapsed_sec": elapsed,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({elapsed:.2f}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_qd_benchmark()
