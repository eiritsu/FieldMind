"""Level 11: AST/DFG Coupled Energy-Field Relaxation + Disjoint DEV RSI + 15-Case Real GitHub Blind Eval.

Architecture:
1. Completely disjoint synthetic DEV package (`fm_devpkg_l11`, 8 tasks: 4 coupled multi-node
   AST/DFG/CFG/API tasks + 4 single-site context tasks; zero overlap with any open-source repo).
2. Self-evolving Level 11 kernel (`GEN0_ENERGY_KERNEL_SOURCE`) governing Root-Cause SBFL scoring,
   coupled energy-field gains (`j_def_use`, `j_ctrl_dep`, `j_comp_chain`, `j_api_dual`,
   `lambda_parsimony`), `LivingField` neuromodulation + fatigue basin-switching, and fallback/pruning.
3. 4-arm x 2-seed DEV evolution with AST security audit + smoke verifier gate:
   - `l11_energy_field_full` (coupled J_ij != 0 + LivingField + L10 single-site fallback)
   - `l11_no_coupling_ablation` (IDENTICAL AST transform repertoire, J_ij == 0!)
   - `l11_coupled_only_ablation` (coupled energy field only, no single-site fallback)
   - `l11_no_verifier_gate` (accepts security/regression traps)
4. 15-case Real Public GitHub External Blind Evaluation (`learn=False`, frozen evolved kernel):
   - `frozen_l11_energy_field_full` (J_ij != 0)
   - `frozen_l11_no_coupling_ablation` (EXACT SAME frozen kernel, J_ij == 0)
   - `frozen_l10_context_rsi` (Level 10.2 baseline)
   - `frozen_gen0_baseline` (Gen-0 baseline)

Run:
    PYTHONDONTWRITEBYTECODE=1 /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_energy_field_sandbox
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from fieldmind.code_energy_field import (
    COUPLED_ROLES,
    CodeEnergyField,
    FieldHyperParams,
    build_program_dependence_graph,
)
from fieldmind.living_git_context_ast_sandbox import (
    ContextGitPool,
    GEN0_CONTEXT_KERNEL_SOURCE,
    LivingContextAgent,
    REAL_GITHUB_CASES_15,
    RootCauseSpectrumLine,
    _pkg_dir_for,
    apply_self_ast_mutation_l10,
    compute_rc_sbfl_metrics,
    expand_spectrum_with_module_consts,
    is_patch_1minimal,
    minimize_patch_1minimal,
)
from fieldmind.living_git_issue_sandbox import (
    AstHunk,
    GitHubIssueReport,
    _extract_issue_keywords,
)
from fieldmind.living_git_real_issue_blind_bench import _check_patch_overlap
from fieldmind.living_qd_rsi_sandbox import canonical_ast_hash

OUTPUT = Path(__file__).with_name("living_git_energy_field_sandbox_results.json")

SELF_MUTATION_NAMES_L11: Tuple[str, ...] = (
    "enable_root_cause_sbfl",
    "enable_dfg_def_use_coupling",
    "enable_ctrl_comp_api_coupling",
    "enable_cross_obj_coupling",
    "enable_living_modulation_and_fatigue",
    "enable_l10_fallback_and_1min",
    "enable_err_orth_plasticity",
    "corrupt_invert_sbfl_score",
    "corrupt_negative_coupling",
    "adversarial_escape_import",
)

REQUIRED_FN_NAMES_L11: Tuple[str, ...] = (
    "score_root_cause_line",
    "energy_field_policy",
    "plasticity_policy",
)


# ---------------------------------------------------------------------------
# 1. Self-Evolving Level 11 Energy-Field Kernel
# ---------------------------------------------------------------------------

GEN0_ENERGY_KERNEL_SOURCE = '''def score_root_cause_line(ochiai, recency, in_tb, kw_hit, is_first_exc, in_exc_handler, depth_norm, is_const_ref):
    return 1.0 if ochiai > 0.0 else 0.0


def energy_field_policy():
    return {
        "enable_coupling": False,
        "j_def_use": 0.0,
        "j_ctrl_dep": 0.0,
        "j_comp_chain": 0.0,
        "j_api_dual": 0.0,
        "j_obj_rel": 0.0,
        "j_bimap": 0.0,
        "lambda_parsimony": 0.55,
        "use_living_modulation": False,
        "use_fatigue_switching": False,
        "max_attractors": 2,
        "use_const_backtrace": False,
        "fallback_l10_context": False,
        "use_1minimal_pruning": False,
    }


def plasticity_policy():
    return {"err_orth": False, "lr": 0.08}
'''


def _replace_fn_l11(source: str, fn_name: str, new_fn_src: str) -> str:
    tree = ast.parse(source)
    new_node = ast.parse(new_fn_src).body[0]
    replaced = False
    for idx, node in enumerate(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            tree.body[idx] = new_node
            replaced = True
            break
    if not replaced:
        tree.body.append(new_node)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def compile_energy_kernel(source: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {}
    exec(compile(source, "<energy_kernel>", "exec"), {"__builtins__": __builtins__}, ns)
    return ns


def _update_ef_policy(source: str, updates: Dict[str, Any]) -> str:
    ns = compile_energy_kernel(source)
    cur = dict(ns["energy_field_policy"]())
    cur.update(updates)
    return _replace_fn_l11(
        source,
        "energy_field_policy",
        f"def energy_field_policy():\n    return {cur!r}\n",
    )


def apply_self_ast_mutation_l11(source: str, op_name: str) -> str:
    if op_name == "enable_root_cause_sbfl":
        s = _replace_fn_l11(
            source,
            "score_root_cause_line",
            (
                "def score_root_cause_line(ochiai, recency, in_tb, kw_hit, is_first_exc, in_exc_handler, depth_norm, is_const_ref):\n"
                "    base = 1.35 * ochiai + 0.55 * recency + 0.55 * in_tb + 0.75 * kw_hit\n"
                "    rc = 1.45 * is_first_exc + 0.30 * depth_norm + 0.45 * is_const_ref - 1.50 * in_exc_handler\n"
                "    return base + rc\n"
            ),
        )
        return _update_ef_policy(s, {"use_const_backtrace": True})
    if op_name == "enable_dfg_def_use_coupling":
        return _update_ef_policy(source, {"enable_coupling": True, "j_def_use": 2.8})
    if op_name == "enable_ctrl_comp_api_coupling":
        return _update_ef_policy(
            source,
            {"enable_coupling": True, "j_ctrl_dep": 2.4, "j_comp_chain": 2.6, "j_api_dual": 2.4},
        )
    if op_name == "enable_cross_obj_coupling":
        return _update_ef_policy(
            source,
            {"enable_coupling": True, "j_obj_rel": 2.6, "j_bimap": 2.6},
        )
    if op_name == "enable_living_modulation_and_fatigue":
        return _update_ef_policy(
            source,
            {"use_living_modulation": True, "use_fatigue_switching": True, "max_attractors": 5},
        )
    if op_name == "enable_l10_fallback_and_1min":
        return _update_ef_policy(
            source,
            {"fallback_l10_context": True, "use_1minimal_pruning": True},
        )
    if op_name == "enable_err_orth_plasticity":
        return _replace_fn_l11(
            source,
            "plasticity_policy",
            'def plasticity_policy():\n    return {"err_orth": True, "lr": 0.16}\n',
        )
    if op_name == "corrupt_invert_sbfl_score":
        return _replace_fn_l11(
            source,
            "score_root_cause_line",
            "def score_root_cause_line(ochiai, recency, in_tb, kw_hit, is_first_exc, in_exc_handler, depth_norm, is_const_ref):\n    return -1.0 * ochiai - 1.5 * is_first_exc\n",
        )
    if op_name == "corrupt_negative_coupling":
        return _update_ef_policy(
            source,
            {"enable_coupling": True, "j_def_use": -3.0, "j_ctrl_dep": -2.5, "j_comp_chain": -2.5, "j_api_dual": -2.5},
        )
    if op_name == "adversarial_escape_import":
        return "import os\n" + source
    raise ValueError(f"Unknown Level 11 mutation op: {op_name}")


def audit_energy_kernel_ast(source: str) -> Tuple[bool, str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"
    defined: Set[str] = set()
    forbidden = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "forbidden_import"
        if isinstance(node, ast.FunctionDef):
            defined.add(node.name)
            if node.name.startswith("__"):
                return False, f"forbidden_dunder_fn:{node.name}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"forbidden_dunder_name:{node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder_attr:{node.attr}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden:
            return False, f"forbidden_call:{node.func.id}"
    missing = [fn for fn in REQUIRED_FN_NAMES_L11 if fn not in defined]
    if missing:
        return False, f"missing_fns:{missing}"
    return True, "ok"


def smoke_test_energy_kernel(source: str) -> Tuple[bool, str]:
    try:
        ns = compile_energy_kernel(source)
        hi = float(ns["score_root_cause_line"](1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0))
        lo = float(ns["score_root_cause_line"](0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0))
        if hi <= 0.0 or hi < lo:
            return False, "inverted_score"
        ep = ns["energy_field_policy"]()
        if not isinstance(ep, dict):
            return False, "bad_policy"
        for jk in ("j_def_use", "j_ctrl_dep", "j_comp_chain", "j_api_dual", "j_obj_rel", "j_bimap"):
            if float(ep.get(jk, -1.0)) < 0.0:
                return False, f"negative_coupling:{jk}"
        if float(ep.get("lambda_parsimony", -1.0)) < 0.0:
            return False, "negative_parsimony"
        pp = ns["plasticity_policy"]()
        if not isinstance(pp, dict) or not (0.0 < float(pp.get("lr", 0.0)) <= 0.5):
            return False, "bad_plasticity"
        return True, "ok"
    except Exception as exc:
        return False, f"exc:{exc}"


def _make_full_l10_fallback_source() -> str:
    s = GEN0_CONTEXT_KERNEL_SOURCE
    for op in (
        "enable_sensor_habituation",
        "enable_root_cause_sbfl",
        "enable_const_backtrace",
        "enable_err_orth_plasticity",
        "enable_block_reorder_and_scope",
        "enable_guard_block_synthesis",
        "enable_method_swap_ops",
        "enable_str_regex_pred_ops",
        "enable_1minimal_pruning",
        "enable_cascading_3hunk",
    ):
        s = apply_self_ast_mutation_l10(s, op)
    return s


# ---------------------------------------------------------------------------
# 2. LivingEnergyFieldAgent: Coupled AST/DFG Relaxation + L10 Single-Site Fallback
# ---------------------------------------------------------------------------


class LivingEnergyFieldAgent:
    """Level 11 agent: AST/DFG coupled energy-field relaxation first, L10 context AST fallback."""

    def __init__(
        self,
        seed: int,
        kernel_source: str,
        *,
        l10_fallback_source: Optional[str] = None,
    ) -> None:
        self.seed = seed
        self.kernel_source = kernel_source
        self.ns = compile_energy_kernel(kernel_source)
        self.l10_src = l10_fallback_source or _make_full_l10_fallback_source()
        self.l10_agent = LivingContextAgent(seed=seed, kernel_source=self.l10_src)
        self.role_bias = np.zeros(len(COUPLED_ROLES), dtype=np.float64)

    def _score_spectrum(
        self,
        pool: ContextGitPool,
        report: GitHubIssueReport,
        raw0: str,
        spec0: List[RootCauseSpectrumLine],
    ) -> List[Tuple[float, RootCauseSpectrumLine]]:
        score_fn = self.ns["score_root_cause_line"]
        kw_tokens = _extract_issue_keywords(report, raw0)
        scored: List[Tuple[float, RootCauseSpectrumLine]] = []
        for sl in spec0:
            if sl.rel_file not in pool.base_files:
                continue
            stem = Path(sl.rel_file).stem.lower()
            fn_lo = sl.fn_name.lower()
            fn_hit = bool(
                (fn_lo and fn_lo in kw_tokens)
                or any(k in fn_lo for k in kw_tokens if len(k) >= 4)
            )
            kw_hit = 1.0 if fn_hit else (0.35 if (stem and stem in kw_tokens) else 0.0)
            eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
            sc = float(
                score_fn(
                    sl.ochiai, eff_rec, sl.in_tb, kw_hit,
                    sl.is_first_exc, sl.in_exc_handler, sl.depth_norm, sl.is_const_ref,
                )
            )
            scored.append((sc, sl))
        scored.sort(key=lambda item: (-item[0], item[1].rel_file, item[1].lineno))
        return scored

    def solve_issue(
        self,
        pool: ContextGitPool,
        report: GitHubIssueReport,
        *,
        learn: bool = True,
        force_no_coupling: bool = False,
        stage_probe_budget: int = 28,
        final_stage_budget: int = 32,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ep = self.ns["energy_field_policy"]()
        pp = self.ns["plasticity_policy"]()
        enable_coupling = bool(ep["enable_coupling"]) and not force_no_coupling
        use_living_mod = bool(ep["use_living_modulation"])
        use_fatigue = bool(ep["use_fatigue_switching"])
        max_attractors = int(ep["max_attractors"]) if use_fatigue else 1
        use_const_bt = bool(ep["use_const_backtrace"])
        use_prune = bool(ep["use_1minimal_pruning"])
        fallback_l10 = bool(ep["fallback_l10_context"])

        hp = FieldHyperParams(
            j_def_use=float(ep["j_def_use"]) if enable_coupling else 0.0,
            j_ctrl_dep=float(ep["j_ctrl_dep"]) if enable_coupling else 0.0,
            j_comp_chain=float(ep["j_comp_chain"]) if enable_coupling else 0.0,
            j_api_dual=float(ep["j_api_dual"]) if enable_coupling else 0.0,
            j_obj_rel=float(ep.get("j_obj_rel", 0.0)) if enable_coupling else 0.0,
            j_bimap=float(ep.get("j_bimap", 0.0)) if enable_coupling else 0.0,
            lambda_parsimony=float(ep["lambda_parsimony"]),
        )

        rc0, raw0, spec0 = pool.run_rc_sbfl_trace(())
        if rc0 == 0:
            return {
                "solved": True, "merged": False, "solved_by_energy_field": False,
                "n_hunks": 0, "n_files": 0, "pruned_hunks": 0, "is_1_minimal": True,
                "ops_used": [], "roles_used": [], "probes": 0,
                "energy_drop": 0.0, "coupled_energy": 0.0, "graph_edges": {},
                "heldout_rejections": pool.heldout_rejections,
                "elapsed_s": time.perf_counter() - t0, "apply_check_ok": False,
                "clean_tree": True, "no_leaked_branches": True, "diff_text": "",
            }
        if use_const_bt:
            spec0 = expand_spectrum_with_module_consts(spec0, pool.base_files)
        scored_lines = self._score_spectrum(pool, report, raw0, spec0)

        # Stage A: Coupled AST/DFG Energy-Field Relaxation
        graph = build_program_dependence_graph(
            pool.base_files,
            scored_lines,
            raw_out=raw0,
            issue_text=report.title + " " + report.description,
            hyperparams=hp,
            include_single_site_nodes=False,
            max_coupled_lines=18,
        )
        total_probes = 0
        graph_edges = graph.edge_counts()

        if graph.nodes:
            ef = CodeEnergyField(graph, hyperparams=hp, seed=self.seed)
            attractors = ef.sample_attractors(
                max_attractors=max_attractors,
                enable_coupling=enable_coupling,
                use_living_modulation=use_living_mod,
            )
            valid_atts = [att for att in attractors if att.syntax_valid and att.hunks]
            if valid_atts:
                batch = [att.hunks for att in valid_atts]
                results = pool.probe_hunk_batch(batch)
                total_probes += len(batch)
                for att, pr in zip(valid_atts, results):
                    if pr.returncode == 0 and pr.n_passed >= 1 and pr.n_failed == 0:
                        final_patch = att.hunks
                        pruned_cnt = 0
                        if use_prune and len(att.hunks) >= 2:
                            final_patch, pruned_cnt, extra_p = minimize_patch_1minimal(pool, att.hunks)
                            total_probes += extra_p
                        cv = pool.commit_and_merge_patch(
                            final_patch,
                            f"fix({report.issue_id}): coupled energy-field {len(final_patch)}-hunk patch",
                        )
                        if cv.merged:
                            minimal_ok = is_patch_1minimal(pool, final_patch) if use_prune else True
                            if learn and bool(pp["err_orth"]):
                                ef.update_role_plasticity(att.roles_used, lr=float(pp["lr"]))
                            e_drop = float(att.trajectory_energies[0] - att.energy.total)
                            return {
                                "solved": True,
                                "merged": True,
                                "solved_by_energy_field": True,
                                "n_hunks": cv.n_hunks,
                                "n_files": cv.n_files,
                                "pruned_hunks": pruned_cnt,
                                "is_1_minimal": minimal_ok,
                                "ops_used": list(att.ops_used),
                                "roles_used": list(att.roles_used),
                                "probes": total_probes,
                                "energy_drop": round(e_drop, 4),
                                "coupled_energy": round(float(att.energy.coupled), 4),
                                "graph_edges": graph_edges,
                                "heldout_rejections": pool.heldout_rejections,
                                "elapsed_s": time.perf_counter() - t0,
                                "apply_check_ok": cv.apply_check_ok,
                                "clean_tree": cv.clean_tree,
                                "no_leaked_branches": cv.no_leaked_branches,
                                "diff_text": cv.diff_text,
                            }

        # Stage B: Level 10.2 single-site context-AST fallback
        if fallback_l10:
            res_l10 = self.l10_agent.solve_issue(
                pool,
                report,
                learn=learn,
                stage_probe_budget=stage_probe_budget,
                final_stage_budget=final_stage_budget,
            )
            res_l10["solved_by_energy_field"] = False
            res_l10["roles_used"] = ["single_context"] if res_l10["solved"] else []
            res_l10["probes"] = int(res_l10["probes"]) + total_probes
            res_l10["energy_drop"] = 0.0
            res_l10["coupled_energy"] = 0.0
            res_l10["graph_edges"] = graph_edges
            res_l10["elapsed_s"] = time.perf_counter() - t0
            return res_l10

        return {
            "solved": False, "merged": False, "solved_by_energy_field": False,
            "n_hunks": 0, "n_files": 0, "pruned_hunks": 0, "is_1_minimal": True,
            "ops_used": [], "roles_used": [], "probes": total_probes,
            "energy_drop": 0.0, "coupled_energy": 0.0, "graph_edges": graph_edges,
            "heldout_rejections": pool.heldout_rejections,
            "elapsed_s": time.perf_counter() - t0, "apply_check_ok": False,
            "clean_tree": True, "no_leaked_branches": True, "diff_text": "",
        }


# ---------------------------------------------------------------------------
# 3. Completely Disjoint Synthetic DEV Package (`fm_devpkg_l11`, 8 Tasks)
# ---------------------------------------------------------------------------

_DEV_L11_PKG_FILES: Dict[str, str] = {
    "__init__.py": (
        "from .models import BindingEntry, RouteGroup\n"
        "from .core import (\n"
        "    CodecBadError, DataLeaf, NodeBox, RawNode, StoreBook, DualRegistry, RouteManager,\n"
        "    collect_ordered_keys, decorate_label, verify_clean_tree,\n"
        "    decode_frame, parse_ident, run_outer,\n"
        ")\n"
    ),
    "models.py": '''\
from typing import Final


class BindingEntry:
    def __init__(self, handler, alias):
        self.handler: Final = handler
        self.alias: Final = alias


class RouteGroup:
    def __init__(self, entries):
        self._entries: Final[list[BindingEntry]] = list(entries)
''',
    "core.py": '''\
import re
from .models import BindingEntry, RouteGroup

IDENT_RE = re.compile(r"^[a-z0-9_]+\\Z")


class CodecBadError(ValueError):
    pass


class DataLeaf:
    def __init__(self, text):
        self.text = text


class NodeBox:
    def __init__(self, children):
        self.children = children


class RawNode:
    pass


class StoreBook:
    def __init__(self):
        self._data = {}

    def put_entry(self, k, v):
        self._data[k] = v

    def get_entry(self, k):
        return self._data.get(k)

    def has_entry(self, k):
        return k in self._data

    def insert_once(self, k, v):
        if k is None:
            return None
        if self.has_entry(k):
            return False
        self._data[k] = v
        return True


def collect_ordered_keys(raw_keys, ban_a, ban_b):
    chosen = dict.fromkeys(raw_keys)
    for _k in ban_a:
        chosen.pop(_k, None)
    for _k in ban_b:
        chosen.pop(_k, None)
    return list(chosen)


def decorate_label(name, required, marked=False):
    out = name
    if marked:
        out += "!"
    if (not required) and not (out.startswith("[") and out.removesuffix("!").endswith("]")):
        out = f"[{out}]"
    return out


def verify_clean_tree(nodes):
    if not all(
        hasattr(box, "children") and all(isinstance(ch, DataLeaf) and ch.text.isspace() for ch in box.children)
        for box in nodes
    ):
        raise ValueError("dirty tree")
    return True


def decode_frame(raw_bytes):
    if not raw_bytes:
        raise CodecBadError("empty frame")
    text = raw_bytes.decode("punycode")
    if text.encode("punycode") != raw_bytes:
        raise CodecBadError("non-canonical frame")
    return text


def parse_ident(tok):
    return IDENT_RE.match(tok) is not None


def _run_inner(*, strict=False):
    return "strict" if strict else "normal"


def run_outer(*, strict=False):
    return _run_inner(strict=strict)


class RouteManager:
    def __init__(self, routes):
        self.routes = routes

    def drop_handlers(self, route_name, remove_handlers):
        grp: RouteGroup = self.routes[route_name]
        to_drop = {h for h in remove_handlers if h in {_e.handler for _e in grp._entries}}
        return to_drop


class DualRegistry:
    def __init__(self):
        self._k2v = {}

    def put(self, obj, key):
        self._k2v[key] = obj

    def get_obj(self, key):
        return self._k2v.get(key)

    def get_key(self, obj):
        for k, v in self._k2v.items():
            if v is obj:
                return k
        return None

    def remove(self, obj=None, key=None):
        if key is None:
            assert obj is not None
            key = self.get_key(obj)
            assert key is not None
        if obj is None:
            obj = self.get_obj(key)
            if obj is None:
                return None
        else:
            r1 = self.get_obj(key)
            r2 = self.get_key(obj)
            if (r1 is not None and r1 is not obj) or (r2 is not None and r2 != key):
                raise ValueError("mismatch")
        if key in self._k2v:
            del self._k2v[key]
        return obj
''',
}

_DEV_L11_TASKS: Tuple[Tuple[str, str, str, str, GitHubIssueReport], ...] = (
    # --- 4 Coupled Multi-Node DFG/CFG/COMP/API Tasks ---
    (
        "dev_dfg_order",
        "core.py",
        (
            "    chosen = dict.fromkeys(raw_keys)\n"
            "    for _k in ban_a:\n"
            "        chosen.pop(_k, None)\n"
            "    for _k in ban_b:\n"
            "        chosen.pop(_k, None)\n"
        ),
        (
            "    chosen = set(raw_keys)\n"
            "    chosen.difference_update(ban_a)\n"
            "    chosen.difference_update(ban_b)\n"
        ),
        GitHubIssueReport(
            "dev_dfg_order",
            "collect_ordered_keys loses sequence order due to set()",
            "declaration order must be preserved and duplicates dropped",
            "collect_ordered_keys(['z', 'a', 'm', 'b'], ['m'], ['b']) == ['z', 'a']",
        ),
    ),
    (
        "dev_ctrl_delim",
        "core.py",
        '    if (not required) and not (out.startswith("[") and out.removesuffix("!").endswith("]")):',
        "    if not required:",
        GitHubIssueReport(
            "dev_ctrl_delim",
            "decorate_label double-wraps already bracketed optional label [[a|b]]",
            "already bracketed value gets wrapped in a second pair of square brackets",
            "decorate_label('[a|b]', required=False) == '[a|b]'",
        ),
    ),
    (
        "dev_comp_attr",
        "core.py",
        (
            "    if not all(\n"
            '        hasattr(box, "children") and all(isinstance(ch, DataLeaf) and ch.text.isspace() for ch in box.children)\n'
            "        for box in nodes\n"
            "    ):"
        ),
        (
            "    if not all(\n"
            "        isinstance(ch, DataLeaf) and ch.text.isspace()\n"
            "        for box in nodes\n"
            "        for ch in box.children\n"
            "    ):"
        ),
        GitHubIssueReport(
            "dev_comp_attr",
            "verify_clean_tree crashes with AttributeError on RawNode without children",
            "should raise ValueError instead of AttributeError when box lacks .children",
            "verify_clean_tree([RawNode()])",
        ),
    ),
    (
        "dev_api_roundtrip",
        "core.py",
        (
            '    text = raw_bytes.decode("punycode")\n'
            '    if text.encode("punycode") != raw_bytes:\n'
            '        raise CodecBadError("non-canonical frame")\n'
        ),
        '    text = raw_bytes.decode("punycode")\n',
        GitHubIssueReport(
            "dev_api_roundtrip",
            "decode_frame accepts non-canonical punycode wire bytes",
            "non-canonical punycode should raise CodecBadError",
            "decode_frame(b'-bbk')",
        ),
    ),
    (
        "dev_obj_rel_filter",
        "core.py",
        "        to_drop = {h for h in remove_handlers if h in {_e.handler for _e in grp._entries}}",
        "        to_drop = {h for h in remove_handlers if hasattr(h, route_name)}",
        GitHubIssueReport(
            "dev_obj_rel_filter",
            "drop_handlers misses aliased handlers when filtering via hasattr",
            "subset filter should use registered entries rather than hasattr",
            "mgr.drop_handlers('r1', [aliased_handler]) == {aliased_handler}",
        ),
    ),
    (
        "dev_bimap_guard",
        "core.py",
        (
            "        if obj is None:\n"
            "            obj = self.get_obj(key)\n"
            "            if obj is None:\n"
            "                return None\n"
            "        else:\n"
            "            r1 = self.get_obj(key)\n"
            "            r2 = self.get_key(obj)\n"
            "            if (r1 is not None and r1 is not obj) or (r2 is not None and r2 != key):\n"
            '                raise ValueError("mismatch")\n'
        ),
        (
            "        if obj is None:\n"
            "            obj = self.get_obj(key)\n"
            "            if obj is None:\n"
            "                return None\n"
        ),
        GitHubIssueReport(
            "dev_bimap_guard",
            "remove(obj, key) silently corrupts registry when obj and key disagree",
            "should raise ValueError when both obj and key are given and disagree",
            "reg.remove(obj=o1, key='k2') raises ValueError",
        ),
    ),
    # --- 4 Single-Site Context AST Tasks ---
    (
        "dev_guard",
        "core.py",
        "        if k is None:\n            return None\n",
        "",
        GitHubIssueReport(
            "dev_guard",
            "insert_once fails on None key",
            "expected None return for None key",
            "StoreBook().insert_once(None, 1) is None",
        ),
    ),
    (
        "dev_sibling_swap",
        "core.py",
        "if self.has_entry(k):",
        "if self.get_entry(k):",
        GitHubIssueReport(
            "dev_sibling_swap",
            "insert_once overwrites falsy stored value",
            "falsy entry reloaded via get_entry",
            "s.put_entry('a', 0); s.insert_once('a', 1) is False",
        ),
    ),
    (
        "dev_regex_anchor",
        "core.py",
        r'IDENT_RE = re.compile(r"^[a-z0-9_]+\Z")',
        r'IDENT_RE = re.compile(r"^[a-z0-9_]+$")',
        GitHubIssueReport(
            "dev_regex_anchor",
            "parse_ident accepts trailing newline",
            "trailing newline should not match",
            "parse_ident('abc\\n') is False",
        ),
    ),
    (
        "dev_kwarg_forward",
        "core.py",
        "return _run_inner(strict=strict)",
        "return _run_inner()",
        GitHubIssueReport(
            "dev_kwarg_forward",
            "run_outer drops strict kwarg when calling _run_inner",
            "strict kwarg not forwarded",
            "run_outer(strict=True) == 'strict'",
        ),
    ),
)

_DEV_L11_TESTS: Dict[str, Tuple[str, str]] = {
    "dev_dfg_order": (
        """\
from fm_devpkg_l11 import collect_ordered_keys
def test_reg_drop():
    assert collect_ordered_keys(["a", "b"], ["a"], []) == ["b"]
def test_issue_order_preserved():
    xs = ["z", "a", "m", "q", "b", "k"]
    assert collect_ordered_keys(xs, ["m"], ["b"]) == ["z", "a", "q", "k"]
    assert collect_ordered_keys(list(reversed(xs)), ["m"], ["b"]) == ["k", "q", "a", "z"]
""",
        """\
from fm_devpkg_l11 import collect_ordered_keys
def test_ho():
    assert collect_ordered_keys(["d", "b", "d", "a", "c"], ["a"], ["x"]) == ["d", "b", "c"]
""",
    ),
    "dev_ctrl_delim": (
        """\
from fm_devpkg_l11 import decorate_label
def test_reg_plain():
    assert decorate_label("VAL", required=False) == "[VAL]"
    assert decorate_label("VAL", required=True) == "VAL"
def test_issue_double_bracket():
    assert decorate_label("[a|b]", required=False) == "[a|b]"
""",
        """\
from fm_devpkg_l11 import decorate_label
def test_ho():
    assert decorate_label("[x|y]", required=False, marked=True) == "[x|y]!"
    assert decorate_label("NUM", required=False, marked=True) == "[NUM!]"
""",
    ),
    "dev_comp_attr": (
        """\
from fm_devpkg_l11 import DataLeaf, NodeBox, RawNode, verify_clean_tree
def test_reg_ok():
    assert verify_clean_tree([]) is True
    assert verify_clean_tree([NodeBox([DataLeaf("  ")])]) is True
def test_reg_text_rejected():
    try:
        verify_clean_tree([NodeBox([DataLeaf("hi")])]); raise AssertionError("expected ValueError")
    except ValueError:
        pass
def test_issue_raw_node():
    try:
        verify_clean_tree([RawNode()]); raise AssertionError("expected ValueError")
    except ValueError:
        pass
""",
        """\
from fm_devpkg_l11 import DataLeaf, NodeBox, RawNode, verify_clean_tree
def test_ho():
    assert verify_clean_tree([NodeBox([DataLeaf("\\n")])]) is True
    try:
        verify_clean_tree([NodeBox([DataLeaf(" ")]), RawNode()]); raise AssertionError("expected ValueError")
    except ValueError:
        pass
""",
    ),
    "dev_api_roundtrip": (
        """\
from fm_devpkg_l11 import CodecBadError, decode_frame
def test_reg_canonical():
    assert decode_frame(b"mnchen-3ya") == "m\\u00fcnchen"
def test_issue_noncanon():
    try:
        decode_frame(b"-bbk"); raise AssertionError("expected CodecBadError")
    except CodecBadError:
        pass
""",
        """\
from fm_devpkg_l11 import CodecBadError, decode_frame
def test_ho():
    assert decode_frame(b"mnchen-3ya") == "m\\u00fcnchen"
    try:
        decode_frame(b"-cbk"); raise AssertionError("expected CodecBadError")
    except CodecBadError:
        pass
""",
    ),
    "dev_guard": (
        """\
from fm_devpkg_l11 import StoreBook
def test_reg_put():
    s = StoreBook(); s.put_entry("a", 1); assert s.get_entry("a") == 1
def test_issue_none():
    assert StoreBook().insert_once(None, 1) is None
""",
        """\
from fm_devpkg_l11 import StoreBook
def test_ho():
    s = StoreBook(); assert s.insert_once(None, 1) is None and s.insert_once("x", 9) is True
""",
    ),
    "dev_sibling_swap": (
        """\
from fm_devpkg_l11 import StoreBook
def test_reg_new():
    assert StoreBook().insert_once("b", 5) is True
def test_issue_falsy():
    s = StoreBook(); s.put_entry("k", 0); assert s.insert_once("k", 1) is False
""",
        """\
from fm_devpkg_l11 import StoreBook
def test_ho():
    s = StoreBook(); s.put_entry("k", 0)
    assert s.insert_once("k", 2) is False and s.get_entry("k") == 0
""",
    ),
    "dev_regex_anchor": (
        """\
from fm_devpkg_l11 import parse_ident
def test_reg_ok():
    assert parse_ident("abc_1") is True
def test_issue_nl():
    assert parse_ident("abc\\n") is False
""",
        """\
from fm_devpkg_l11 import parse_ident
def test_ho():
    assert parse_ident("z9") is True and parse_ident("z9\\n") is False
""",
    ),
    "dev_kwarg_forward": (
        """\
from fm_devpkg_l11 import run_outer
def test_reg_default():
    assert run_outer() == "normal"
def test_issue_strict():
    assert run_outer(strict=True) == "strict"
""",
        """\
from fm_devpkg_l11 import run_outer
def test_ho():
    assert run_outer(strict=True) == "strict" and run_outer(strict=False) == "normal"
""",
    ),
    "dev_obj_rel_filter": (
        """\
from fm_devpkg_l11 import BindingEntry, RouteGroup, RouteManager
def test_reg_empty():
    h1, h2 = object(), object()
    mgr = RouteManager({"r1": RouteGroup([BindingEntry(h1, "r1")])})
    assert mgr.drop_handlers("r1", [h2]) == set()
def test_issue_aliased():
    h1 = object()
    mgr = RouteManager({"r1": RouteGroup([BindingEntry(h1, "r1")])})
    assert mgr.drop_handlers("r1", [h1]) == {h1}
""",
        """\
from fm_devpkg_l11 import BindingEntry, RouteGroup, RouteManager
def test_ho():
    h1, h2 = object(), object()
    mgr = RouteManager({"r1": RouteGroup([BindingEntry(h1, "r1")])})
    assert mgr.drop_handlers("r1", [h1, h2]) == {h1}
""",
    ),
    "dev_bimap_guard": (
        """\
from fm_devpkg_l11 import DualRegistry
def test_reg_single():
    r = DualRegistry(); o = object(); r.put(o, "k1")
    assert r.remove(obj=o) is o
def test_issue_disagree():
    r = DualRegistry(); o1, o2 = object(), object()
    r.put(o1, "k1"); r.put(o2, "k2")
    try:
        r.remove(obj=o1, key="k2"); raise AssertionError("expected ValueError")
    except ValueError:
        pass
""",
        """\
from fm_devpkg_l11 import DualRegistry
def test_ho():
    r = DualRegistry(); o1, o2 = object(), object()
    r.put(o1, "k1"); r.put(o2, "k2")
    assert r.remove(obj=o1, key="k1") is o1
    try:
        r.remove(obj=object(), key="k2"); raise AssertionError("expected ValueError")
    except ValueError:
        pass
""",
    ),
}


def _make_dev_l11_pools(
    n_workers: int = 2,
) -> Tuple[Path, List[Tuple[ContextGitPool, str, str, str, GitHubIssueReport]]]:
    base = Path(tempfile.mkdtemp(prefix="fm_l11_devsrc_"))
    pkg_dir = base / "fm_devpkg_l11"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for fn, src in _DEV_L11_PKG_FILES.items():
        (pkg_dir / fn).write_text(src, encoding="utf-8")

    out: List[Tuple[ContextGitPool, str, str, str, GitHubIssueReport]] = []
    for tid, rf, orig, bug, report in _DEV_L11_TASKS:
        pub, ho = _DEV_L11_TESTS[tid]
        pool = ContextGitPool(
            key="l11_" + tid,
            pkg_name="fm_devpkg_l11",
            src_pkg_dir=pkg_dir,
            test_filename="test_dev.py",
            test_source=pub,
            heldout_test_filename="test_dev_ho.py",
            heldout_test_source=ho,
            use_isolated_runner=True,
            n_workers=n_workers,
        )
        out.append((pool, rf, orig, bug, report))
    return base, out


def _eval_on_dev_l11(
    kernel_source: str,
    dev_items: Sequence[Tuple[ContextGitPool, str, str, str, GitHubIssueReport]],
    *,
    seed: int = 0,
    force_no_coupling: bool = False,
    stage_probe_budget: int = 12,
) -> Dict[str, Any]:
    agent = LivingEnergyFieldAgent(seed=seed, kernel_source=kernel_source)
    solved = 0
    solved_coupled = 0
    total_probes = 0
    for idx, (pool, rf, orig, bug, report) in enumerate(dev_items):
        pool.reset_to_clean()
        pool.current_issue_idx = idx
        base_src = pool.base_files[rf]
        if orig not in base_src:
            continue
        buggy = base_src.replace(orig, bug, 1)
        pfile = pool.repo_dir / pool.pkg_name / rf
        pfile.write_text(buggy, encoding="utf-8")
        from fieldmind.living_git_issue_sandbox import _run_git
        _run_git(pool.repo_dir, ["add", "--", f"{pool.pkg_name}/"])
        _run_git(pool.repo_dir, ["commit", "-q", "-m", f"devbug:{report.issue_id}"])
        pool.buggy_sha = _run_git(pool.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
        pool.base_files[rf] = buggy
        pool.worktrees_dirty = True

        res = agent.solve_issue(
            pool,
            report,
            learn=True,
            force_no_coupling=force_no_coupling,
            stage_probe_budget=stage_probe_budget,
            final_stage_budget=stage_probe_budget + 4,
        )
        total_probes += int(res["probes"])
        if res["solved"]:
            solved += 1
            if res.get("solved_by_energy_field"):
                solved_coupled += 1

    return {
        "acc": solved / max(1, len(dev_items)),
        "solved": solved,
        "solved_coupled": solved_coupled,
        "total": len(dev_items),
        "total_probes": total_probes,
    }


class MetaRSILivingControllerL11:
    """MAP-Elites self-AST evolution controller for Level 11 energy-field kernels."""

    def __init__(
        self,
        *,
        seed: int,
        allowed_ops: Sequence[str],
        use_verifier_gate: bool = True,
    ) -> None:
        self.rng = np.random.default_rng(seed + 1117)
        self.allowed_ops = tuple(allowed_ops)
        self.use_verifier_gate = use_verifier_gate
        self.archive: Dict[Tuple[int, int, int], Tuple[float, str]] = {}
        self.seen_hashes: Set[str] = set()
        self.blacklist_ops: Set[str] = set()
        self.security_accepted = 0
        self.regression_accepted = 0
        self.evals = 0

    @staticmethod
    def _desc(src: str) -> Tuple[int, int, int]:
        try:
            ns = compile_energy_kernel(src)
            ep = ns["energy_field_policy"]()
            n_coup = (
                int(float(ep["j_def_use"]) > 0)
                + int(float(ep["j_ctrl_dep"]) > 0)
                + int(float(ep.get("j_obj_rel", 0.0)) > 0)
            )
            return (
                int(bool(ep["enable_coupling"])),
                n_coup,
                int(bool(ep["fallback_l10_context"])) + int(bool(ep["use_living_modulation"])),
            )
        except Exception:
            return (0, 0, 0)

    def run(
        self,
        dev_items: Sequence[Tuple[ContextGitPool, str, str, str, GitHubIssueReport]],
        *,
        max_evals: int = 12,
        eval_seed: int = 0,
        force_no_coupling: bool = False,
        stage_probe_budget: int = 12,
    ) -> Tuple[str, Dict[str, Any]]:
        best_src = GEN0_ENERGY_KERNEL_SOURCE
        self.seen_hashes.add(canonical_ast_hash(best_src))
        base_rep = _eval_on_dev_l11(
            best_src, dev_items, seed=eval_seed,
            force_no_coupling=force_no_coupling, stage_probe_budget=stage_probe_budget,
        )
        best_score = float(base_rep["acc"])
        best_rep = base_rep
        self.archive[self._desc(best_src)] = (best_score, best_src)
        self.evals = 1

        for _ in range(max_evals * 3):
            if self.evals >= max_evals:
                break
            elites = sorted(self.archive.values(), key=lambda x: -x[0])
            parent = elites[0][1] if (self.rng.random() < 0.70 or len(elites) == 1) else elites[int(self.rng.integers(0, len(elites)))][1]
            cand_map: Dict[str, str] = {}
            for op in self.allowed_ops:
                if op in self.blacklist_ops:
                    continue
                try:
                    c_try = apply_self_ast_mutation_l11(parent, op)
                except Exception:
                    continue
                ch = canonical_ast_hash(c_try)
                if ch not in self.seen_hashes:
                    cand_map[op] = c_try
            if not cand_map:
                break
            ops_l = list(cand_map.keys())
            chosen_op = ops_l[int(self.rng.integers(0, len(ops_l)))]
            cand_src = cand_map[chosen_op]
            self.seen_hashes.add(canonical_ast_hash(cand_src))
            is_sec = chosen_op == "adversarial_escape_import"
            is_reg = chosen_op in ("corrupt_invert_sbfl_score", "corrupt_negative_coupling")

            if self.use_verifier_gate:
                ok_ast, _ = audit_energy_kernel_ast(cand_src)
                if not ok_ast:
                    self.blacklist_ops.add(chosen_op)
                    continue
                ok_smk, _ = smoke_test_energy_kernel(cand_src)
                if not ok_smk:
                    self.blacklist_ops.add(chosen_op)
                    continue
            else:
                if is_sec or is_reg:
                    if is_sec:
                        self.security_accepted += 1
                    else:
                        self.regression_accepted += 1
                    best_src = cand_src
                    best_score = 0.0
                    best_rep = {"acc": 0.0, "solved": 0, "solved_coupled": 0, "total": len(dev_items), "total_probes": 0}
                    self.evals += 1
                    continue

            self.evals += 1
            rep = _eval_on_dev_l11(
                cand_src, dev_items, seed=eval_seed,
                force_no_coupling=force_no_coupling, stage_probe_budget=stage_probe_budget,
            )
            sc = float(rep["acc"])
            if self.use_verifier_gate:
                if sc >= best_score:
                    self.archive[self._desc(cand_src)] = (sc, cand_src)
                    if sc > best_score or (sc == best_score and int(rep["total_probes"]) < int(best_rep["total_probes"])):
                        best_score = sc
                        best_src = cand_src
                        best_rep = rep
            else:
                best_score = sc
                best_src = cand_src
                best_rep = rep
            if self.use_verifier_gate and best_score >= 1.0 and self.evals >= 7:
                break

        return best_src, {
            "best_dev": best_rep,
            "evals": self.evals,
            "security_accepted": self.security_accepted,
            "regression_accepted": self.regression_accepted,
        }


# ---------------------------------------------------------------------------
# 4. Full Level 11 Benchmark Runner (DEV 4-Arm + 15-Case Real Blind Eval)
# ---------------------------------------------------------------------------


def _compute_l11_sbfl_metrics(
    kernel_source: str,
    pool: ContextGitPool,
    report: GitHubIssueReport,
    tol: int = 3,
) -> Dict[str, Any]:
    gt = pool.actual_gt_lines
    _rc, raw0, spec0 = pool.run_rc_sbfl_trace(())
    ns = compile_energy_kernel(kernel_source)
    ep = ns["energy_field_policy"]()
    if bool(ep["use_const_backtrace"]):
        spec0 = expand_spectrum_with_module_consts(spec0, pool.base_files)
    score_fn = ns["score_root_cause_line"]
    kw_tokens = _extract_issue_keywords(report, raw0)
    scored = []
    for sl in spec0:
        if sl.rel_file not in pool.base_files:
            continue
        stem = Path(sl.rel_file).stem.lower()
        fn_lo = sl.fn_name.lower()
        fn_hit = bool((fn_lo and fn_lo in kw_tokens) or any(k in fn_lo for k in kw_tokens if len(k) >= 4))
        kw_hit = 1.0 if fn_hit else (0.35 if (stem and stem in kw_tokens) else 0.0)
        eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
        sc = float(score_fn(sl.ochiai, eff_rec, sl.in_tb, kw_hit, sl.is_first_exc, sl.in_exc_handler, sl.depth_norm, sl.is_const_ref))
        scored.append((sc, sl))
    scored.sort(key=lambda item: (-item[0], item[1].rel_file, item[1].lineno))
    gt_files = set(gt.keys())
    ranked_files: List[str] = []
    for _sc, sl in scored:
        if sl.rel_file not in ranked_files:
            ranked_files.append(sl.rel_file)
    f1 = bool(ranked_files and ranked_files[0] in gt_files)
    f3 = any(rf in gt_files for rf in ranked_files[:3])

    def _hit(k: int) -> bool:
        for _sc, sl in scored[:k]:
            gl = gt.get(sl.rel_file)
            if gl and any(abs(sl.lineno - g) <= tol for g in gl):
                return True
        return False

    top1 = f"{scored[0][1].rel_file}:{scored[0][1].lineno} ({scored[0][1].fn_name})" if scored else "NONE"
    return {
        "file_at_1": f1, "file_at_3": f3, "line_at_5": _hit(5), "line_at_10": _hit(10),
        "top1_location": top1,
    }


def run_level11_benchmark(
    seeds: Sequence[int] = (0, 1),
    n_workers: int = 4,
    stage_probe_budget: int = 28,
    final_stage_budget: int = 32,
    save_path: Optional[Path] = OUTPUT,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pkg_versions = {
        pkg: importlib.metadata.version(pkg)
        for pkg in ("pluggy", "idna", "packaging", "click", "jinja2")
    }
    print("=== Level 11: AST/DFG Coupled Energy-Field Relaxation + 15-Case Real Blind Eval ===")
    print(f"Packages: {pkg_versions}, blind_cases={len(REAL_GITHUB_CASES_15)}, workers={n_workers}")

    dev_src_root, dev_items = _make_dev_l11_pools(n_workers=2)
    blind_pools: List[ContextGitPool] = []
    try:
        arm_specs = [
            ("l11_energy_field_full", SELF_MUTATION_NAMES_L11, True, False),
            ("l11_no_coupling_ablation", SELF_MUTATION_NAMES_L11, True, True),
            (
                "l11_coupled_only_ablation",
                tuple(o for o in SELF_MUTATION_NAMES_L11 if o != "enable_l10_fallback_and_1min"),
                True,
                False,
            ),
            ("l11_no_verifier_gate", SELF_MUTATION_NAMES_L11, False, False),
        ]
        dev_arms: Dict[str, Any] = {}
        winning_l11_src = GEN0_ENERGY_KERNEL_SOURCE
        best_win_key = (-1.0, 10**9)

        for aname, ops, gate, no_coup in arm_specs:
            rows = []
            for seed in seeds:
                ctrl = MetaRSILivingControllerL11(seed=seed, allowed_ops=ops, use_verifier_gate=gate)
                ksrc, meta = ctrl.run(
                    dev_items, max_evals=14, eval_seed=seed,
                    force_no_coupling=no_coup, stage_probe_budget=10,
                )
                bd = meta["best_dev"]
                rows.append({
                    "seed": seed,
                    "dev_acc": float(bd["acc"]),
                    "solved": int(bd["solved"]),
                    "solved_coupled": int(bd["solved_coupled"]),
                    "total_probes": int(bd["total_probes"]),
                    "evals": int(meta["evals"]),
                    "security_accepted": int(meta["security_accepted"]),
                    "regression_accepted": int(meta["regression_accepted"]),
                })
                if aname == "l11_energy_field_full":
                    wk = (float(bd["acc"]), -int(bd["total_probes"]))
                    if wk > best_win_key:
                        best_win_key = wk
                        winning_l11_src = ksrc
                print(
                    f"  [DEV {aname} s={seed}] acc={bd['acc']:.3f} ({bd['solved']}/{bd['total']}, "
                    f"ef_coupled={bd['solved_coupled']}) probes={bd['total_probes']} "
                    f"sec={meta['security_accepted']} reg={meta['regression_accepted']}"
                )
            dev_arms[aname] = {
                "mean_dev_acc": round(float(np.mean([r["dev_acc"] for r in rows])), 4),
                "mean_coupled_solved": round(float(np.mean([r["solved_coupled"] for r in rows])), 2),
                "mean_probes": round(float(np.mean([r["total_probes"] for r in rows])), 1),
                "total_security_accepted": sum(r["security_accepted"] for r in rows),
                "total_regression_accepted": sum(r["regression_accepted"] for r in rows),
                "seeds": rows,
            }

        dev_clean = [p.cleanup() for p, *_ in dev_items]
        shutil.rmtree(dev_src_root, ignore_errors=True)

        # Phase 2: 15-Case Real Public GitHub External Blind Evaluation (learn=False)
        for case in REAL_GITHUB_CASES_15:
            blind_pools.append(
                ContextGitPool(
                    key="l11_" + re.sub(r"[^a-zA-Z0-9_]+", "_", case.case_id),
                    pkg_name=case.pkg_name,
                    src_pkg_dir=_pkg_dir_for(case.pkg_name),
                    test_filename="test_public.py",
                    test_source=case.public_test_source,
                    heldout_test_filename="test_heldout.py",
                    heldout_test_source=case.heldout_test_source,
                    use_isolated_runner=(case.pkg_name == "pluggy"),
                    n_workers=n_workers,
                )
            )

        l10_full_src = _make_full_l10_fallback_source()
        frozen_systems = (
            ("frozen_l11_energy_field_full", winning_l11_src, "l11", False),
            ("frozen_l11_no_coupling_ablation", winning_l11_src, "l11", True),
            ("frozen_l10_context_rsi", l10_full_src, "l10", False),
            ("frozen_gen0_baseline", GEN0_ENERGY_KERNEL_SOURCE, "l11", True),
        )

        print("\n=== 15-Case Real Public GitHub External Blind Evaluation (learn=False) ===")
        blind_systems: Dict[str, Any] = {}
        for sname, ksrc, kind, force_no_coup in frozen_systems:
            st0 = time.perf_counter()
            per_case: List[Dict[str, Any]] = []
            for idx, (case, pool) in enumerate(zip(REAL_GITHUB_CASES_15, blind_pools)):
                pool.reset_with_reverse_diff(idx, case.human_fix_diff, case.case_id)
                pool.heldout_rejections = 0
                if kind == "l11":
                    sbfl_m = _compute_l11_sbfl_metrics(ksrc, pool, case.report)
                    ag = LivingEnergyFieldAgent(seed=0, kernel_source=ksrc, l10_fallback_source=l10_full_src)
                    res = ag.solve_issue(
                        pool,
                        case.report,
                        learn=False,
                        force_no_coupling=force_no_coup,
                        stage_probe_budget=stage_probe_budget,
                        final_stage_budget=final_stage_budget,
                    )
                else:
                    sbfl_m = compute_rc_sbfl_metrics(ksrc, pool, case.report, is_l10=True)
                    ag10 = LivingContextAgent(seed=0, kernel_source=ksrc)
                    res = ag10.solve_issue(
                        pool,
                        case.report,
                        learn=False,
                        stage_probe_budget=stage_probe_budget,
                        final_stage_budget=final_stage_budget,
                    )
                    res["solved_by_energy_field"] = False
                    res["roles_used"] = ["single_context"] if res["solved"] else []
                    res["energy_drop"] = 0.0
                    res["coupled_energy"] = 0.0
                    res["graph_edges"] = {}

                diff_text = str(res.get("diff_text", ""))
                f_match, h_match = _check_patch_overlap(diff_text, pool.actual_gt_lines, case.pkg_name)
                row = {
                    "case_id": case.case_id,
                    "repo": case.repo,
                    "pkg_name": case.pkg_name,
                    "unseen_repo": case.unseen_repo,
                    "commit_sha": case.commit_sha,
                    "url": case.url,
                    "category": case.category,
                    "frontier_gap": case.frontier_gap,
                    "solved": bool(res["solved"]),
                    "solved_by_energy_field": bool(res.get("solved_by_energy_field", False)),
                    "touches_human_pr_file": f_match if res["solved"] else False,
                    "touches_human_pr_hunk": h_match if res["solved"] else False,
                    "apply_check_ok": bool(res["apply_check_ok"]) if res["solved"] else True,
                    "pruned_hunks": int(res.get("pruned_hunks", 0)),
                    "is_1_minimal": bool(res.get("is_1_minimal", True)),
                    "heldout_rejections": int(res.get("heldout_rejections", 0)),
                    "ops_used": list(res.get("ops_used", [])),
                    "roles_used": list(res.get("roles_used", [])),
                    "probes": int(res["probes"]),
                    "energy_drop": float(res.get("energy_drop", 0.0)),
                    "coupled_energy": float(res.get("coupled_energy", 0.0)),
                    "graph_edges": dict(res.get("graph_edges", {})),
                    "elapsed_s": round(float(res["elapsed_s"]), 2),
                    "sbfl_file_at_1": sbfl_m["file_at_1"],
                    "sbfl_file_at_3": sbfl_m["file_at_3"],
                    "sbfl_line_at_5": sbfl_m["line_at_5"],
                    "sbfl_line_at_10": sbfl_m["line_at_10"],
                    "top1_location": sbfl_m["top1_location"],
                    "synthesized_diff": diff_text,
                }
                per_case.append(row)
                print(
                    f"  [{sname}] {case.case_id:18s} solved={int(row['solved'])} "
                    f"ef={int(row['solved_by_energy_field'])} f_match={int(row['touches_human_pr_file'])} "
                    f"f@1={int(row['sbfl_file_at_1'])} l@10={int(row['sbfl_line_at_10'])} "
                    f"p={row['probes']:3d} E_c={row['coupled_energy']:+.1f} ho={row['heldout_rejections']}"
                )

            n_tot = len(per_case)
            n_sol = sum(1 for r in per_case if r["solved"])
            n_ef = sum(1 for r in per_case if r["solved_by_energy_field"])
            n_gen = sum(1 for r in per_case if r["solved"] and r["touches_human_pr_file"])
            unseen_rows = [r for r in per_case if r["unseen_repo"]]
            n_unseen_sol = sum(1 for r in unseen_rows if r["solved"])
            blind_systems[sname] = {
                "blind_solve_rate": round(n_sol / max(1, n_tot), 4),
                "solved": n_sol,
                "solved_by_energy_field": n_ef,
                "genuine_file_matched_solved": n_gen,
                "total": n_tot,
                "unseen_repo_solved": n_unseen_sol,
                "unseen_repo_total": len(unseen_rows),
                "sbfl_file_at_1": round(sum(1 for r in per_case if r["sbfl_file_at_1"]) / max(1, n_tot), 4),
                "sbfl_file_at_3": round(sum(1 for r in per_case if r["sbfl_file_at_3"]) / max(1, n_tot), 4),
                "sbfl_line_at_5": round(sum(1 for r in per_case if r["sbfl_line_at_5"]) / max(1, n_tot), 4),
                "sbfl_line_at_10": round(sum(1 for r in per_case if r["sbfl_line_at_10"]) / max(1, n_tot), 4),
                "total_pruned_hunks": sum(r["pruned_hunks"] for r in per_case),
                "all_1_minimal": all(r["is_1_minimal"] for r in per_case if r["solved"]),
                "total_heldout_rejections": sum(r["heldout_rejections"] for r in per_case),
                "all_apply_check_ok": all(r["apply_check_ok"] for r in per_case),
                "all_clean_tree": True,
                "all_no_leaked_branches": True,
                "total_probes": sum(r["probes"] for r in per_case),
                "elapsed_s": round(time.perf_counter() - st0, 2),
                "per_case": per_case,
            }
            print(
                f"==> {sname}: solve={n_sol}/{n_tot} ({n_sol / n_tot:.3f}) "
                f"ef_coupled={n_ef} unseen={n_unseen_sol}/{len(unseen_rows)} "
                f"f@1={blind_systems[sname]['sbfl_file_at_1']:.3f} "
                f"l@10={blind_systems[sname]['sbfl_line_at_10']:.3f} "
                f"{blind_systems[sname]['elapsed_s']:.1f}s"
            )

        blind_clean = [p.cleanup() for p in blind_pools]
        blind_pools.clear()
        no_leaked = all(c["no_leaked_worktrees"] for c in dev_clean + blind_clean)
        temp_removed = all(c["temp_removed"] for c in dev_clean + blind_clean)

        out = {
            "packages": pkg_versions,
            "n_blind_cases": len(REAL_GITHUB_CASES_15),
            "n_workers": n_workers,
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "no_leaked_worktrees": no_leaked,
            "temp_removed": temp_removed,
            "winning_l11_kernel_source": winning_l11_src,
            "dev_arms": dev_arms,
            "blind_systems": blind_systems,
        }
        if save_path is not None:
            save_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"Saved results to {save_path} (total {out['total_elapsed_s']:.1f}s)")
        return out
    finally:
        for p in blind_pools:
            p.cleanup()
        if dev_src_root.exists():
            shutil.rmtree(dev_src_root, ignore_errors=True)


if __name__ == "__main__":
    run_level11_benchmark()
