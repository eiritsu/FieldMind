"""Level 11 Core: AST/DFG Program Dependence Graph Builder & CodeEnergyField Relaxation Engine.

Turns a localized Python program slice (AST + Def-Use DFG + Control-Dependence CFG +
Module-API inverse/sibling graph) into a coupled continuous Potts/Hopfield energy field
modulated by `LivingField` (`living_attractor.py`) and zero-backprop error-orthogonal
`PlasticBridgeState` (`living_organism.py`).

Key non-ordered physical principles:
1. Multi-body compatibility coupling (`J_ij`) on `DEF_USE`, `CTRL_DEP`, `COMP_CHAIN`,
   and `API_DUAL` edges makes contradictory single-site edits high-energy (repulsive)
   while coherent multi-node refactors snap simultaneously into low-energy attractors.
2. Continuous mean-field Potts annealing (`du/dt = -u + h + J @ a + g_LF - I_fatigue`)
   relaxes all nodes in parallel — ZERO sequential token decoding, ZERO LLM, ZERO backprop.
3. Configurational fatigue inhibition (`LivingField` habituation) escapes rejected basins
   into the next lowest-energy coherent attractor without restarting search.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField
from fieldmind.living_git_block_ast_sandbox import enumerate_block_hunks_for_line
from fieldmind.living_git_context_ast_sandbox import (
    RootCauseSpectrumLine,
    _expr_byte_span,
    enumerate_context_hunks_for_line,
)
from fieldmind.living_git_issue_sandbox import (
    AstHunk,
    _line_byte_starts,
    apply_surgical_hunks,
    enumerate_line_hunks,
)
from fieldmind.living_organism import step_error_orthogonal_bridge


# ---------------------------------------------------------------------------
# 1. Hypothesis, Program Graph, and Coupling Edge Data Structures
# ---------------------------------------------------------------------------

EDGE_TYPES: Tuple[str, ...] = (
    "DEF_USE",
    "CTRL_DEP",
    "COMP_CHAIN",
    "API_DUAL",
    "OBJ_REL_FILTER",
    "BI_MAP_INVARIANT",
    "SPAN_CONFLICT",
)

COUPLED_ROLES: Tuple[str, ...] = (
    "single_expr",
    "single_block",
    "single_context",
    "dfg_ordered_container",
    "ctrl_delim_idempotence",
    "comp_attr_safety",
    "api_roundtrip_guard",
    "obj_rel_membership",
    "bimap_consistency_guard",
)
COUPLED_ROLE_TO_IDX: Dict[str, int] = {r: i for i, r in enumerate(COUPLED_ROLES)}


@dataclass(frozen=True)
class HypothesisState:
    """One discrete candidate state for a ProgramGraphNode (state_id=0 is always KEEP)."""

    state_id: int
    role: str
    op_name: str
    lineno: int
    start_b: int
    end_b: int
    replacement: str
    local_drive: float = 0.0
    is_latent: bool = False  # True for structural factor/signal nodes that emit no direct edit


@dataclass(frozen=True)
class ProgramGraphNode:
    """A node in the localized AST/DFG/CFG program dependence graph."""

    node_id: int
    rel_file: str
    fn_name: str
    lineno: int
    ast_kind: str
    var_name: str
    sbfl_score: float
    hypotheses: Tuple[HypothesisState, ...]


@dataclass(frozen=True)
class CouplingEdge:
    """Symmetric typed coupling edge between two ProgramGraphNodes with matrix J_{ij}."""

    src_id: int
    dst_id: int
    edge_type: str
    compat_matrix: NDArray[np.float64]  # shape (K_src, K_dst)


@dataclass
class ProgramDependenceGraph:
    """Localized multi-relational AST/DFG/CFG graph ready for energy-field relaxation."""

    nodes: List[ProgramGraphNode]
    edges: List[CouplingEdge]
    base_files: Dict[str, str]
    symptom_tags: Dict[str, Any] = field(default_factory=dict)

    def edge_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for e in self.edges:
            counts[e.edge_type] = counts.get(e.edge_type, 0) + 1
        return counts


@dataclass(frozen=True)
class EnergyBreakdown:
    """Decomposed global energy E(a) = local + coupled + parsimony + conflict."""

    total: float
    local: float
    coupled: float
    parsimony: float
    conflict: float


@dataclass(frozen=True)
class RelaxationResult:
    """Settled attractor configuration and its materialized atomic multi-hunk AST patch."""

    chosen_states: Tuple[int, ...]
    energy: EnergyBreakdown
    active_node_ids: Tuple[int, ...]
    hunks: Tuple[AstHunk, ...]
    roles_used: Tuple[str, ...]
    ops_used: Tuple[str, ...]
    trajectory_energies: Tuple[float, ...]
    converged_steps: int
    syntax_valid: bool


@dataclass(frozen=True)
class FieldHyperParams:
    """Generic physical coupling gains and annealing parameters (evolvable via DEV RSI)."""

    j_def_use: float = 2.8
    j_ctrl_dep: float = 2.4
    j_comp_chain: float = 2.6
    j_api_dual: float = 2.4
    j_obj_rel: float = 2.6
    j_bimap: float = 2.6
    j_conflict: float = 4.5
    lambda_parsimony: float = 0.55
    tau: float = 1.0
    dt: float = 0.18
    n_steps: int = 45
    beta_start: float = 0.8
    beta_end: float = 7.0
    fatigue_strength: float = 3.2
    lf_gain: float = 0.35


# ---------------------------------------------------------------------------
# 2. Generic Symptom Analyzer (Purely from Error Output / Issue Description)
# ---------------------------------------------------------------------------

_ATTR_ERR_RE = re.compile(r"has no attribute ['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]")
_DOUBLE_WRAP_RE = re.compile(r"(\[\[|\]\]|\(\(|\)\)|\{\{|\}\})")


def extract_graph_symptoms(raw_out: str, issue_text: str = "") -> Dict[str, Any]:
    """Extract 100% generic structural failure symptoms from raw test output + report."""
    combined = (raw_out or "") + "\n" + (issue_text or "")
    lo = combined.lower()
    attr_matches = list(dict.fromkeys(_ATTR_ERR_RE.findall(combined)))
    is_attr_err = "attributeerror" in lo or bool(attr_matches)
    is_did_not_raise = (
        "did not raise" in lo
        or ("expected " in lo and ("error" in lo or "exception" in lo))
        or "not rejected" in lo
    )
    is_order_mismatch = (
        "order" in lo
        or "reversed" in lo
        or "sequence" in lo
        or "stable" in lo
        or ("assert [" in combined and "== [" in combined)
    )
    is_delim_wrap = (
        bool(_DOUBLE_WRAP_RE.search(combined))
        or "bracket" in lo
        or "metavar" in lo
        or "wrap" in lo
        or "delimit" in lo
    )
    is_canonical = (
        "canonical" in lo
        or "non-canonical" in lo
        or "round-trip" in lo
        or "roundtrip" in lo
        or "punycode" in lo
        or "decode" in lo
        or "encode" in lo
    )
    is_disagree_val = (
        "valueerror" in lo
        or "disagree" in lo
        or "mismatch" in lo
        or "conflict" in lo
        or "agree" in lo
    )
    is_alias_filter = (
        "specname" in lo
        or "alias" in lo
        or "subset" in lo
        or "remove" in lo
        or "filter" in lo
        or "assertionerror" in lo
    )
    return {
        "is_attr_err": is_attr_err,
        "missing_attrs": tuple(attr_matches),
        "is_did_not_raise": is_did_not_raise,
        "is_order_mismatch": is_order_mismatch,
        "is_delim_wrap": is_delim_wrap,
        "is_canonical": is_canonical,
        "is_disagree_val": is_disagree_val,
        "is_alias_filter": is_alias_filter,
    }


# ---------------------------------------------------------------------------
# 3. Generic AST/DFG/CFG Structural Subgraph Extractors
# ---------------------------------------------------------------------------


def _line_indent(src: str, lineno: int) -> str:
    lines = src.splitlines()
    if 1 <= lineno <= len(lines):
        ln = lines[lineno - 1]
        return ln[: len(ln) - len(ln.lstrip(" \t"))]
    return ""


def _stmt_line_span(raw_b: bytes, node: ast.stmt, ls: List[int]) -> Optional[Tuple[int, int]]:
    ln = getattr(node, "lineno", None)
    eln = getattr(node, "end_lineno", None)
    if ln is None or eln is None:
        return None
    start_b = ls[ln - 1]
    if eln < len(ls):
        end_b = ls[eln]
        while end_b > start_b and raw_b[end_b - 1 : end_b] in (b"\n", b"\r"):
            end_b -= 1
    else:
        end_b = len(raw_b)
        while end_b > start_b and raw_b[end_b - 1 : end_b] in (b"\n", b"\r"):
            end_b -= 1
    return start_b, end_b


def _find_enclosing_functions(
    tree: ast.Module, target_lines: Set[int]
) -> List[ast.FunctionDef]:
    """Return distinct functions containing any target line (ordered by first occurrence)."""
    out: List[ast.FunctionDef] = []
    seen: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            eln = getattr(node, "end_lineno", node.lineno) or node.lineno
            if any(node.lineno <= ln <= eln for ln in target_lines):
                if id(node) not in seen:
                    seen.add(id(node))
                    out.append(node)
    out.sort(key=lambda fn: fn.lineno)
    return out


def _extract_def_use_ordered_container_subgraphs(
    rel_file: str,
    src: str,
    raw_b: bytes,
    ls: List[int],
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Detect `v = set(iterable)` coupled via DEF_USE to `.difference_update`/`.discard`/`.remove`/`.add`."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []

    # 1. Find all `v = set(arg)` assignments inside `fn`
    set_defs: Dict[str, Tuple[ast.stmt, ast.Call]] = {}
    for st in ast.walk(fn):
        var_name: Optional[str] = None
        val: Optional[ast.AST] = None
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            var_name = st.targets[0].id
            val = st.value
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            var_name = st.target.id
            val = st.value
        if (
            var_name
            and isinstance(val, ast.Call)
            and isinstance(val.func, ast.Name)
            and val.func.id == "set"
            and len(val.args) == 1
            and not val.keywords
        ):
            set_defs[var_name] = (st, val)

    if not set_defs:
        return nodes, edges

    order_boost = 1.15 if symptoms.get("is_order_mismatch") else 0.10

    for var_name, (def_stmt, set_call) in set_defs.items():
        def_sp = _expr_byte_span(set_call, ls)
        if def_sp is None:
            continue
        arg_sp = _expr_byte_span(set_call.args[0], ls)
        if arg_sp is None:
            continue
        arg_src = raw_b[arg_sp[0] : arg_sp[1]].decode("utf-8")
        def_rep = f"dict.fromkeys({arg_src})"

        # 2. Collect ALL mutating method uses of `var_name` in `fn`
        use_specs: List[Tuple[int, int, int, str, str]] = []
        unsupported_use = False
        for st in ast.walk(fn):
            if not isinstance(st, ast.Expr) or not isinstance(st.value, ast.Call):
                continue
            call = st.value
            if not isinstance(call.func, ast.Attribute):
                continue
            if not (isinstance(call.func.value, ast.Name) and call.func.value.id == var_name):
                continue
            meth = call.func.attr
            st_sp = _stmt_line_span(raw_b, st, ls)
            if st_sp is None:
                continue
            ind = _line_indent(src, st.lineno)
            if meth == "difference_update" and len(call.args) == 1 and not call.keywords:
                uarg_sp = _expr_byte_span(call.args[0], ls)
                if uarg_sp is None:
                    continue
                uarg_src = raw_b[uarg_sp[0] : uarg_sp[1]].decode("utf-8")
                rep = f"{ind}for _fm_k in {uarg_src}:\n{ind}    {var_name}.pop(_fm_k, None)"
                use_specs.append((st.lineno, st_sp[0], st_sp[1], "dict_pop_loop", rep))
            elif meth in ("discard", "remove") and len(call.args) == 1 and not call.keywords:
                uarg_sp = _expr_byte_span(call.args[0], ls)
                if uarg_sp is None:
                    continue
                uarg_src = raw_b[uarg_sp[0] : uarg_sp[1]].decode("utf-8")
                rep = f"{ind}{var_name}.pop({uarg_src}, None)"
                use_specs.append((st.lineno, st_sp[0], st_sp[1], "dict_pop_single", rep))
            elif meth == "add" and len(call.args) == 1 and not call.keywords:
                uarg_sp = _expr_byte_span(call.args[0], ls)
                if uarg_sp is None:
                    continue
                uarg_src = raw_b[uarg_sp[0] : uarg_sp[1]].decode("utf-8")
                rep = f"{ind}{var_name}[{uarg_src}] = None"
                use_specs.append((st.lineno, st_sp[0], st_sp[1], "dict_set_key", rep))
            elif meth == "update" and len(call.args) == 1 and not call.keywords:
                uarg_sp = _expr_byte_span(call.args[0], ls)
                if uarg_sp is None:
                    continue
                uarg_src = raw_b[uarg_sp[0] : uarg_sp[1]].decode("utf-8")
                rep = f"{ind}for _fm_k in {uarg_src}:\n{ind}    {var_name}[_fm_k] = None"
                use_specs.append((st.lineno, st_sp[0], st_sp[1], "dict_update_loop", rep))
            else:
                unsupported_use = True

        if unsupported_use or not use_specs:
            continue

        # 3. Create Def node + Use nodes with symmetric DEF_USE coupling!
        # Notice: individual local_drive is intentionally modest so that WITHOUT
        # coupling (J=0) a single node cannot stably flip the whole cluster, whereas
        # WITH DEF_USE coupling (J>0) the def+uses co-relax simultaneously!
        def_nid = next_nid[0]
        next_nid[0] += 1
        base_drive = 0.25 * fn_sbfl + order_boost
        def_node = ProgramGraphNode(
            node_id=def_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=def_stmt.lineno,
            ast_kind="AssignSetInit",
            var_name=var_name,
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "dfg_ordered_container", "keep", def_stmt.lineno, def_sp[0], def_sp[1], "", 0.0),
                HypothesisState(
                    1, "dfg_ordered_container", "set_to_dict_fromkeys",
                    def_stmt.lineno, def_sp[0], def_sp[1], def_rep, base_drive,
                ),
            ),
        )
        nodes.append(def_node)

        # Coupling matrix between Def and each Use:
        # (0,0)=0, (1,1)=+J (coherent ordered dict!), (1,0)=-1.8J and (0,1)=-1.8J (TypeError/AttributeError!)
        j = hp.j_def_use
        compat = np.array([[0.0, -1.8 * j], [-1.8 * j, +1.0 * j]], dtype=np.float64)

        use_nids: List[int] = []
        for uln, usb, ueb, uop, urep in use_specs:
            unid = next_nid[0]
            next_nid[0] += 1
            use_nids.append(unid)
            unode = ProgramGraphNode(
                node_id=unid,
                rel_file=rel_file,
                fn_name=fn.name,
                lineno=uln,
                ast_kind="SetMutateUse",
                var_name=var_name,
                sbfl_score=fn_sbfl,
                hypotheses=(
                    HypothesisState(0, "dfg_ordered_container", "keep", uln, usb, ueb, "", 0.0),
                    HypothesisState(
                        1, "dfg_ordered_container", uop, uln, usb, ueb, urep, 0.25 * base_drive,
                    ),
                ),
            )
            nodes.append(unode)
            edges.append(CouplingEdge(def_nid, unid, "DEF_USE", compat))

        # Also couple Use_a <-> Use_b weakly to reinforce all-or-nothing consensus
        for a_i in range(len(use_nids)):
            for b_i in range(a_i + 1, len(use_nids)):
                c_uu = np.array([[0.0, -0.8 * j], [-0.8 * j, +0.5 * j]], dtype=np.float64)
                edges.append(CouplingEdge(use_nids[a_i], use_nids[b_i], "DEF_USE", c_uu))

    return nodes, edges


def _extract_wrap_delimiters(stmt: ast.stmt) -> Optional[Tuple[str, str, str]]:
    """Detect `var = f'<L>{var}<R>'` or `var = '<L>' + var + '<R>'` with short delimiters."""
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
        return None
    var = stmt.targets[0].id
    val = stmt.value
    # Pattern A: JoinedStr f"[{var}]"
    if isinstance(val, ast.JoinedStr) and len(val.values) == 3:
        v0, v1, v2 = val.values
        if (
            isinstance(v0, ast.Constant)
            and isinstance(v0.value, str)
            and isinstance(v2, ast.Constant)
            and isinstance(v2.value, str)
            and isinstance(v1, ast.FormattedValue)
            and isinstance(v1.value, ast.Name)
            and v1.value.id == var
            and 1 <= len(v0.value) <= 2
            and 1 <= len(v2.value) <= 2
        ):
            return var, v0.value, v2.value
    # Pattern B: BinOp ("[" + var) + "]"
    if (
        isinstance(val, ast.BinOp)
        and isinstance(val.op, ast.Add)
        and isinstance(val.right, ast.Constant)
        and isinstance(val.right.value, str)
        and isinstance(val.left, ast.BinOp)
        and isinstance(val.left.op, ast.Add)
        and isinstance(val.left.left, ast.Constant)
        and isinstance(val.left.left.value, str)
        and isinstance(val.left.right, ast.Name)
        and val.left.right.id == var
    ):
        left_d, right_d = val.left.left.value, val.right.value
        if 1 <= len(left_d) <= 2 and 1 <= len(right_d) <= 2:
            return var, left_d, right_d
    return None


def _extract_ctrl_dep_delim_subgraphs(
    rel_file: str,
    raw_b: bytes,
    ls: List[int],
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Couple `if <cond>: var = f'<L>{var}<R>'` via CTRL_DEP for delimiter-idempotence guard."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []

    wrap_boost = 1.25 if symptoms.get("is_delim_wrap") else 0.05

    for node in ast.walk(fn):
        if not isinstance(node, ast.If) or len(node.body) != 1:
            continue
        wrap = _extract_wrap_delimiters(node.body[0])
        if wrap is None:
            continue
        var, ld, rd = wrap
        test_sp = _expr_byte_span(node.test, ls)
        if test_sp is None:
            continue
        test_src = raw_b[test_sp[0] : test_sp[1]].decode("utf-8")
        # Skip if already guarded by startswith/endswith on `var`
        if f"{var}.startswith(" in test_src and f"{var}.endswith(" in test_src:
            continue

        # Check if there is an intervening suffix append like `var += "!"` before this `if`
        # in the same block; if so, offer both direct guard and suffix-tolerant guard.
        suffix_lits: List[str] = []
        for st in ast.walk(fn):
            if (
                isinstance(st, ast.AugAssign)
                and isinstance(st.target, ast.Name)
                and st.target.id == var
                and isinstance(st.op, ast.Add)
                and isinstance(st.value, ast.Constant)
                and isinstance(st.value.value, str)
                and 1 <= len(st.value.value) <= 2
                and st.lineno < node.lineno
            ):
                if st.value.value not in suffix_lits:
                    suffix_lits.append(st.value.value)

        if suffix_lits:
            suf = suffix_lits[0]
            guard_expr = (
                f"({test_src}) and not ({var}.startswith({ld!r}) and "
                f"{var}.removesuffix({suf!r}).endswith({rd!r}))"
            )
        else:
            guard_expr = f"({test_src}) and not ({var}.startswith({ld!r}) and {var}.endswith({rd!r}))"

        body_nid = next_nid[0]
        next_nid[0] += 1
        guard_nid = next_nid[0]
        next_nid[0] += 1

        body_drive = 0.25 * fn_sbfl + wrap_boost
        body_node = ProgramGraphNode(
            node_id=body_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=node.body[0].lineno,
            ast_kind="DelimWrapBody",
            var_name=var,
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "ctrl_delim_idempotence", "keep", node.body[0].lineno, 0, 0, "", 0.0, is_latent=True),
                HypothesisState(
                    1, "ctrl_delim_idempotence", "delim_wrap_signal",
                    node.body[0].lineno, 0, 0, "", body_drive, is_latent=True,
                ),
            ),
        )
        guard_node = ProgramGraphNode(
            node_id=guard_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=node.lineno,
            ast_kind="IfGuardTest",
            var_name=var,
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "ctrl_delim_idempotence", "keep", node.lineno, test_sp[0], test_sp[1], "", 0.0),
                HypothesisState(
                    1, "ctrl_delim_idempotence", "conjoin_delim_idempotence_guard",
                    node.lineno, test_sp[0], test_sp[1], guard_expr, 0.20 * body_drive,
                ),
            ),
        )
        j = hp.j_ctrl_dep
        compat = np.array([[0.0, -0.9 * j], [-0.9 * j, +1.0 * j]], dtype=np.float64)
        nodes.extend([body_node, guard_node])
        edges.append(CouplingEdge(body_nid, guard_nid, "CTRL_DEP", compat))

    return nodes, edges


def _extract_comp_chain_attr_subgraphs(
    rel_file: str,
    raw_b: bytes,
    ls: List[int],
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Couple `all/any(elt for x in Xs for y in x.<attr>)` via COMP_CHAIN for attribute safety."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []
    missing_attrs: Tuple[str, ...] = symptoms.get("missing_attrs", ())
    is_attr_err = bool(symptoms.get("is_attr_err"))

    for node in ast.walk(fn):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("all", "any")
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.GeneratorExp)
        ):
            continue
        gen = node.args[0]
        if len(gen.generators) < 2:
            continue
        g0 = gen.generators[0]
        g1 = gen.generators[1]
        if not isinstance(g0.target, ast.Name):
            continue
        outer_var = g0.target.id
        if not (
            isinstance(g1.iter, ast.Attribute)
            and isinstance(g1.iter.value, ast.Name)
            and g1.iter.value.id == outer_var
        ):
            continue
        attr_name = g1.iter.attr
        call_sp = _expr_byte_span(node, ls)
        if call_sp is None:
            continue

        quant = node.func.id  # "all" or "any"
        # Build exact AST-unparsed nested guarded quantifier:
        # all(hasattr(x, 'attr') and all(elt for y in x.attr ...) for x in Xs ...)
        inner_gen = ast.GeneratorExp(elt=gen.elt, generators=gen.generators[1:])
        inner_call = ast.Call(func=ast.Name(id=quant, ctx=ast.Load()), args=[inner_gen], keywords=[])
        hasattr_call = ast.Call(
            func=ast.Name(id="hasattr", ctx=ast.Load()),
            args=[ast.Name(id=outer_var, ctx=ast.Load()), ast.Constant(value=attr_name)],
            keywords=[],
        )
        guarded_elt = ast.BoolOp(op=ast.And(), values=[hasattr_call, inner_call])
        outer_gen = ast.GeneratorExp(elt=guarded_elt, generators=[g0])
        outer_call = ast.Call(func=ast.Name(id=quant, ctx=ast.Load()), args=[outer_gen], keywords=[])
        ast.fix_missing_locations(outer_call)
        rep = ast.unparse(outer_call)

        attr_match = attr_name in missing_attrs
        deref_boost = 1.60 if attr_match else (0.90 if is_attr_err else 0.05)

        deref_nid = next_nid[0]
        next_nid[0] += 1
        quant_nid = next_nid[0]
        next_nid[0] += 1

        deref_drive = 0.25 * fn_sbfl + deref_boost
        deref_node = ProgramGraphNode(
            node_id=deref_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=g1.iter.lineno,
            ast_kind="CompAttrDeref",
            var_name=f"{outer_var}.{attr_name}",
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "comp_attr_safety", "keep", g1.iter.lineno, 0, 0, "", 0.0, is_latent=True),
                HypothesisState(
                    1, "comp_attr_safety", "attr_deref_unsafe_signal",
                    g1.iter.lineno, 0, 0, "", deref_drive, is_latent=True,
                ),
            ),
        )
        quant_node = ProgramGraphNode(
            node_id=quant_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=node.lineno,
            ast_kind="QuantifierGenExp",
            var_name=outer_var,
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "comp_attr_safety", "keep", node.lineno, call_sp[0], call_sp[1], "", 0.0),
                HypothesisState(
                    1, "comp_attr_safety", "lift_comp_attr_hasattr_guard",
                    node.lineno, call_sp[0], call_sp[1], rep, 0.20 * deref_drive,
                ),
            ),
        )
        j = hp.j_comp_chain
        compat = np.array([[0.0, -1.0 * j], [-1.0 * j, +1.0 * j]], dtype=np.float64)
        nodes.extend([deref_node, quant_node])
        edges.append(CouplingEdge(deref_nid, quant_nid, "COMP_CHAIN", compat))

    return nodes, edges


_INVERSE_PREFIX_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("un", ""),
    ("decode", "encode"),
    ("decompress", "compress"),
    ("deserialize", "serialize"),
)


def _find_module_inverse_fn(tree: ast.Module, fn_name: str) -> Optional[str]:
    """Generically discover a module-local inverse function (e.g. _unpunycode -> _punycode, decode_x -> encode_x)."""
    defined = {
        n.name for n in tree.body if isinstance(n, ast.FunctionDef)
    }
    lead = "_" if fn_name.startswith("_") else ""
    core = fn_name[len(lead) :]
    for dec_p, enc_p in _INVERSE_PREFIX_PAIRS:
        if core.startswith(dec_p) and len(core) > len(dec_p):
            cand = lead + enc_p + core[len(dec_p) :]
            if cand != fn_name and cand in defined:
                return cand
    return None


def _find_local_exception_name(fn: ast.FunctionDef) -> Optional[str]:
    """Find the most common custom exception class raised inside `fn`."""
    counts: Dict[str, int] = {}
    for st in ast.walk(fn):
        if isinstance(st, ast.Raise) and isinstance(st.exc, ast.Call):
            if isinstance(st.exc.func, ast.Name):
                en = st.exc.func.id
                counts[en] = counts.get(en, 0) + 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _extract_api_dual_roundtrip_subgraphs(
    rel_file: str,
    src: str,
    raw_b: bytes,
    ls: List[int],
    tree: ast.Module,
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Couple `out = decode(raw)` with module-local inverse `encode` & local exception for round-trip check."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []

    exc_name = _find_local_exception_name(fn)
    if exc_name is None:
        return nodes, edges

    rt_boost = 1.25 if (symptoms.get("is_did_not_raise") or symptoms.get("is_canonical")) else 0.05

    def _walk_stmt_list(stmts: List[ast.stmt]) -> None:
        for st in stmts:
            # Recurse into compound bodies first
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(st, attr, None)
                if isinstance(sub, list) and sub and isinstance(sub[0], ast.stmt):
                    _walk_stmt_list(sub)
            if isinstance(st, ast.Try):
                for h in st.handlers:
                    _walk_stmt_list(h.body)

            # Pattern 1: module-level inverse function call `out = decode_fn(in_var)`
            # Pattern 2: stdlib codec method duality `out = in_var.decode(<codec>)` <-> `out.encode(<codec>)`
            if not (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Call)
                and len(st.value.args) == 1
                and not st.value.keywords
            ):
                continue

            out_var = st.targets[0].id
            check_expr: Optional[str] = None
            pair_label = ""
            if isinstance(st.value.func, ast.Name) and isinstance(st.value.args[0], ast.Name):
                dec_fn = st.value.func.id
                in_var = st.value.args[0].id
                if in_var == out_var:
                    continue
                inv_fn = _find_module_inverse_fn(tree, dec_fn)
                if inv_fn is not None:
                    check_expr = f"{inv_fn}({out_var}) != {in_var}"
                    pair_label = f"{dec_fn}->{inv_fn}"
            elif (
                isinstance(st.value.func, ast.Attribute)
                and st.value.func.attr == "decode"
                and isinstance(st.value.func.value, ast.Name)
                and isinstance(st.value.args[0], ast.Constant)
                and isinstance(st.value.args[0].value, str)
            ):
                in_var = st.value.func.value.id
                if in_var == out_var:
                    continue
                codec_lit = st.value.args[0].value
                check_expr = f"{out_var}.encode({codec_lit!r}) != {in_var}"
                pair_label = f"decode({codec_lit})->encode({codec_lit})"

            if check_expr is None:
                continue

            # Skip if round-trip check already exists in fn
            fn_src_sp = _stmt_line_span(raw_b, fn, ls)
            if fn_src_sp is not None:
                fn_text = raw_b[fn_src_sp[0] : fn_src_sp[1]].decode("utf-8")
                if check_expr.split(" !=")[0] in fn_text:
                    continue

            st_sp = _stmt_line_span(raw_b, st, ls)
            if st_sp is None:
                continue
            ind = _line_indent(src, st.lineno)
            orig_stmt_src = raw_b[st_sp[0] : st_sp[1]].decode("utf-8")
            guard_block = (
                f"{orig_stmt_src}\n"
                f"{ind}if {check_expr}:\n"
                f"{ind}    raise {exc_name}('non-canonical encoding')"
            )

            dec_nid = next_nid[0]
            next_nid[0] += 1
            ins_nid = next_nid[0]
            next_nid[0] += 1

            dec_drive = 0.25 * fn_sbfl + rt_boost
            dec_node = ProgramGraphNode(
                node_id=dec_nid,
                rel_file=rel_file,
                fn_name=fn.name,
                lineno=st.lineno,
                ast_kind="DecodeCall",
                var_name=pair_label,
                sbfl_score=fn_sbfl,
                hypotheses=(
                    HypothesisState(0, "api_roundtrip_guard", "keep", st.lineno, 0, 0, "", 0.0, is_latent=True),
                    HypothesisState(
                        1, "api_roundtrip_guard", "inverse_roundtrip_signal",
                        st.lineno, 0, 0, "", dec_drive, is_latent=True,
                    ),
                ),
            )
            ins_node = ProgramGraphNode(
                node_id=ins_nid,
                rel_file=rel_file,
                fn_name=fn.name,
                lineno=st.lineno,
                ast_kind="RoundTripGuardSite",
                var_name=out_var,
                sbfl_score=fn_sbfl,
                hypotheses=(
                    HypothesisState(0, "api_roundtrip_guard", "keep", st.lineno, st_sp[0], st_sp[1], "", 0.0),
                    HypothesisState(
                        1, "api_roundtrip_guard", "insert_inverse_roundtrip_guard",
                        st.lineno, st_sp[0], st_sp[1], guard_block, 0.20 * dec_drive,
                    ),
                ),
            )
            j = hp.j_api_dual
            compat = np.array([[0.0, -0.9 * j], [-0.9 * j, +1.0 * j]], dtype=np.float64)
            nodes.extend([dec_node, ins_node])
            edges.append(CouplingEdge(dec_nid, ins_nid, "API_DUAL", compat))

    _walk_stmt_list(fn.body)
    return nodes, edges


def _unwrap_ann_type_name(ann: Optional[ast.AST]) -> Optional[str]:
    """Extract primary class name from `T`, `Final[T]`, `Optional[T]`, `T | None`."""
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Subscript):
        base = ann.value.id if isinstance(ann.value, ast.Name) else ""
        if base in ("Final", "Optional", "Annotated", "ClassVar"):
            sl = ann.slice.elts[0] if isinstance(ann.slice, ast.Tuple) and ann.slice.elts else ann.slice
            return _unwrap_ann_type_name(sl)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _unwrap_ann_type_name(ann.left) or _unwrap_ann_type_name(ann.right)
    return None


def _extract_collection_elem_type(ann: Optional[ast.AST]) -> Optional[str]:
    """Extract `ElemT` from `[Final[]](list|set|tuple|Sequence|Iterable|Collection)[ElemT]`."""
    if ann is None:
        return None
    if isinstance(ann, ast.Subscript):
        base = ann.value.id if isinstance(ann.value, ast.Name) else ""
        if base in ("Final", "ClassVar", "Optional", "Annotated"):
            sl = ann.slice.elts[0] if isinstance(ann.slice, ast.Tuple) and ann.slice.elts else ann.slice
            return _extract_collection_elem_type(sl)
        if base in ("list", "List", "set", "Set", "tuple", "Tuple", "Sequence", "Iterable", "Collection"):
            sl = ann.slice.elts[0] if isinstance(ann.slice, ast.Tuple) and ann.slice.elts else ann.slice
            return _unwrap_ann_type_name(sl)
    return None


def _build_class_field_index(
    base_files: Dict[str, str],
) -> Tuple[Dict[str, List[Tuple[str, str]]], Dict[str, List[str]]]:
    """Scan all classes in `base_files` to index:
    - `cls_colls[ClsName] = [(attr_name, elem_cls_name), ...]`
    - `cls_fields[ClsName] = [field_name, ...]`
    """
    cls_colls: Dict[str, List[Tuple[str, str]]] = {}
    cls_fields: Dict[str, List[str]] = {}
    for src in base_files.values():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            colls = cls_colls.setdefault(node.name, [])
            fields = cls_fields.setdefault(node.name, [])
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.AnnAssign)
                    and isinstance(sub.target, ast.Attribute)
                    and isinstance(sub.target.value, ast.Name)
                    and sub.target.value.id == "self"
                ):
                    aname = sub.target.attr
                    if aname not in fields:
                        fields.append(aname)
                    et = _extract_collection_elem_type(sub.annotation)
                    if et and (aname, et) not in colls:
                        colls.append((aname, et))
                elif isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        if (
                            isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "self"
                            and t.attr not in fields
                        ):
                            fields.append(t.attr)
    return cls_colls, cls_fields


def _stem_match(field_name: str, context_names: Sequence[str]) -> bool:
    """Check if an item field name overlaps morphologically with comprehension/variable names."""
    f = field_name.lower().lstrip("_")
    if len(f) < 3 or f in ("name", "opts", "args", "kwargs", "data", "value", "type"):
        return False
    toks = [t for cn in context_names for t in cn.lower().split("_") if len(t) >= 3]
    for t in toks:
        if f == t or f in t or t in f or (len(f) >= 4 and len(t) >= 4 and f[:4] == t[:4]):
            return True
    return False


def _extract_obj_rel_filter_subgraphs(
    rel_file: str,
    raw_b: bytes,
    ls: List[int],
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
    cls_colls: Dict[str, List[Tuple[str, str]]],
    cls_fields: Dict[str, List[str]],
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Couple typed owner object `obj: OwnerCls = ...` with a `hasattr`-filtered comprehension via cross-class graph."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []

    # 1. Discover typed local objects `var: ClassT = ...` in `fn`
    typed_locals: List[Tuple[str, str, int]] = []
    for st in fn.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            cname = _unwrap_ann_type_name(st.annotation)
            if cname and cname in cls_colls:
                typed_locals.append((st.target.id, cname, st.lineno))

    if not typed_locals:
        return nodes, edges

    alias_boost = 1.25 if symptoms.get("is_alias_filter") else 0.10

    # 2. Find `{x for x in xs if hasattr(x, ...)}` or `[x for x in xs if hasattr(x, ...)]`
    for st in fn.body:
        if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
            continue
        comp = st.value
        if not isinstance(comp, (ast.SetComp, ast.ListComp)) or len(comp.generators) != 1:
            continue
        g0 = comp.generators[0]
        if not (isinstance(g0.target, ast.Name) and len(g0.ifs) == 1):
            continue
        flt = g0.ifs[0]
        if not (
            isinstance(flt, ast.Call)
            and isinstance(flt.func, ast.Name)
            and flt.func.id == "hasattr"
            and len(flt.args) == 2
            and isinstance(flt.args[0], ast.Name)
            and flt.args[0].id == g0.target.id
        ):
            continue

        target_var = st.targets[0].id
        elem_var = g0.target.id
        iter_sp = _expr_byte_span(g0.iter, ls)
        flt_sp = _expr_byte_span(flt, ls)
        if iter_sp is None or flt_sp is None:
            continue
        iter_src = raw_b[iter_sp[0] : iter_sp[1]].decode("utf-8")
        ctx_names = [target_var, elem_var, iter_src]

        # 3. Follow cross-class graph `OwnerCls.<coll_attr> -> ItemCls.<elem_attr>`
        best_path: Optional[Tuple[str, int, str, str]] = None
        for obj_var, owner_cls, obj_ln in typed_locals:
            if obj_ln >= st.lineno:
                continue
            for coll_attr, elem_cls in cls_colls.get(owner_cls, ()):
                for fld in cls_fields.get(elem_cls, ()):
                    if _stem_match(fld, ctx_names):
                        best_path = (obj_var, obj_ln, coll_attr, fld)
                        break
                if best_path is not None:
                    break
            if best_path is not None:
                break

        if best_path is None:
            continue

        obj_var, obj_ln, coll_attr, elem_fld = best_path
        rep_flt = f"{elem_var} in {{_fm_e.{elem_fld} for _fm_e in {obj_var}.{coll_attr}}}"

        owner_nid = next_nid[0]
        next_nid[0] += 1
        flt_nid = next_nid[0]
        next_nid[0] += 1

        owner_drive = 0.25 * fn_sbfl + alias_boost
        owner_node = ProgramGraphNode(
            node_id=owner_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=obj_ln,
            ast_kind="TypedOwnerObject",
            var_name=f"{obj_var}.{coll_attr}->{elem_fld}",
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "obj_rel_membership", "keep", obj_ln, 0, 0, "", 0.0, is_latent=True),
                HypothesisState(
                    1, "obj_rel_membership", "obj_rel_membership_signal",
                    obj_ln, 0, 0, "", owner_drive, is_latent=True,
                ),
            ),
        )
        flt_node = ProgramGraphNode(
            node_id=flt_nid,
            rel_file=rel_file,
            fn_name=fn.name,
            lineno=st.lineno,
            ast_kind="HasattrCompFilter",
            var_name=target_var,
            sbfl_score=fn_sbfl,
            hypotheses=(
                HypothesisState(0, "obj_rel_membership", "keep", st.lineno, flt_sp[0], flt_sp[1], "", 0.0),
                HypothesisState(
                    1, "obj_rel_membership", "replace_hasattr_with_obj_rel_membership",
                    st.lineno, flt_sp[0], flt_sp[1], rep_flt, 0.20 * owner_drive,
                ),
            ),
        )
        j = hp.j_obj_rel
        compat = np.array([[0.0, -0.9 * j], [-0.9 * j, +1.0 * j]], dtype=np.float64)
        nodes.extend([owner_node, flt_node])
        edges.append(CouplingEdge(owner_nid, flt_nid, "OBJ_REL_FILTER", compat))

    return nodes, edges


def _extract_none_guard_resolver(stmt: ast.stmt) -> Optional[Tuple[str, str, str]]:
    """Match `if p is None: ... p = self.<meth>(other) ...` (no `else:` branch).
    Returns `(checked_param, resolver_meth, arg_param)`."""
    if not isinstance(stmt, ast.If) or stmt.orelse:
        return None
    t = stmt.test
    if not (
        isinstance(t, ast.Compare)
        and len(t.ops) == 1
        and isinstance(t.ops[0], ast.Is)
        and isinstance(t.left, ast.Name)
        and len(t.comparators) == 1
        and isinstance(t.comparators[0], ast.Constant)
        and t.comparators[0].value is None
    ):
        return None
    checked = t.left.id
    for sub in stmt.body:
        if (
            isinstance(sub, ast.Assign)
            and len(sub.targets) == 1
            and isinstance(sub.targets[0], ast.Name)
            and sub.targets[0].id == checked
            and isinstance(sub.value, ast.Call)
            and isinstance(sub.value.func, ast.Attribute)
            and isinstance(sub.value.func.value, ast.Name)
            and sub.value.func.value.id == "self"
            and len(sub.value.args) == 1
            and isinstance(sub.value.args[0], ast.Name)
            and not sub.value.keywords
        ):
            return checked, sub.value.func.attr, sub.value.args[0].id
    return None


def _extract_bimap_invariant_subgraphs(
    rel_file: str,
    src: str,
    raw_b: bytes,
    ls: List[int],
    fn: ast.FunctionDef,
    fn_sbfl: float,
    symptoms: Dict[str, Any],
    next_nid: List[int],
    hp: FieldHyperParams,
) -> Tuple[List[ProgramGraphNode], List[CouplingEdge]]:
    """Couple paired optional-arg resolvers (`if p2 is None: p2 = self.f(p1)` + `if p1 is None: p1 = self.g(p2)`)
    to synthesize the missing `else:` bidirectional agreement guard."""
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []

    # Collect parameter names with `None` default
    pos_args = list(fn.args.posonlyargs) + list(fn.args.args)
    defaults = list(fn.args.defaults)
    opt_params: Set[str] = set()
    if defaults:
        for arg, dval in zip(pos_args[-len(defaults) :], defaults):
            if isinstance(dval, ast.Constant) and dval.value is None:
                opt_params.add(arg.arg)
    if len(opt_params) < 2:
        return nodes, edges

    # Find consecutive/paired `if p is None:` resolver blocks in `fn.body`
    resolvers: List[Tuple[ast.If, str, str, str]] = []
    for st in fn.body:
        hit = _extract_none_guard_resolver(st)
        if hit is not None:
            p_chk, meth, p_arg = hit
            if p_chk in opt_params and p_arg in opt_params and p_chk != p_arg:
                resolvers.append((st, p_chk, meth, p_arg))

    if len(resolvers) < 2:
        return nodes, edges

    disagree_boost = (
        1.30 if (symptoms.get("is_did_not_raise") or symptoms.get("is_disagree_val")) else 0.05
    )

    for idx_a in range(len(resolvers)):
        st_a, p2, meth_to_p2, p1 = resolvers[idx_a]
        for idx_b in range(idx_a + 1, len(resolvers)):
            st_b, p1_b, meth_to_p1, p2_b = resolvers[idx_b]
            if not (p1_b == p1 and p2_b == p2):
                continue
            sp_b = _stmt_line_span(raw_b, st_b, ls)
            if sp_b is None:
                continue
            ind = _line_indent(src, st_b.lineno)
            orig_b = raw_b[sp_b[0] : sp_b[1]].decode("utf-8")
            else_block = (
                f"{orig_b}\n"
                f"{ind}else:\n"
                f"{ind}    _fm_r1 = self.{meth_to_p1}({p2})\n"
                f"{ind}    _fm_r2 = self.{meth_to_p2}({p1})\n"
                f"{ind}    if (_fm_r1 is not None and _fm_r1 is not {p1}) or (_fm_r2 is not None and _fm_r2 != {p2}):\n"
                f"{ind}        raise ValueError(f'Arguments {{{p2}!r}} and {{{p1}!r}} do not agree')"
            )

            pair_nid = next_nid[0]
            next_nid[0] += 1
            else_nid = next_nid[0]
            next_nid[0] += 1

            pair_drive = 0.25 * fn_sbfl + disagree_boost
            pair_node = ProgramGraphNode(
                node_id=pair_nid,
                rel_file=rel_file,
                fn_name=fn.name,
                lineno=st_a.lineno,
                ast_kind="DualResolverPair",
                var_name=f"{meth_to_p1}<->{meth_to_p2}",
                sbfl_score=fn_sbfl,
                hypotheses=(
                    HypothesisState(0, "bimap_consistency_guard", "keep", st_a.lineno, 0, 0, "", 0.0, is_latent=True),
                    HypothesisState(
                        1, "bimap_consistency_guard", "bimap_agreement_signal",
                        st_a.lineno, 0, 0, "", pair_drive, is_latent=True,
                    ),
                ),
            )
            else_node = ProgramGraphNode(
                node_id=else_nid,
                rel_file=rel_file,
                fn_name=fn.name,
                lineno=st_b.lineno,
                ast_kind="MissingElseBranch",
                var_name=f"{p1},{p2}",
                sbfl_score=fn_sbfl,
                hypotheses=(
                    HypothesisState(0, "bimap_consistency_guard", "keep", st_b.lineno, sp_b[0], sp_b[1], "", 0.0),
                    HypothesisState(
                        1, "bimap_consistency_guard", "synthesize_bimap_else_guard",
                        st_b.lineno, sp_b[0], sp_b[1], else_block, 0.20 * pair_drive,
                    ),
                ),
            )
            j = hp.j_bimap
            compat = np.array([[0.0, -0.9 * j], [-0.9 * j, +1.0 * j]], dtype=np.float64)
            nodes.extend([pair_node, else_node])
            edges.append(CouplingEdge(pair_nid, else_nid, "BI_MAP_INVARIANT", compat))

    return nodes, edges


def build_program_dependence_graph(
    base_files: Dict[str, str],
    scored_lines: Sequence[Tuple[float, RootCauseSpectrumLine]],
    *,
    raw_out: str = "",
    issue_text: str = "",
    hyperparams: Optional[FieldHyperParams] = None,
    include_single_site_nodes: bool = True,
    max_single_lines: int = 16,
    max_coupled_lines: int = 18,
) -> ProgramDependenceGraph:
    """Build a localized AST/DFG/CFG/API program dependence graph around top SBFL lines."""
    hp = hyperparams or FieldHyperParams()
    symptoms = extract_graph_symptoms(raw_out, issue_text)
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []
    next_nid = [0]

    # Group suspicious lines by file for coupled structural extraction
    by_file_lines: Dict[str, Dict[int, float]] = {}
    for sc, sl in scored_lines[:max_coupled_lines]:
        if sl.rel_file in base_files:
            cur = by_file_lines.setdefault(sl.rel_file, {})
            if sl.lineno not in cur or sc > cur[sl.lineno]:
                cur[sl.lineno] = float(sc)

    cls_colls, cls_fields = _build_class_field_index(base_files)

    for rf, ln_scores in by_file_lines.items():
        src = base_files[rf]
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        if not isinstance(tree, ast.Module):
            continue
        raw_b = src.encode("utf-8")
        ls = _line_byte_starts(raw_b)
        fns = _find_enclosing_functions(tree, set(ln_scores.keys()))
        for fn in fns:
            eln = getattr(fn, "end_lineno", fn.lineno) or fn.lineno
            fn_sbfl = max(
                (sc for ln, sc in ln_scores.items() if fn.lineno <= ln <= eln),
                default=0.5,
            )
            for extractor in (
                lambda: _extract_def_use_ordered_container_subgraphs(
                    rf, src, raw_b, ls, fn, fn_sbfl, symptoms, next_nid, hp
                ),
                lambda: _extract_ctrl_dep_delim_subgraphs(
                    rf, raw_b, ls, fn, fn_sbfl, symptoms, next_nid, hp
                ),
                lambda: _extract_comp_chain_attr_subgraphs(
                    rf, raw_b, ls, fn, fn_sbfl, symptoms, next_nid, hp
                ),
                lambda: _extract_api_dual_roundtrip_subgraphs(
                    rf, src, raw_b, ls, tree, fn, fn_sbfl, symptoms, next_nid, hp
                ),
                lambda: _extract_obj_rel_filter_subgraphs(
                    rf, raw_b, ls, fn, fn_sbfl, symptoms, next_nid, hp, cls_colls, cls_fields
                ),
                lambda: _extract_bimap_invariant_subgraphs(
                    rf, src, raw_b, ls, fn, fn_sbfl, symptoms, next_nid, hp
                ),
            ):
                sn, se = extractor()
                nodes.extend(sn)
                edges.extend(se)

    # Optionally include single-site Level 10 compatibility nodes
    if include_single_site_nodes:
        seen_spans: Set[Tuple[str, int, int, str]] = set()
        for sc, sl in scored_lines[:max_single_lines]:
            src = base_files.get(sl.rel_file)
            if src is None:
                continue
            hyps: List[HypothesisState] = [
                HypothesisState(0, "single_context", "keep", sl.lineno, 0, 0, "", 0.0)
            ]

            def _append_single(role: str, h_ln: int, sb: int, eb: int, op_name: str, rep: str, bonus: float) -> None:
                key = (sl.rel_file, sb, eb, rep)
                if key in seen_spans:
                    return
                seen_spans.add(key)
                hyps.append(
                    HypothesisState(
                        state_id=len(hyps),
                        role=role,
                        op_name=op_name,
                        lineno=h_ln,
                        start_b=sb,
                        end_b=eb,
                        replacement=rep,
                        local_drive=0.40 * float(sc) + bonus,
                    )
                )

            for h_ln, sb, eb, _nidx, op_name, rep in enumerate_context_hunks_for_line(
                src, sl.lineno, allow_method_swap=True, allow_str_regex_pred=True
            ):
                _append_single("single_context", h_ln, sb, eb, op_name, rep, 0.35)
            for h_ln, sb, eb, _nidx, op_name, rep in enumerate_block_hunks_for_line(
                src, sl.lineno, allow_reorder_scope=True, allow_guard_synth=True
            ):
                _append_single("single_block", h_ln, sb, eb, op_name, rep, 0.25)
            for h_ln, sb, eb, _nidx, op_name, rep in enumerate_line_hunks(
                src, {sl.lineno}, include_int_shifts=False
            )[:4]:
                _append_single("single_expr", h_ln, sb, eb, op_name, rep, 0.15)

            if len(hyps) > 1:
                nid = next_nid[0]
                next_nid[0] += 1
                nodes.append(
                    ProgramGraphNode(
                        node_id=nid,
                        rel_file=sl.rel_file,
                        fn_name=sl.fn_name,
                        lineno=sl.lineno,
                        ast_kind="SingleLineSite",
                        var_name="",
                        sbfl_score=float(sc),
                        hypotheses=tuple(hyps),
                    )
                )

    # Add symmetric SPAN_CONFLICT repulsion edges between any two non-latent nodes
    # whose active edit byte spans overlap in the same file.
    n_nodes = len(nodes)
    for i in range(n_nodes):
        ni = nodes[i]
        spans_i = [(h.state_id, h.start_b, h.end_b) for h in ni.hypotheses if h.state_id > 0 and not h.is_latent]
        if not spans_i:
            continue
        for j in range(i + 1, n_nodes):
            nj = nodes[j]
            if nj.rel_file != ni.rel_file:
                continue
            spans_j = [(h.state_id, h.start_b, h.end_b) for h in nj.hypotheses if h.state_id > 0 and not h.is_latent]
            if not spans_j:
                continue
            mat = np.zeros((len(ni.hypotheses), len(nj.hypotheses)), dtype=np.float64)
            has_conflict = False
            for si, sbi, ebi in spans_i:
                for sj, sbj, ebj in spans_j:
                    if not (ebi <= sbj or sbi >= ebj):
                        mat[si, sj] = -hp.j_conflict
                        has_conflict = True
            if has_conflict:
                edges.append(CouplingEdge(ni.node_id, nj.node_id, "SPAN_CONFLICT", mat))

    return ProgramDependenceGraph(nodes=nodes, edges=edges, base_files=base_files, symptom_tags=symptoms)


# ---------------------------------------------------------------------------
# 4. CodeEnergyField: Continuous Non-Ordered Potts/Hopfield Relaxation Engine
# ---------------------------------------------------------------------------


def _softmax(v: NDArray[np.float64]) -> NDArray[np.float64]:
    m = float(np.max(v))
    ex = np.exp(np.clip(v - m, -50.0, 50.0))
    return ex / max(float(np.sum(ex)), 1e-18)


class CodeEnergyField:
    """Continuous coupled Potts/Hopfield energy field over a ProgramDependenceGraph.

    Integrates a real `LivingField` cortex + zero-backprop `PlasticBridgeState`
    for role neuromodulation and multi-attractor fatigue switching.
    """

    def __init__(
        self,
        graph: ProgramDependenceGraph,
        *,
        hyperparams: Optional[FieldHyperParams] = None,
        seed: int = 0,
        cortex_dim: int = 48,
    ) -> None:
        self.graph = graph
        self.hp = hyperparams or FieldHyperParams()
        self.n_nodes = len(graph.nodes)
        self.id_to_idx: Dict[int, int] = {n.node_id: i for i, n in enumerate(graph.nodes)}

        # Precompute adjacency list of (neighbor_idx, edge_type, J_mat_for_i)
        self.adj: List[List[Tuple[int, str, NDArray[np.float64]]]] = [[] for _ in range(self.n_nodes)]
        for e in graph.edges:
            if e.src_id in self.id_to_idx and e.dst_id in self.id_to_idx:
                i = self.id_to_idx[e.src_id]
                j = self.id_to_idx[e.dst_id]
                self.adj[i].append((j, e.edge_type, e.compat_matrix))
                self.adj[j].append((i, e.edge_type, e.compat_matrix.T))

        # Configurational fatigue history: list of previously tried active state dicts
        self.rejected_configs: List[Dict[int, int]] = []
        self.node_fatigue: List[NDArray[np.float64]] = [
            np.zeros(len(n.hypotheses), dtype=np.float64) for n in graph.nodes
        ]

        # Native LivingField cortex + zero-backprop error-orthogonal role bridge
        params = replace(ADAPTIVE_PARAMS, tau_q=0.45, q0_rel=0.35)
        self.living_field, self.living_state = LivingField.random(
            seed + 101, size=cortex_dim, mode="adaptive_tag", params=params
        )
        self.bp = BridgeParams(
            eta_sens=2.4, eta_gen=3.2, c_floor_sens=0.65, c_floor_gen=0.50, gamma_c=0.90
        )
        rng = np.random.default_rng(seed + 409)
        self.d_sym = 8
        self.b_sym = rng.normal(0.0, 1.0 / np.sqrt(float(self.d_sym)), size=(cortex_dim, self.d_sym))
        self.p_role = PlasticBridgeState.zeros(
            len(COUPLED_ROLES), cortex_dim, theta_init=0.22, dtype=np.float64
        )
        self._last_cortex_x: NDArray[np.float64] = self.living_state.x.copy()

    def _symptom_vector(self) -> NDArray[np.float64]:
        st = self.graph.symptom_tags
        ec = self.graph.edge_counts()
        return np.array(
            [
                1.0 if st.get("is_attr_err") else 0.0,
                1.0 if st.get("is_did_not_raise") else 0.0,
                1.0 if st.get("is_order_mismatch") else 0.0,
                1.0 if st.get("is_delim_wrap") else 0.0,
                1.0 if st.get("is_canonical") else 0.0,
                min(1.0, ec.get("DEF_USE", 0) / 2.0),
                min(1.0, ec.get("CTRL_DEP", 0) / 2.0),
                min(1.0, (ec.get("COMP_CHAIN", 0) + ec.get("API_DUAL", 0)) / 2.0),
            ],
            dtype=np.float64,
        )

    def settle_living_modulation(self) -> NDArray[np.float64]:
        """Settle LivingField cortex on graph symptoms and read out role neuromodulation."""
        sym = self._symptom_vector()
        drive = np.tanh(self.b_sym @ sym)
        x = self.living_state.x.copy()
        for _ in range(4):
            x = np.tanh(0.55 * x + 0.45 * drive)
        self.living_state.x[:] = x
        self._last_cortex_x = x.copy()
        denom = max(1.0, float(np.linalg.norm(x)) + 1.0)
        return (self.p_role.effective() @ x) / denom

    def update_role_plasticity(self, solved_roles: Sequence[str], *, lr: float = 0.16) -> None:
        """Zero-backprop error-orthogonal plastic update on solved hypothesis roles."""
        if not solved_roles:
            return
        tgt = np.zeros(len(COUPLED_ROLES), dtype=np.float64)
        for r in solved_roles:
            if r in COUPLED_ROLE_TO_IDX:
                tgt[COUPLED_ROLE_TO_IDX[r]] = 1.0
        nrm = float(np.linalg.norm(tgt))
        if nrm <= 1e-8:
            return
        tgt = tgt / nrm
        pre_x = self._last_cortex_x
        pred = (self.p_role.effective() @ pre_x) / max(1.0, float(np.linalg.norm(pre_x)) + 1.0)
        err = tgt - pred
        step_error_orthogonal_bridge(
            self.p_role, pre_x, err, dt=0.1, eta=lr * 12.0, c_floor=0.50, adaptive=True, params=self.bp
        )

    def compute_energy(
        self,
        activations: Sequence[NDArray[np.float64]],
        *,
        enable_coupling: bool = True,
        role_mod: Optional[NDArray[np.float64]] = None,
    ) -> EnergyBreakdown:
        """Evaluate exact global Potts/Hopfield energy E(a) = E_local + E_coupled + E_par + E_conf."""
        e_local = 0.0
        e_par = 0.0
        e_coupled = 0.0
        e_conf = 0.0

        for i, node in enumerate(self.graph.nodes):
            ai = activations[i]
            h_vec = np.array([h.local_drive for h in node.hypotheses], dtype=np.float64)
            if role_mod is not None:
                for k, h in enumerate(node.hypotheses):
                    if k > 0 and h.role in COUPLED_ROLE_TO_IDX:
                        h_vec[k] += self.hp.lf_gain * float(role_mod[COUPLED_ROLE_TO_IDX[h.role]])
            h_vec = h_vec - self.node_fatigue[i]
            e_local -= float(np.dot(h_vec, ai))
            e_par += self.hp.lambda_parsimony * float(1.0 - ai[0])

        for e in self.graph.edges:
            if e.src_id not in self.id_to_idx or e.dst_id not in self.id_to_idx:
                continue
            i = self.id_to_idx[e.src_id]
            j = self.id_to_idx[e.dst_id]
            term = -float(activations[i] @ e.compat_matrix @ activations[j])
            if e.edge_type == "SPAN_CONFLICT":
                e_conf += term
            elif enable_coupling:
                e_coupled += term

        total = e_local + e_coupled + e_par + e_conf
        return EnergyBreakdown(
            total=total, local=e_local, coupled=e_coupled, parsimony=e_par, conflict=e_conf
        )

    def _effective_field(
        self,
        activations: Sequence[NDArray[np.float64]],
        *,
        enable_coupling: bool,
        role_mod: Optional[NDArray[np.float64]],
    ) -> List[NDArray[np.float64]]:
        """Compute local effective field -dE/da_i for every node in parallel."""
        fields: List[NDArray[np.float64]] = []
        for i, node in enumerate(self.graph.nodes):
            fi = np.array([h.local_drive for h in node.hypotheses], dtype=np.float64)
            if role_mod is not None:
                for k, h in enumerate(node.hypotheses):
                    if k > 0 and h.role in COUPLED_ROLE_TO_IDX:
                        fi[k] += self.hp.lf_gain * float(role_mod[COUPLED_ROLE_TO_IDX[h.role]])
            fi[1:] -= self.hp.lambda_parsimony
            fi -= self.node_fatigue[i]
            for j, etype, jmat in self.adj[i]:
                if etype == "SPAN_CONFLICT" or enable_coupling:
                    fi = fi + (jmat @ activations[j])
            fields.append(fi)
        return fields

    def apply_attractor_fatigue(
        self,
        chosen_states: Sequence[int],
        *,
        strength: Optional[float] = None,
    ) -> None:
        """Apply local habituation/fatigue to a rejected attractor so the next relaxation switches basins."""
        s = self.hp.fatigue_strength if strength is None else float(strength)
        active = {i: int(st) for i, st in enumerate(chosen_states) if int(st) > 0}
        if not active:
            return
        self.rejected_configs.append(active)
        # Distribute fatigue across active nodes proportional to cluster size so
        # coupled clusters jump out together cleanly.
        per_node = s / max(1.0, float(len(active)) ** 0.5)
        for i, st in active.items():
            self.node_fatigue[i][st] += per_node

    def materialize_states(
        self, chosen_states: Sequence[int]
    ) -> Tuple[Tuple[AstHunk, ...], Tuple[str, ...], Tuple[str, ...], bool]:
        """Materialize a settled attractor configuration into an atomic multi-hunk patch."""
        hunks: List[AstHunk] = []
        roles: List[str] = []
        ops: List[str] = []
        for i, st in enumerate(chosen_states):
            if st <= 0:
                continue
            node = self.graph.nodes[i]
            hyp = node.hypotheses[st]
            if hyp.role not in roles:
                roles.append(hyp.role)
            if hyp.is_latent:
                continue
            ops.append(hyp.op_name)
            hunks.append(
                AstHunk(
                    rel_file=node.rel_file,
                    lineno=hyp.lineno,
                    start_b=hyp.start_b,
                    end_b=hyp.end_b,
                    node_idx=node.node_id,
                    op_name=hyp.op_name,
                    replacement=hyp.replacement,
                )
            )

        if not hunks:
            return (), tuple(roles), (), True

        # Atomic syntax validation across all touched files
        by_file: Dict[str, List[Tuple[int, int, str]]] = {}
        for h in hunks:
            by_file.setdefault(h.rel_file, []).append((h.start_b, h.end_b, h.replacement))

        syntax_ok = True
        for rf, spans in by_file.items():
            base_src = self.graph.base_files.get(rf)
            if base_src is None:
                syntax_ok = False
                break
            rendered = apply_surgical_hunks(base_src, spans)
            if rendered is None:
                syntax_ok = False
                break
            try:
                ast.parse(rendered)
            except SyntaxError:
                syntax_ok = False
                break

        return tuple(hunks), tuple(roles), tuple(ops), syntax_ok

    def _precompute_base_fields(
        self, role_mod: Optional[NDArray[np.float64]]
    ) -> List[NDArray[np.float64]]:
        """Loop-invariant per-node base drive vectors (bootstrapped via Level 12 self-opt)."""
        base_h: List[NDArray[np.float64]] = []
        for i, node in enumerate(self.graph.nodes):
            fi = np.array([h.local_drive for h in node.hypotheses], dtype=np.float64)
            if role_mod is not None:
                for k, h in enumerate(node.hypotheses):
                    if k > 0 and h.role in COUPLED_ROLE_TO_IDX:
                        fi[k] += self.hp.lf_gain * float(role_mod[COUPLED_ROLE_TO_IDX[h.role]])
            fi -= self.node_fatigue[i]
            base_h.append(fi)
        return base_h

    def relax(
        self,
        *,
        enable_coupling: bool = True,
        use_living_modulation: bool = True,
        init_noise_std: float = 0.0,
        seed: int = 0,
    ) -> RelaxationResult:
        """Run non-ordered continuous mean-field relaxation to settle into a low-energy attractor."""
        if self.n_nodes == 0:
            z = EnergyBreakdown(0.0, 0.0, 0.0, 0.0, 0.0)
            return RelaxationResult((), z, (), (), (), (), (0.0,), 0, True)

        role_mod = self.settle_living_modulation() if use_living_modulation else None
        rng = np.random.default_rng(seed)
        base_h = self._precompute_base_fields(role_mod)
        lam = self.hp.lambda_parsimony

        # Initialize potentials near local drives (symmetrically across all nodes)
        eff_base: List[NDArray[np.float64]] = []
        u: List[NDArray[np.float64]] = []
        for i in range(self.n_nodes):
            eb = base_h[i].copy()
            eb[1:] -= lam
            eff_base.append(eb)
            ui = eb * 0.25
            if init_noise_std > 0.0:
                ui = ui + rng.normal(0.0, init_noise_std, size=ui.shape)
            u.append(ui)

        a: List[NDArray[np.float64]] = [_softmax(self.hp.beta_start * ui) for ui in u]
        traj: List[float] = [
            self.compute_energy(a, enable_coupling=enable_coupling, role_mod=role_mod).total
        ]

        n_steps = max(1, int(self.hp.n_steps))
        alpha = min(0.95, max(0.02, self.hp.dt / max(1e-6, self.hp.tau)))
        one_m_alpha = 1.0 - alpha
        converged = n_steps

        # Pre-filter active adjacency edges once outside the annealing loop
        active_adj = [
            [(j, jmat) for j, etype, jmat in self.adj[i] if etype == "SPAN_CONFLICT" or enable_coupling]
            for i in range(self.n_nodes)
        ]

        for step in range(n_steps):
            frac = step / max(1, n_steps - 1)
            beta = self.hp.beta_start + (self.hp.beta_end - self.hp.beta_start) * (frac ** 1.3)
            max_delta = 0.0
            new_a: List[NDArray[np.float64]] = []
            for i in range(self.n_nodes):
                fi = eff_base[i]
                nbrs = active_adj[i]
                if nbrs:
                    fi = fi.copy()
                    for j, jmat in nbrs:
                        fi += jmat @ a[j]
                u[i] = one_m_alpha * u[i] + alpha * fi
                ai = _softmax(beta * u[i])
                d = float(np.max(np.abs(ai - a[i])))
                if d > max_delta:
                    max_delta = d
                new_a.append(ai)
            a = new_a
            if step >= 8 and max_delta < 1e-5:
                converged = step + 1
                break

        traj.append(self.compute_energy(a, enable_coupling=enable_coupling, role_mod=role_mod).total)

        # Discrete readout from converged continuous attractor
        chosen = tuple(int(np.argmax(ai)) for ai in a)
        # Evaluate discrete one-hot energy too (exact attractor energy)
        one_hot = []
        for i, st in enumerate(chosen):
            v = np.zeros(len(self.graph.nodes[i].hypotheses), dtype=np.float64)
            v[st] = 1.0
            one_hot.append(v)
        final_eb = self.compute_energy(one_hot, enable_coupling=enable_coupling, role_mod=role_mod)
        active_ids = tuple(
            self.graph.nodes[i].node_id for i, st in enumerate(chosen) if st > 0
        )
        hunks, roles, ops, syntax_ok = self.materialize_states(chosen)
        return RelaxationResult(
            chosen_states=chosen,
            energy=final_eb,
            active_node_ids=active_ids,
            hunks=hunks,
            roles_used=roles,
            ops_used=ops,
            trajectory_energies=tuple(traj),
            converged_steps=converged,
            syntax_valid=syntax_ok,
        )

    def sample_attractors(
        self,
        max_attractors: int = 6,
        *,
        enable_coupling: bool = True,
        use_living_modulation: bool = True,
    ) -> List[RelaxationResult]:
        """Sequentially harvest distinct coherent attractors via fatigue-driven basin switching."""
        out: List[RelaxationResult] = []
        seen_hunk_keys: Set[Tuple[Tuple[str, int, int, str], ...]] = set()
        for k in range(max_attractors):
            res = self.relax(
                enable_coupling=enable_coupling,
                use_living_modulation=use_living_modulation,
                init_noise_std=0.0 if k == 0 else 0.03,
                seed=k,
            )
            if not res.hunks:
                break
            hk = tuple(sorted((h.rel_file, h.start_b, h.end_b, h.replacement) for h in res.hunks))
            if hk not in seen_hunk_keys:
                seen_hunk_keys.add(hk)
                out.append(res)
            self.apply_attractor_fatigue(res.chosen_states)
        return out
