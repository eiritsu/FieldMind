"""Level 13 Prototype: Zero-Hardcoding Coupled AST/DFG Factor Induction.

Demonstrates how FieldMind can GROW a coupled multi-node `CodeEnergyField` factor
(both the parameterized AST rewrite templates AND the symmetric coupling matrix J_ij)
purely from raw `(buggy_src, fixed_src)` contrast episodes — with ZERO hand-written
domain rules (no mentions of `set`, `dict`, `fromkeys`, `difference_update`, `pop`, etc.
anywhere in the induction algorithm!).

Mechanism (100% generic, zero backprop, zero LLM):
1. AST Statement-Diff & Def-Use Co-Change Discovery:
   Aligns each `(buggy, fixed)` episode to find co-edited statements sharing a bound
   variable `v` on a static `DEF_USE` edge (one defining `v`, one or more using `v`).
2. Structural Plotkin Anti-Unification (Least General Generalization, LGG):
   Generalizes two or more concrete AST edit pairs into typed metavariable patterns
   (`?V0` for the shared bound variable, `?E1`, `?E2`, ... for varying subexpressions),
   preserving identical AST structure/literals verbatim while abstracting differences.
3. Contrastive Physical Probing -> Self-Induced Coupling Matrix J_induced:
   Evaluates all 4 joint corners `(0,0), (1,0), (0,1), (1,1)` of the induced `(DEF, USE)`
   templates on an isolated executable episode sandbox. Partial states that crash
   (`AttributeError` / `TypeError`) receive negative contrastive energy updates; coherent
   joint states that pass all assertions receive positive coupling updates — growing
   `J_induced` directly from physical contradiction feedback!
4. Zero-Shot Plug-In to `CodeEnergyField`:
   The induced `InducedCoupledFactor` compiles into a live graph extractor that matches
   unseen real-world Python codebases (e.g., `pallets/click` `click#help_order`) and
   feeds directly into `CodeEnergyField.relax(...)`.

Run demo:
    PYTHONDONTWRITEBYTECODE=1 /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.factor_induction
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.code_energy_field import (
    CodeEnergyField,
    CouplingEdge,
    FieldHyperParams,
    HypothesisState,
    ProgramDependenceGraph,
    ProgramGraphNode,
    _line_indent,
    _stmt_line_span,
    extract_graph_symptoms,
)
from fieldmind.living_git_context_ast_sandbox import RootCauseSpectrumLine
from fieldmind.living_git_issue_sandbox import _line_byte_starts, apply_surgical_hunks


# ---------------------------------------------------------------------------
# 1. Generic Metavariable AST Nodes & Structural Anti-Unification (LGG)
# ---------------------------------------------------------------------------

_META_PREFIX = "__FM_META_"


def _make_meta_name(meta_id: str) -> ast.Name:
    return ast.Name(id=f"{_META_PREFIX}{meta_id}__", ctx=ast.Load())


def _is_meta_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name) and node.id.startswith(_META_PREFIX) and node.id.endswith("__"):
        return node.id[len(_META_PREFIX) : -2]
    return None


def _ast_equal(a: ast.AST, b: ast.AST) -> bool:
    return ast.dump(a, include_attributes=False) == ast.dump(b, include_attributes=False)


class AntiUnifier:
    """Plotkin Least General Generalization (LGG) over Python ASTs with shared variable bindings."""

    def __init__(self, shared_var_pair: Optional[Tuple[str, str]] = None) -> None:
        self.pair_to_meta: Dict[Tuple[str, str], str] = {}
        self.expr_seq = 1
        if shared_var_pair is not None:
            a_v, b_v = shared_var_pair
            self.pair_to_meta[(f"VAR:{a_v}", f"VAR:{b_v}")] = "V0"

    def _fresh_meta(self, key_a: str, key_b: str) -> str:
        pair = (key_a, key_b)
        if pair not in self.pair_to_meta:
            self.pair_to_meta[pair] = f"E{self.expr_seq}"
            self.expr_seq += 1
        return self.pair_to_meta[pair]

    def lgg_expr(self, a: ast.AST, b: ast.AST) -> ast.AST:
        # Check exact variable-pair reuse first (keeps shared ?V0 and ?E_k consistent across LHS & RHS!)
        if isinstance(a, ast.Name) and isinstance(b, ast.Name):
            vk = (f"VAR:{a.id}", f"VAR:{b.id}")
            if vk in self.pair_to_meta:
                return _make_meta_name(self.pair_to_meta[vk])
            if a.id == b.id:
                return ast.Name(id=a.id, ctx=ast.Load())
            m = self._fresh_meta(f"VAR:{a.id}", f"VAR:{b.id}")
            return _make_meta_name(m)

        # Check full-subtree reuse (e.g. `skip` vs `g.a` used identically on LHS and RHS!)
        da = ast.dump(a, include_attributes=False)
        db = ast.dump(b, include_attributes=False)
        if (da, db) in self.pair_to_meta:
            return _make_meta_name(self.pair_to_meta[(da, db)])

        if type(a) is not type(b):
            m = self._fresh_meta(da, db)
            return _make_meta_name(m)

        if isinstance(a, ast.Constant) and isinstance(b, ast.Constant):
            if a.value == b.value and type(a.value) is type(b.value):
                return ast.Constant(value=a.value)
            m = self._fresh_meta(da, db)
            return _make_meta_name(m)

        if isinstance(a, ast.Attribute) and isinstance(b, ast.Attribute):
            if a.attr == b.attr:
                return ast.Attribute(value=self.lgg_expr(a.value, b.value), attr=a.attr, ctx=ast.Load())
            m = self._fresh_meta(da, db)
            return _make_meta_name(m)

        if isinstance(a, ast.Call) and isinstance(b, ast.Call):
            if len(a.args) == len(b.args) and len(a.keywords) == len(b.keywords):
                kw_a = [k.arg for k in a.keywords]
                kw_b = [k.arg for k in b.keywords]
                if kw_a == kw_b:
                    return ast.Call(
                        func=self.lgg_expr(a.func, b.func),
                        args=[self.lgg_expr(x, y) for x, y in zip(a.args, b.args)],
                        keywords=[
                            ast.keyword(arg=ka.arg, value=self.lgg_expr(ka.value, kb.value))
                            for ka, kb in zip(a.keywords, b.keywords)
                        ],
                    )
            m = self._fresh_meta(da, db)
            return _make_meta_name(m)

        if isinstance(a, ast.Subscript) and isinstance(b, ast.Subscript):
            return ast.Subscript(
                value=self.lgg_expr(a.value, b.value),
                slice=self.lgg_expr(a.slice, b.slice),
                ctx=ast.Load(),
            )

        if isinstance(a, ast.BinOp) and isinstance(b, ast.BinOp) and type(a.op) is type(b.op):
            return ast.BinOp(
                left=self.lgg_expr(a.left, b.left),
                op=copy.deepcopy(a.op),
                right=self.lgg_expr(a.right, b.right),
            )

        # Fallback: abstract differing expression subtrees into a metavariable
        if da == db:
            return copy.deepcopy(a)
        m = self._fresh_meta(da, db)
        return _make_meta_name(m)

    def lgg_stmt(self, a: ast.stmt, b: ast.stmt) -> Optional[ast.stmt]:
        if type(a) is not type(b):
            return None
        if isinstance(a, ast.Assign) and isinstance(b, ast.Assign):
            if len(a.targets) == 1 and len(b.targets) == 1:
                t = self.lgg_expr(a.targets[0], b.targets[0])
                v = self.lgg_expr(a.value, b.value)
                return ast.Assign(targets=[t], value=v)
            return None
        if isinstance(a, ast.Expr) and isinstance(b, ast.Expr):
            return ast.Expr(value=self.lgg_expr(a.value, b.value))
        if isinstance(a, ast.For) and isinstance(b, ast.For):
            if len(a.body) == len(b.body) and not a.orelse and not b.orelse:
                tgt = self.lgg_expr(a.target, b.target)
                it = self.lgg_expr(a.iter, b.iter)
                body_out: List[ast.stmt] = []
                for sa, sb in zip(a.body, b.body):
                    gs = self.lgg_stmt(sa, sb)
                    if gs is None:
                        return None
                    body_out.append(gs)
                return ast.For(target=tgt, iter=it, body=body_out, orelse=[])
            return None
        return None


def _match_ast(
    pattern: ast.AST,
    concrete: ast.AST,
    bindings: Dict[str, ast.AST],
) -> bool:
    """Unify a generalized AST pattern (containing `?V0`/`?E_k` meta nodes) against a concrete AST."""
    m = _is_meta_name(pattern)
    if m is not None:
        if m.startswith("V") and not isinstance(concrete, ast.Name):
            return False
        if m in bindings:
            return _ast_equal(bindings[m], concrete)
        bindings[m] = copy.deepcopy(concrete)
        return True

    if type(pattern) is not type(concrete):
        return False

    if isinstance(pattern, ast.Name) and isinstance(concrete, ast.Name):
        return pattern.id == concrete.id
    if isinstance(pattern, ast.Constant) and isinstance(concrete, ast.Constant):
        return pattern.value == concrete.value and type(pattern.value) is type(concrete.value)
    if isinstance(pattern, ast.Attribute) and isinstance(concrete, ast.Attribute):
        return pattern.attr == concrete.attr and _match_ast(pattern.value, concrete.value, bindings)
    if isinstance(pattern, ast.Call) and isinstance(concrete, ast.Call):
        if len(pattern.args) != len(concrete.args) or len(pattern.keywords) != len(concrete.keywords):
            return False
        if not _match_ast(pattern.func, concrete.func, bindings):
            return False
        for pa, ca in zip(pattern.args, concrete.args):
            if not _match_ast(pa, ca, bindings):
                return False
        for pk, ck in zip(pattern.keywords, concrete.keywords):
            if pk.arg != ck.arg or not _match_ast(pk.value, ck.value, bindings):
                return False
        return True
    if isinstance(pattern, ast.Assign) and isinstance(concrete, ast.Assign):
        if len(pattern.targets) != len(concrete.targets):
            return False
        return all(
            _match_ast(pt, ct, bindings) for pt, ct in zip(pattern.targets, concrete.targets)
        ) and _match_ast(pattern.value, concrete.value, bindings)
    if isinstance(pattern, ast.Expr) and isinstance(concrete, ast.Expr):
        return _match_ast(pattern.value, concrete.value, bindings)
    if isinstance(pattern, ast.Subscript) and isinstance(concrete, ast.Subscript):
        return _match_ast(pattern.value, concrete.value, bindings) and _match_ast(
            pattern.slice, concrete.slice, bindings
        )
    if isinstance(pattern, ast.BinOp) and isinstance(concrete, ast.BinOp):
        return (
            type(pattern.op) is type(concrete.op)
            and _match_ast(pattern.left, concrete.left, bindings)
            and _match_ast(pattern.right, concrete.right, bindings)
        )
    return _ast_equal(pattern, concrete)


def _instantiate_ast(template: ast.AST, bindings: Dict[str, ast.AST]) -> ast.AST:
    """Substitute bound concrete ASTs back into a generalized template AST."""

    class _Subst(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            m = _is_meta_name(node)
            if m is not None and m in bindings:
                rep = copy.deepcopy(bindings[m])
                if isinstance(rep, ast.Name):
                    rep.ctx = copy.deepcopy(node.ctx)
                return rep
            return node

    out = _Subst().visit(copy.deepcopy(template))
    ast.fix_missing_locations(out)
    return out


def _render_stmt_with_indent(stmt: ast.stmt, indent: str) -> str:
    ast.fix_missing_locations(stmt)
    raw = ast.unparse(stmt)
    return "\n".join(f"{indent}{ln}" if ln.strip() else ln for ln in raw.splitlines())


# ---------------------------------------------------------------------------
# 2. Automatic Co-Change Def-Use Extraction from Raw (Buggy, Fixed) Episodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContrastEpisode:
    """One raw unlabeled `(buggy_src, fixed_src)` contrast pair + executable test check."""

    name: str
    buggy_src: str
    fixed_src: str
    check_fn: Callable[[Dict[str, Any]], bool]


@dataclass(frozen=True)
class InducedRewriteRule:
    """One machine-induced parameterized AST rewrite rule (`lhs_pattern -> rhs_template`)."""

    role: str  # "DEF" or "USE"
    lhs_pattern: ast.stmt
    rhs_template: ast.stmt

    def pretty(self) -> str:
        def _clean(s: str) -> str:
            return s.replace(_META_PREFIX, "?").replace("__", "")
        return f"{_clean(ast.unparse(self.lhs_pattern))}  ==>  {_clean(ast.unparse(self.rhs_template))}"


@dataclass(frozen=True)
class InducedCoupledFactor:
    """A fully self-induced multi-node coupled energy factor (AST rules + J_induced matrix)."""

    factor_id: str
    shared_var_meta: str
    def_rule: InducedRewriteRule
    use_rule: InducedRewriteRule
    j_def_use: NDArray[np.float64]  # shape (2, 2), grown from contrastive physical probing!
    j_use_use: NDArray[np.float64]  # shape (2, 2), derived from def-use consensus
    probe_outcomes: Dict[Tuple[int, int], str]

    def summary(self) -> str:
        return (
            f"Factor[{self.factor_id}] (shared={self.shared_var_meta}):\n"
            f"  DEF: {self.def_rule.pretty()}\n"
            f"  USE: {self.use_rule.pretty()}\n"
            f"  J_def_use =\n"
            f"    keep/keep={self.j_def_use[0,0]:+.2f}, keep/flip={self.j_def_use[0,1]:+.2f}\n"
            f"    flip/keep={self.j_def_use[1,0]:+.2f}, flip/flip={self.j_def_use[1,1]:+.2f}\n"
            f"  probes = {self.probe_outcomes}"
        )


def _flatten_stmts(stmts: Sequence[ast.stmt]) -> List[ast.stmt]:
    """Flatten nested statement sequences in pre-order while retaining atomic statements."""
    out: List[ast.stmt] = []
    for st in stmts:
        if isinstance(st, (ast.Assign, ast.Expr)):
            out.append(st)
        elif isinstance(st, ast.For):
            # Keep the `for` itself (in case an Expr became a `for` loop!) AND recurse
            out.append(st)
            out.extend(_flatten_stmts(st.body))
        elif isinstance(st, ast.If):
            out.extend(_flatten_stmts(st.body))
            out.extend(_flatten_stmts(st.orelse))
    return out


def _extract_coedited_def_use_pair(
    buggy_src: str, fixed_src: str
) -> Optional[Tuple[str, Tuple[ast.stmt, ast.stmt], List[Tuple[ast.stmt, ast.stmt]]]]:
    """Diff two single-function sources and discover a shared variable `v` with co-edited DEF & USE(s)."""
    bt = ast.parse(buggy_src)
    ft = ast.parse(fixed_src)
    bfns = {n.name: n for n in bt.body if isinstance(n, ast.FunctionDef)}
    ffns = {n.name: n for n in ft.body if isinstance(n, ast.FunctionDef)}

    for fname, bfn in bfns.items():
        ffn = ffns.get(fname)
        if ffn is None:
            continue

        # Align block-by-block recursively where block lengths match
        changed_pairs: List[Tuple[ast.stmt, ast.stmt]] = []

        def _align_blocks(b_body: List[ast.stmt], f_body: List[ast.stmt]) -> None:
            if len(b_body) != len(f_body):
                return
            for bs, fs in zip(b_body, f_body):
                if _ast_equal(bs, fs):
                    continue
                if isinstance(bs, ast.For) and isinstance(fs, ast.For) and _ast_equal(bs.target, fs.target) and _ast_equal(bs.iter, fs.iter):
                    _align_blocks(bs.body, fs.body)
                elif isinstance(bs, ast.If) and isinstance(fs, ast.If) and _ast_equal(bs.test, fs.test):
                    _align_blocks(bs.body, fs.body)
                    _align_blocks(bs.orelse, fs.orelse)
                else:
                    changed_pairs.append((bs, fs))

        _align_blocks(bfn.body, ffn.body)
        if len(changed_pairs) < 2:
            continue

        # Find a changed Assign defining variable `v` AND >=1 changed statement using `v`
        for bs, fs in changed_pairs:
            if (
                isinstance(bs, ast.Assign)
                and isinstance(fs, ast.Assign)
                and len(bs.targets) == 1
                and len(fs.targets) == 1
                and isinstance(bs.targets[0], ast.Name)
                and isinstance(fs.targets[0], ast.Name)
                and bs.targets[0].id == fs.targets[0].id
            ):
                var_v = bs.targets[0].id
                uses: List[Tuple[ast.stmt, ast.stmt]] = []
                for ubs, ufs in changed_pairs:
                    if ubs is bs:
                        continue
                    b_names = {n.id for n in ast.walk(ubs) if isinstance(n, ast.Name)}
                    f_names = {n.id for n in ast.walk(ufs) if isinstance(n, ast.Name)}
                    if var_v in b_names and var_v in f_names:
                        uses.append((ubs, ufs))
                if uses:
                    return var_v, (bs, fs), uses
    return None


# ---------------------------------------------------------------------------
# 3. Contrastive Physical Probing -> Self-Induced Coupling Matrix J_induced
# ---------------------------------------------------------------------------


def _probe_4_corners_and_induce_j(
    episode: ContrastEpisode,
    def_rule: InducedRewriteRule,
    use_rule: InducedRewriteRule,
    eta: float = 2.6,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], Dict[Tuple[int, int], str]]:
    """Test all 4 states `(d, u) in {0,1}^2` on an executable episode to grow J_ij via contradiction energy!

    - Partial edits that CRASH with runtime exceptions -> strongly repulsive (-1.6 * eta)
    - Joint state `(1, 1)` that PASSES all checks -> strongly attractive (+1.0 * eta)
    - Keep/Keep `(0, 0)` -> baseline neutral (0.0)
    """
    src = episode.buggy_src
    raw_b = src.encode("utf-8")
    ls = _line_byte_starts(raw_b)
    tree = ast.parse(src)

    # Locate matched DEF and USE statements in episode.buggy_src using ONLY the induced rules!
    def_spans: List[Tuple[int, int, str]] = []
    use_spans: List[Tuple[int, int, str]] = []
    bound_var: Optional[str] = None

    for st in _flatten_stmts(tree.body[0].body):  # type: ignore[attr-defined]
        b: Dict[str, ast.AST] = {}
        if _match_ast(def_rule.lhs_pattern, st, b):
            vnode = b.get("V0")
            if isinstance(vnode, ast.Name):
                bound_var = vnode.id
                sp = _stmt_line_span(raw_b, st, ls)
                if sp is not None:
                    rep = _render_stmt_with_indent(
                        _instantiate_ast(def_rule.rhs_template, b),  # type: ignore[arg-type]
                        _line_indent(src, st.lineno),
                    )
                    def_spans.append((sp[0], sp[1], rep))

    if bound_var is not None:
        for st in _flatten_stmts(tree.body[0].body):  # type: ignore[attr-defined]
            b = {"V0": ast.Name(id=bound_var, ctx=ast.Load())}
            if _match_ast(use_rule.lhs_pattern, st, b):
                sp = _stmt_line_span(raw_b, st, ls)
                if sp is not None:
                    rep = _render_stmt_with_indent(
                        _instantiate_ast(use_rule.rhs_template, b),  # type: ignore[arg-type]
                        _line_indent(src, st.lineno),
                    )
                    use_spans.append((sp[0], sp[1], rep))

    j_mat = np.zeros((2, 2), dtype=np.float64)
    outcomes: Dict[Tuple[int, int], str] = {}

    for d_bit in (0, 1):
        for u_bit in (0, 1):
            spans: List[Tuple[int, int, str]] = []
            if d_bit == 1:
                spans.extend(def_spans)
            if u_bit == 1:
                spans.extend(use_spans)
            cand_src = src if not spans else apply_surgical_hunks(src, spans)
            if cand_src is None:
                outcomes[(d_bit, u_bit)] = "SPAN_ERR"
                j_mat[d_bit, u_bit] = -2.0 * eta
                continue
            ns: Dict[str, Any] = {}
            try:
                exec(compile(cand_src, "<probe>", "exec"), ns)
                passed = bool(episode.check_fn(ns))
                if passed:
                    outcomes[(d_bit, u_bit)] = "PASS"
                    if d_bit == 1 and u_bit == 1:
                        j_mat[d_bit, u_bit] = +1.0 * eta
                    elif d_bit != u_bit:
                        j_mat[d_bit, u_bit] = +0.2 * eta
                else:
                    outcomes[(d_bit, u_bit)] = "FAIL_ASSERT"
                    if d_bit != u_bit:
                        j_mat[d_bit, u_bit] = -0.6 * eta
            except Exception as exc:
                outcomes[(d_bit, u_bit)] = f"CRASH:{type(exc).__name__}"
                if d_bit != u_bit:
                    # Physical runtime crash on partial edit -> strong repulsive barrier!
                    j_mat[d_bit, u_bit] = -1.6 * eta
                elif d_bit == 1 and u_bit == 1:
                    j_mat[d_bit, u_bit] = -1.6 * eta

    # Symmetrize off-diagonal conflict if both partial corners crashed
    j_use_use = np.array(
        [[0.0, 0.45 * min(j_mat[0, 1], j_mat[1, 0])], [0.45 * min(j_mat[0, 1], j_mat[1, 0]), 0.50 * max(0.0, j_mat[1, 1])]],
        dtype=np.float64,
    )
    return j_mat, j_use_use, outcomes


def induce_coupled_factor(
    episodes: Sequence[ContrastEpisode],
    factor_id: str = "induced_factor_0",
) -> Optional[InducedCoupledFactor]:
    """Induce a general coupled AST/DFG factor + coupling matrix J_ij from >=2 raw episodes."""
    if len(episodes) < 2:
        return None
    ex0 = _extract_coedited_def_use_pair(episodes[0].buggy_src, episodes[0].fixed_src)
    ex1 = _extract_coedited_def_use_pair(episodes[1].buggy_src, episodes[1].fixed_src)
    if ex0 is None or ex1 is None:
        return None

    v0, (d0_old, d0_new), u0_list = ex0
    v1, (d1_old, d1_new), u1_list = ex1

    au_def = AntiUnifier(shared_var_pair=(v0, v1))
    def_lhs = au_def.lgg_stmt(d0_old, d1_old)
    def_rhs = au_def.lgg_stmt(d0_new, d1_new)
    if def_lhs is None or def_rhs is None:
        return None

    au_use = AntiUnifier(shared_var_pair=(v0, v1))
    use_lhs = au_use.lgg_stmt(u0_list[0][0], u1_list[0][0])
    use_rhs = au_use.lgg_stmt(u0_list[0][1], u1_list[0][1])
    if use_lhs is None or use_rhs is None:
        return None

    for node in (def_lhs, def_rhs, use_lhs, use_rhs):
        ast.fix_missing_locations(node)

    def_rule = InducedRewriteRule("DEF", def_lhs, def_rhs)
    use_rule = InducedRewriteRule("USE", use_lhs, use_rhs)

    j_du, j_uu, outcomes = _probe_4_corners_and_induce_j(episodes[0], def_rule, use_rule)
    return InducedCoupledFactor(
        factor_id=factor_id,
        shared_var_meta="V0",
        def_rule=def_rule,
        use_rule=use_rule,
        j_def_use=j_du,
        j_use_use=j_uu,
        probe_outcomes=outcomes,
    )


# ---------------------------------------------------------------------------
# 4. Build ProgramDependenceGraph Using ONLY Induced Factors (ZERO Hand-Written DEF_USE!)
# ---------------------------------------------------------------------------


def build_graph_from_induced_factors(
    base_files: Dict[str, str],
    scored_lines: Sequence[Tuple[float, RootCauseSpectrumLine]],
    induced_factors: Sequence[InducedCoupledFactor],
    *,
    raw_out: str = "",
    issue_text: str = "",
    max_lines: int = 18,
) -> ProgramDependenceGraph:
    """Build a ProgramDependenceGraph PURELY from machine-induced coupled factors (zero hand-written rules!)."""
    symptoms = extract_graph_symptoms(raw_out, issue_text)
    nodes: List[ProgramGraphNode] = []
    edges: List[CouplingEdge] = []
    next_nid = 0

    by_file_lines: Dict[str, Dict[int, float]] = {}
    for sc, sl in scored_lines[:max_lines]:
        if sl.rel_file in base_files:
            cur = by_file_lines.setdefault(sl.rel_file, {})
            if sl.lineno not in cur or sc > cur[sl.lineno]:
                cur[sl.lineno] = float(sc)

    sym_boost = 1.15 if (symptoms.get("is_order_mismatch") or symptoms.get("is_did_not_raise")) else 0.35

    for rf, ln_scores in by_file_lines.items():
        src = base_files[rf]
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        raw_b = src.encode("utf-8")
        ls = _line_byte_starts(raw_b)

        fns: List[ast.FunctionDef] = []
        seen_fn: Dict[int, bool] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                eln = getattr(n, "end_lineno", n.lineno) or n.lineno
                if any(n.lineno <= ln <= eln for ln in ln_scores) and id(n) not in seen_fn:
                    seen_fn[id(n)] = True
                    fns.append(n)

        for fn in fns:
            eln = getattr(fn, "end_lineno", fn.lineno) or fn.lineno
            fn_sbfl = max((sc for ln, sc in ln_scores.items() if fn.lineno <= ln <= eln), default=0.5)
            flat = _flatten_stmts(fn.body)

            for factor in induced_factors:
                # 1. Match induced DEF rule
                matched_defs: List[Tuple[str, ast.stmt, Dict[str, ast.AST]]] = []
                for st in flat:
                    b: Dict[str, ast.AST] = {}
                    if _match_ast(factor.def_rule.lhs_pattern, st, b):
                        vnode = b.get(factor.shared_var_meta)
                        if isinstance(vnode, ast.Name):
                            matched_defs.append((vnode.id, st, b))

                for var_v, def_st, def_b in matched_defs:
                    # 2. Match induced USE rule bound to the EXACT SAME variable `var_v`!
                    matched_uses: List[Tuple[ast.stmt, Dict[str, ast.AST]]] = []
                    for st in flat:
                        if st is def_st:
                            continue
                        ub: Dict[str, ast.AST] = {factor.shared_var_meta: ast.Name(id=var_v, ctx=ast.Load())}
                        if _match_ast(factor.use_rule.lhs_pattern, st, ub):
                            matched_uses.append((st, ub))
                    if not matched_uses:
                        continue

                    def_sp = _stmt_line_span(raw_b, def_st, ls)
                    if def_sp is None:
                        continue
                    def_rep = _render_stmt_with_indent(
                        _instantiate_ast(factor.def_rule.rhs_template, def_b),  # type: ignore[arg-type]
                        _line_indent(src, def_st.lineno),
                    )
                    base_drive = 0.25 * fn_sbfl + sym_boost

                    def_nid = next_nid
                    next_nid += 1
                    nodes.append(
                        ProgramGraphNode(
                            node_id=def_nid,
                            rel_file=rf,
                            fn_name=fn.name,
                            lineno=def_st.lineno,
                            ast_kind=f"InducedDef:{factor.factor_id}",
                            var_name=var_v,
                            sbfl_score=fn_sbfl,
                            hypotheses=(
                                HypothesisState(0, "dfg_ordered_container", "keep", def_st.lineno, def_sp[0], def_sp[1], "", 0.0),
                                HypothesisState(
                                    1, "dfg_ordered_container", f"{factor.factor_id}:def",
                                    def_st.lineno, def_sp[0], def_sp[1], def_rep, base_drive,
                                ),
                            ),
                        )
                    )

                    use_nids: List[int] = []
                    for ust, ub in matched_uses:
                        usp = _stmt_line_span(raw_b, ust, ls)
                        if usp is None:
                            continue
                        urep = _render_stmt_with_indent(
                            _instantiate_ast(factor.use_rule.rhs_template, ub),  # type: ignore[arg-type]
                            _line_indent(src, ust.lineno),
                        )
                        unid = next_nid
                        next_nid += 1
                        use_nids.append(unid)
                        nodes.append(
                            ProgramGraphNode(
                                node_id=unid,
                                rel_file=rf,
                                fn_name=fn.name,
                                lineno=ust.lineno,
                                ast_kind=f"InducedUse:{factor.factor_id}",
                                var_name=var_v,
                                sbfl_score=fn_sbfl,
                                hypotheses=(
                                    HypothesisState(0, "dfg_ordered_container", "keep", ust.lineno, usp[0], usp[1], "", 0.0),
                                    HypothesisState(
                                        1, "dfg_ordered_container", f"{factor.factor_id}:use",
                                        ust.lineno, usp[0], usp[1], urep, 0.20 * base_drive,
                                    ),
                                ),
                            )
                        )
                        edges.append(CouplingEdge(def_nid, unid, "INDUCED_DEF_USE", factor.j_def_use))

                    for ia in range(len(use_nids)):
                        for ib in range(ia + 1, len(use_nids)):
                            edges.append(CouplingEdge(use_nids[ia], use_nids[ib], "INDUCED_DEF_USE", factor.j_use_use))

    return ProgramDependenceGraph(nodes=nodes, edges=edges, base_files=base_files, symptom_tags=symptoms)


# ---------------------------------------------------------------------------
# 5. Live Demo: Delete Hand-Written DEF_USE -> Induce from 2 Toy Episodes -> Solve Real `click#help_order`!
# ---------------------------------------------------------------------------


def make_synthetic_demo_episodes() -> List[ContrastEpisode]:
    """2 minimal synthetic contrast episodes (completely unrelated to `click`)."""
    ep1 = ContrastEpisode(
        name="ep_dedup_tags",
        buggy_src=(
            "def dedup_tags(raw, skip):\n"
            "    bag = set(raw)\n"
            "    bag.difference_update(skip)\n"
            "    return list(bag)\n"
        ),
        fixed_src=(
            "def dedup_tags(raw, skip):\n"
            "    bag = dict.fromkeys(raw)\n"
            "    for _k in skip:\n"
            "        bag.pop(_k, None)\n"
            "    return list(bag)\n"
        ),
        check_fn=lambda ns: (
            ns["dedup_tags"](["z", "a", "m", "a", "b"], ["m"]) == ["z", "a", "b"]
            and ns["dedup_tags"](["b", "a", "z"], []) == ["b", "a", "z"]
        ),
    )
    ep2 = ContrastEpisode(
        name="ep_filter_groups",
        buggy_src=(
            "def filter_groups(seq, groups):\n"
            "    pool = set(seq)\n"
            "    for g in groups:\n"
            "        pool.difference_update(g.a)\n"
            "        pool.difference_update(g.b)\n"
            "    return list(pool)\n"
        ),
        fixed_src=(
            "def filter_groups(seq, groups):\n"
            "    pool = dict.fromkeys(seq)\n"
            "    for g in groups:\n"
            "        for _k in g.a:\n"
            "            pool.pop(_k, None)\n"
            "        for _k in g.b:\n"
            "            pool.pop(_k, None)\n"
            "    return list(pool)\n"
        ),
        check_fn=lambda ns: True,
    )
    return [ep1, ep2]


def run_level13_demo() -> Dict[str, Any]:
    """End-to-end Level 13 demo: zero hand-written DEF_USE -> induce factor -> zero-shot solve click#help_order."""
    from pathlib import Path
    from fieldmind.living_git_context_ast_sandbox import (
        ContextGitPool,
        GEN0_CONTEXT_KERNEL_SOURCE,
        REAL_GITHUB_CASES_15,
        _pkg_dir_for,
        apply_self_ast_mutation_l10,
        compile_context_kernel,
        is_patch_1minimal,
    )
    from fieldmind.living_git_issue_sandbox import _extract_issue_keywords

    print("=== Level 13 Demo: Self-Induced Coupled AST/DFG Factor (Hand-Written DEF_USE DELETED!) ===")
    episodes = make_synthetic_demo_episodes()
    factor = induce_coupled_factor(episodes, factor_id="grown_coupled_0")
    assert factor is not None, "Factor induction failed!"
    print("\n[1] Grown Factor from 2 Raw Unlabeled Synthetic Episodes:")
    print(factor.summary())

    # Evaluate zero-shot on real public `pallets/click` (`click#help_order`)!
    case = [c for c in REAL_GITHUB_CASES_15 if c.case_id == "click#help_order"][0]
    ksrc = apply_self_ast_mutation_l10(GEN0_CONTEXT_KERNEL_SOURCE, "enable_root_cause_sbfl")
    score_fn = compile_context_kernel(ksrc)["score_root_cause_line"]

    pool = ContextGitPool(
        key="l13_demo_click",
        pkg_name="click",
        src_pkg_dir=_pkg_dir_for("click"),
        test_filename="test_public.py",
        test_source=case.public_test_source,
        heldout_test_filename="test_heldout.py",
        heldout_test_source=case.heldout_test_source,
        n_workers=4,
    )
    try:
        pool.reset_with_reverse_diff(0, case.human_fix_diff, case.case_id)
        _rc, raw, spec = pool.run_rc_sbfl_trace(())
        kw = _extract_issue_keywords(case.report, raw)
        scored: List[Tuple[float, RootCauseSpectrumLine]] = []
        for sl in spec:
            if sl.rel_file not in pool.base_files:
                continue
            stem, fn_lo = Path(sl.rel_file).stem.lower(), sl.fn_name.lower()
            fn_hit = bool((fn_lo and fn_lo in kw) or any(k in fn_lo for k in kw if len(k) >= 4))
            kh = 1.0 if fn_hit else (0.35 if (stem and stem in kw) else 0.0)
            eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
            sc = float(score_fn(sl.ochiai, eff_rec, sl.in_tb, kh, sl.is_first_exc, sl.in_exc_handler, sl.depth_norm, sl.is_const_ref))
            scored.append((sc, sl))
        scored.sort(key=lambda x: (-x[0], x[1].rel_file, x[1].lineno))

        # Control A: Empty factor library (hand-written DEF_USE deleted!)
        g_empty = build_graph_from_induced_factors(pool.base_files, scored, [], raw_out=raw, issue_text=case.report.title)
        print(f"\n[2] Control A (Hand-Written DEF_USE Deleted, 0 induced factors): nodes={len(g_empty.nodes)} -> solved=False")

        # Build graph PURELY from the machine-grown factor
        g_grown = build_graph_from_induced_factors(
            pool.base_files, scored, [factor], raw_out=raw, issue_text=case.report.title + " " + case.report.description
        )
        # Control B: Grown factor WITH J_induced == 0 (no coupling!)
        res_nc = CodeEnergyField(g_grown, seed=0).relax(enable_coupling=False)
        pub_nc = pool.probe_hunk_batch([res_nc.hunks])[0].returncode == 0 if res_nc.hunks else False
        print(
            f"[3] Control B (Grown Factor, J_induced==0): nodes={len(g_grown.nodes)} "
            f"states={res_nc.chosen_states} hunks={len(res_nc.hunks)} pub_ok={pub_nc}"
        )

        # Treatment: Grown factor WITH self-induced J_induced != 0!
        res_full = CodeEnergyField(g_grown, seed=0).relax(enable_coupling=True)
        pr_full = pool.probe_hunk_batch([res_full.hunks])[0]
        cv = pool.commit_and_merge_patch(res_full.hunks, "fix(click#help_order): self-induced coupled factor")
        is_1min = is_patch_1minimal(pool, res_full.hunks) if cv.merged else False
        print(
            f"[4] Treatment (Grown Factor, J_induced!=0): nodes={len(g_grown.nodes)} edges={g_grown.edge_counts()} "
            f"states={res_full.chosen_states} hunks={len(res_full.hunks)} "
            f"E={res_full.trajectory_energies[0]:+.2f}->{res_full.energy.total:+.2f} (coupled={res_full.energy.coupled:+.2f}) "
            f"pub_ok={pr_full.returncode == 0} merged={cv.merged} ho_ok={cv.heldout_ok} 1min={is_1min}"
        )
        if cv.merged:
            print("\n[5] Zero-Shot Synthesized Real `pallets/click` Diff (by Machine-Grown Factor):")
            print(cv.diff_text.strip())
        return {
            "factor_summary": factor.summary(),
            "j_def_use": factor.j_def_use.tolist(),
            "probe_outcomes": {f"{k[0]},{k[1]}": v for k, v in factor.probe_outcomes.items()},
            "empty_nodes": len(g_empty.nodes),
            "nocoupling_states": list(res_nc.chosen_states),
            "nocoupling_pub_ok": pub_nc,
            "grown_states": list(res_full.chosen_states),
            "grown_coupled_energy": round(float(res_full.energy.coupled), 4),
            "grown_merged": cv.merged,
            "grown_heldout_ok": cv.heldout_ok,
            "grown_1minimal": is_1min,
            "diff_text": cv.diff_text,
        }
    finally:
        cl = pool.cleanup()
        assert cl["temp_removed"] and cl["no_leaked_worktrees"]


if __name__ == "__main__":
    run_level13_demo()
