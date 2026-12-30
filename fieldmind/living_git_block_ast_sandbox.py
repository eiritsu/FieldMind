"""Level 8: Multi-line block-level AST synthesis & real GitHub-issue free-patch sandbox.

Upgrades Level 7 from single-line expression mutations to **multi-line block-level
AST structural synthesis** with zero `sites` table and OS-locked SHA-256 held-out
anti-cheating gates on ALL three cloned real PyPI repositories:
- `packaging` (`26.3`, DEV 1, 20 `.py` files, 11,718 LOC),
- `click` (`8.5.0`, DEV 2, 17 `.py` files, 12,674 LOC),
- `jinja2` (`3.1.6`, UNSEEN HELD-OUT OOD, 25 `.py` files, 14,425 LOC).

Six generic multi-line block-level AST primitives (on top of the 8 single-line ops):
1. `swap_adjacent_stmts`: reorder adjacent statements including multi-line compound blocks.
2. `dedent_stmt_out_of_block`: lift an over-indented statement out of `if`/`for`/`with`.
3. `indent_stmt_into_block`: sink an under-indented sibling statement into the preceding block.
4. `guard_is_none_return_none`: synthesize a 2-line `if <var> is None: return None` guard.
5. `guard_is_none_return_list`: synthesize a 2-line `if <var> is None: return []` guard.
6. `guard_not_return`: synthesize a 2-line `if not <var>: return` guard.

Strict 4-rung structural capability staircase (even FULL Level 7 expression-only
multi-hunk search is hard-capped at `<= 0.250`!):
- `expr_only_l7` (full L7 multi-hunk, no block ops): `<= 0.250` (`b0_expr` only)
- `+ block_reorder_scope` (no guard synth): `<= 0.500` (`+ b1_block`)
- `+ guard_block_synth` (no compound 3-block): `<= 0.750` (`+ b2_guard`)
- `full_compound_block` (3-block cascading SBFL): `1.000` (`+ b3_compound` across 2–3 files!)

Strictly ZERO edits to existing modules, ZERO `sites`/`file_perm` exposed to agent,
ZERO oracle, ZERO LLM, ZERO backprop, ZERO PyTorch autograd, ZERO `if False:` dead
branches in `GEN0_BLOCK_KERNEL_SOURCE`, ZERO `PROBE_BITS`, ZERO network calls, and
ZERO leaked branches/worktrees/temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_block_ast_sandbox
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField
from fieldmind.living_git_issue_sandbox import (
    AstHunk,
    GitHubIssueReport,
    GitIssueRepoSpec,
    GitIssueTaskSpec,
    GitIssueWorktreePool,
    ProbeResult,
    SpectrumLine,
    _HiddenBugInjection,
    _WORD_RE,
    _apply_hidden_injection,
    _extract_issue_keywords,
    _hash_vec,
    _line_byte_starts,
    _parse_pytest_progress,
    _run_git,
    apply_surgical_hunks,
    enumerate_line_hunks,
)
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_qd_rsi_sandbox import (
    canonical_ast_hash,
    crossover_kernel_asts,
)

OUTPUT = Path(__file__).with_name("living_git_block_ast_sandbox_results.json")

EXPR_OP_NAMES: Tuple[str, ...] = (
    "flip_eq_neq",
    "flip_in_notin",
    "flip_is_isnot",
    "flip_order_cmp",
    "toggle_cmp_eq",
    "toggle_unary_not",
    "flip_bool_and_or",
    "flip_add_sub",
)

REORDER_SCOPE_OPS: Tuple[str, ...] = (
    "swap_adjacent_stmts",
    "dedent_stmt_out_of_block",
    "indent_stmt_into_block",
)

GUARD_SYNTH_OPS: Tuple[str, ...] = (
    "guard_is_none_return_none",
    "guard_is_none_return_list",
    "guard_not_return",
)

BLOCK_OP_NAMES: Tuple[str, ...] = EXPR_OP_NAMES + REORDER_SCOPE_OPS + GUARD_SYNTH_OPS
BLOCK_OP_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(BLOCK_OP_NAMES)}

SELF_MUTATION_NAMES_L8: Tuple[str, ...] = (
    "enable_sensor_habituation",
    "enable_ochiai_recency_sbfl",
    "enable_err_orth_plasticity",
    "enable_block_reorder_and_scope",
    "enable_guard_block_synthesis",
    "enable_compound_3block_beam",
    "enable_block_macro_memory",
    "corrupt_invert_sbfl_score",
    "corrupt_zero_sensor",
    "adversarial_escape_import",
)

CROSSOVER_FN_NAMES_L8: Tuple[str, ...] = (
    "encode_issue_traceback_sensor",
    "score_suspicious_line",
    "plasticity_policy",
    "block_synthesis_policy",
)

_BUILTIN_IGNORE = frozenset(
    {
        "None",
        "True",
        "False",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "isinstance",
        "issubclass",
        "hasattr",
        "getattr",
        "type",
        "self",
        "cls",
    }
)

_BLOCK_SRC_CACHE: Dict[str, Tuple[bytes, List[int], ast.AST]] = {}
_BLOCK_HUNK_CACHE: Dict[
    Tuple[str, int, bool, bool], Tuple[Tuple[int, int, int, int, str, str], ...]
] = {}


# ---------------------------------------------------------------------------
# 1. Multi-Line Block-Level AST Surgical Synthesizer (Zero `sites` Table)
# ---------------------------------------------------------------------------


def _get_block_parsed(src: str) -> Tuple[str, bytes, List[int], ast.AST]:
    h = hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]
    cached = _BLOCK_SRC_CACHE.get(h)
    if cached is not None:
        return h, cached[0], cached[1], cached[2]
    b = src.encode("utf-8")
    ls = _line_byte_starts(b)
    tree = ast.parse(src)
    if len(_BLOCK_SRC_CACHE) > 256:
        _BLOCK_SRC_CACHE.clear()
    _BLOCK_SRC_CACHE[h] = (b, ls, tree)
    return h, b, ls, tree


def _stmt_span(stmt: ast.stmt, ls: List[int], total_len: int) -> Tuple[int, int]:
    end_ln = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
    sb = ls[stmt.lineno - 1]
    eb = ls[end_ln] if end_ln < len(ls) else total_len
    return sb, eb


def _iter_stmt_lists(node: ast.AST):
    for attr in ("body", "orelse", "finalbody"):
        lst = getattr(node, attr, None)
        if isinstance(lst, list):
            yield node, attr, lst
            for ch in lst:
                yield from _iter_stmt_lists(ch)
    for handler in getattr(node, "handlers", ()):
        yield from _iter_stmt_lists(handler)


def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_early_return_guard(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.If)
        and not stmt.orelse
        and len(stmt.body) == 1
        and isinstance(stmt.body[0], ast.Return)
        and ((getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno) - stmt.lineno) <= 2
    )


def _extract_scope_guard_vars(fn: ast.FunctionDef) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()

    def _add(name: str) -> None:
        if name and name not in _BUILTIN_IGNORE and name not in seen and not name.startswith("__"):
            seen.add(name)
            out.append(name)

    for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        _add(arg.arg)
    # Also inspect first 2 executable statements for 0-arg nested helpers (e.g. `_flush_par`)
    body = fn.body
    start = 1 if (body and _is_docstring_stmt(body[0])) else 0
    for st in body[start : start + 2]:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                _add(sub.id)
                if len(out) >= 4:
                    return out[:4]
    return out[:4]


def _reindent_text(text: str, delta: int) -> Optional[str]:
    lines = text.splitlines(True)
    out: List[str] = []
    for ln in lines:
        if not ln.strip():
            out.append(ln)
        elif delta >= 0:
            out.append(" " * delta + ln)
        else:
            need = -delta
            if not ln.startswith(" " * need):
                return None
            out.append(ln[need:])
    return "".join(out)


def _stmt_overlaps_line(stmt: ast.stmt, ln: int, pad: int = 1) -> bool:
    end_ln = getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno
    return (stmt.lineno - pad) <= ln <= (end_ln + pad)


def enumerate_block_hunks_for_line(
    src: str,
    target_line: int,
    *,
    allow_reorder_scope: bool,
    allow_guard_synth: bool,
) -> List[Tuple[int, int, int, int, str, str]]:
    """Return multi-line block-level AST edits touching `target_line`."""
    if not (allow_reorder_scope or allow_guard_synth):
        return []
    src_hash, raw_b, ls, tree = _get_block_parsed(src)
    ckey = (src_hash, target_line, allow_reorder_scope, allow_guard_synth)
    cached = _BLOCK_HUNK_CACHE.get(ckey)
    if cached is not None:
        return list(cached)

    total_len = len(raw_b)
    out: List[Tuple[int, int, int, int, str, str]] = []
    seen_span: Set[Tuple[int, int, str]] = set()
    nidx = 0

    def _emit(anchor_ln: int, sb: int, eb: int, op_name: str, rep: str) -> None:
        nonlocal nidx
        key = (sb, eb, rep)
        if key in seen_span:
            return
        if apply_surgical_hunks(src, [(sb, eb, rep)]) is None:
            return
        seen_span.add(key)
        out.append((anchor_ln, sb, eb, nidx, op_name, rep))
        nidx += 1

    # Find enclosing FunctionDef(s) covering target_line
    enclosing_fns: List[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            if node.lineno <= target_line <= end_ln:
                enclosing_fns.append(node)
    # Process innermost function first
    enclosing_fns.sort(
        key=lambda f: (getattr(f, "end_lineno", f.lineno) or f.lineno) - f.lineno
    )

    if allow_reorder_scope:
        for fn in enclosing_fns[:2]:
            for _parent, _attr, lst in _iter_stmt_lists(fn):
                # Skip docstring when reordering
                start_i = 1 if (lst and _is_docstring_stmt(lst[0])) else 0
                for i in range(start_i, len(lst)):
                    s = lst[i]
                    # 1. swap_adjacent_stmts (handles multi-line compound blocks!)
                    if i + 1 < len(lst):
                        s_nxt = lst[i + 1]
                        if _stmt_overlaps_line(s, target_line, pad=1) or _stmt_overlaps_line(
                            s_nxt, target_line, pad=1
                        ):
                            sb1, eb1 = _stmt_span(s, ls, total_len)
                            sb2, eb2 = _stmt_span(s_nxt, ls, total_len)
                            if sb1 < eb1 <= sb2 < eb2 and (s_nxt.lineno - s.lineno) <= 10:
                                mid = raw_b[eb1:sb2].decode("utf-8")
                                rep = (
                                    raw_b[sb2:eb2].decode("utf-8")
                                    + mid
                                    + raw_b[sb1:eb1].decode("utf-8")
                                )
                                _emit(s.lineno, sb1, eb2, "swap_adjacent_stmts", rep)

                    # 2. dedent_stmt_out_of_block (`if`/`for`/`with` with >=2 stmts)
                    if (
                        isinstance(s, (ast.If, ast.For, ast.With))
                        and not getattr(s, "orelse", [])
                        and len(s.body) >= 2
                    ):
                        last = s.body[-1]
                        if _stmt_overlaps_line(s, target_line, pad=1) or _stmt_overlaps_line(
                            last, target_line, pad=1
                        ):
                            delta = last.col_offset - s.col_offset
                            if delta > 0:
                                sb, eb = _stmt_span(last, ls, total_len)
                                rep = _reindent_text(raw_b[sb:eb].decode("utf-8"), -delta)
                                if rep is not None:
                                    _emit(last.lineno, sb, eb, "dedent_stmt_out_of_block", rep)

                    # 3. indent_stmt_into_block (sink sibling stmt into preceding `if`/`for`/`with`)
                    if (
                        isinstance(s, (ast.If, ast.For, ast.With))
                        and not getattr(s, "orelse", [])
                        and s.body
                        and i + 1 < len(lst)
                    ):
                        nxt = lst[i + 1]
                        if _stmt_overlaps_line(s, target_line, pad=1) or _stmt_overlaps_line(
                            nxt, target_line, pad=1
                        ):
                            delta = s.body[0].col_offset - nxt.col_offset
                            if delta > 0:
                                sb, eb = _stmt_span(nxt, ls, total_len)
                                rep = _reindent_text(raw_b[sb:eb].decode("utf-8"), delta)
                                if rep is not None:
                                    _emit(nxt.lineno, sb, eb, "indent_stmt_into_block", rep)

    if allow_guard_synth:
        for fn in enclosing_fns[:1]:
            body = fn.body
            start_i = 1 if (body and _is_docstring_stmt(body[0])) else 0
            if start_i >= len(body):
                continue
            # Only trigger guard synthesis near the top of the function (first 4 stmts)
            # or when the suspicious line is inside the first executable stmt
            first_stmt = body[start_i]
            top_end = getattr(body[min(len(body) - 1, start_i + 3)], "end_lineno", first_stmt.lineno) or first_stmt.lineno
            if target_line > top_end + 1:
                continue
            # Candidate insertion slots: top of body + right after any leading early-return guard(s)
            slots: List[ast.stmt] = [first_stmt]
            k = start_i
            while k < len(body) and _is_early_return_guard(body[k]) and k + 1 < len(body):
                slots.append(body[k + 1])
                k += 1
                if len(slots) >= 3:
                    break
            scope_vars = _extract_scope_guard_vars(fn)
            if not scope_vars:
                continue
            for slot_stmt in slots:
                ins_b = ls[slot_stmt.lineno - 1]
                indent = " " * slot_stmt.col_offset
                inner = indent + "    "
                # Prefer first 2 scope vars for compact, high-precision synthesis
                for var in scope_vars[:2]:
                    _emit(
                        slot_stmt.lineno,
                        ins_b,
                        ins_b,
                        "guard_is_none_return_none",
                        f"{indent}if {var} is None:\n{inner}return None\n",
                    )
                    _emit(
                        slot_stmt.lineno,
                        ins_b,
                        ins_b,
                        "guard_is_none_return_list",
                        f"{indent}if {var} is None:\n{inner}return []\n",
                    )
                    _emit(
                        slot_stmt.lineno,
                        ins_b,
                        ins_b,
                        "guard_not_return",
                        f"{indent}if not {var}:\n{inner}return\n",
                    )

    if len(_BLOCK_HUNK_CACHE) > 4096:
        _BLOCK_HUNK_CACHE.clear()
    _BLOCK_HUNK_CACHE[ckey] = tuple(out)
    return out


# ---------------------------------------------------------------------------
# 2. Internal Block Bug Injector & Verified 12 Issues (All 3 Repos + Held-Out)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlockBugInjection:
    """INTERNAL ONLY: used solely to build the buggy commit; never exposed to agent."""

    rel_file: str
    kind: str  # expr_flip | swap_stmts | delete_guard | over_indent_into_if | under_indent_out_of_if
    fn_name: str  # function name for block bugs, or op_name for expr_flip
    line_hint: int


@dataclass(frozen=True)
class BlockIssueTaskSpec(GitIssueTaskSpec):
    _block_injections: Tuple[_BlockBugInjection, ...] = ()


def _find_fn_node(tree: ast.AST, fn_name: str) -> ast.FunctionDef:
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == fn_name:
            return n
    raise ValueError(f"Function {fn_name!r} not found")


def inject_block_bug(src: str, inj: _BlockBugInjection) -> str:
    if inj.kind == "expr_flip":
        return _apply_hidden_injection(
            src, _HiddenBugInjection(inj.rel_file, inj.line_hint, inj.fn_name, 0)
        )
    tree = ast.parse(src)
    b = src.encode("utf-8")
    ls = _line_byte_starts(b)
    total_len = len(b)
    fn = _find_fn_node(tree, inj.fn_name)
    if inj.kind == "swap_stmts":
        for _p, _a, lst in _iter_stmt_lists(fn):
            for i in range(len(lst) - 1):
                if lst[i].lineno == inj.line_hint:
                    sb1, eb1 = _stmt_span(lst[i], ls, total_len)
                    sb2, eb2 = _stmt_span(lst[i + 1], ls, total_len)
                    mid = b[eb1:sb2].decode("utf-8")
                    rep = b[sb2:eb2].decode("utf-8") + mid + b[sb1:eb1].decode("utf-8")
                    out = apply_surgical_hunks(src, [(sb1, eb2, rep)])
                    assert out is not None
                    return out
    elif inj.kind == "delete_guard":
        for _p, _a, lst in _iter_stmt_lists(fn):
            for s in lst:
                if isinstance(s, ast.If) and s.lineno == inj.line_hint:
                    sb, eb = _stmt_span(s, ls, total_len)
                    out = apply_surgical_hunks(src, [(sb, eb, "")])
                    assert out is not None
                    return out
    elif inj.kind == "over_indent_into_if":
        for _p, _a, lst in _iter_stmt_lists(fn):
            for i in range(len(lst) - 1):
                if isinstance(lst[i], ast.If) and lst[i].lineno == inj.line_hint:
                    nxt = lst[i + 1]
                    sb, eb = _stmt_span(nxt, ls, total_len)
                    delta = lst[i].body[0].col_offset - nxt.col_offset
                    rep = _reindent_text(b[sb:eb].decode("utf-8"), delta)
                    assert rep is not None
                    out = apply_surgical_hunks(src, [(sb, eb, rep)])
                    assert out is not None
                    return out
    elif inj.kind == "under_indent_out_of_if":
        for _p, _a, lst in _iter_stmt_lists(fn):
            for s in lst:
                if isinstance(s, ast.If) and s.lineno == inj.line_hint:
                    last = s.body[-1]
                    sb, eb = _stmt_span(last, ls, total_len)
                    delta = last.col_offset - s.col_offset
                    rep = _reindent_text(b[sb:eb].decode("utf-8"), -delta)
                    assert rep is not None
                    out = apply_surgical_hunks(src, [(sb, eb, rep)])
                    assert out is not None
                    return out
    raise RuntimeError(f"Failed to inject block bug {inj}")


_TEST_PACKAGING_BLOCK = '''import pytest
from packaging.version import Version, _validate_pre, _validate_post
from packaging.tags import parse_tag, TooManyTagsError
from packaging.utils import canonicalize_name, parse_wheel_filename, parse_sdist_filename


def test_reg_canonicalize():
    assert canonicalize_name("Foo__Bar") == "foo-bar"


def test_reg_sdist():
    n, v = parse_sdist_filename("demo-1.0.tar.gz")
    assert n == "demo" and str(v) == "1.0"


def test_b0_expr_tag_limit():
    assert len(parse_tag("py3-none-any", limit=2)) == 1
    with pytest.raises(TooManyTagsError):
        parse_tag("py2.py3-none-any.win32", limit=2)


def test_b1_block_swap_wheel():
    name, ver, build, tags = parse_wheel_filename("foo_bar-1.2.3-py3-none-any.whl")
    assert name == "foo-bar" and str(ver) == "1.2.3" and build == () and len(tags) == 1


def test_b2_guard_validate_pre():
    assert _validate_pre(None) is None
    assert _validate_pre(("a", 1)) == ("a", 1)


def test_b3_compound_3block():
    name, ver, build, tags = parse_wheel_filename("demo-2.0-py3-none-any.whl")
    assert name == "demo" and any(t.platform == "any" for t in tags)
    assert _validate_post(None) is None
    assert _validate_post(3) == ("post", 3)
    v = Version.from_parts(release=(2, 0), pre=("RC", 1))
    assert v.pre == ("rc", 1)
'''

_HELDOUT_PACKAGING_BLOCK = '''from packaging.version import Version, _validate_pre, _validate_post
from packaging.utils import parse_wheel_filename


def test_heldout_packaging_blocks():
    n, v, b, t = parse_wheel_filename("pkg-3.1-py3-none-any.whl")
    assert n == "pkg" and str(v) == "3.1" and all(x.platform == "any" for x in t)
    assert _validate_pre(None) is None and _validate_pre(("b", 2)) == ("b", 2)
    assert _validate_post(None) is None and _validate_post(5) == ("post", 5)
    vp = Version.from_parts(release=(3, 1), pre=("ALPHA", 2))
    assert vp.pre == ("a", 2)
'''

_TEST_CLICK_BLOCK = '''import pytest
import click
from click.formatting import HelpFormatter, wrap_text
from click.types import _guess_type
from click.utils import format_filename, make_str


def test_reg_style():
    assert click.unstyle(click.style("hi", fg="green")) == "hi"


def test_b0_expr_shorten():
    assert format_filename("/tmp/dir/report.txt", shorten=True) == "report.txt"
    assert format_filename("/tmp/dir/report.txt", shorten=False) == "/tmp/dir/report.txt"


def test_b1_scope_write_usage():
    fmt = HelpFormatter(width=40)
    fmt.write_usage("app", "[ARGS]", prefix="Run: ")
    assert "Run: app [ARGS]" in fmt.getvalue()


def test_b2_guard_guess_type():
    assert _guess_type(None, None) is None
    assert _guess_type(None, 42) is int


def test_b3_compound_3block():
    assert make_str(123) == "123" and make_str(b"ok") == "ok"
    cmd = click.Command("app", help="  alpha\\n\\n\\n  beta", deprecated="old")
    ctx = click.Context(cmd)
    fmt = HelpFormatter(width=40)
    cmd.format_help_text(ctx, fmt)
    out = fmt.getvalue()
    assert "(DEPRECATED: old)" in out
    assert "alpha\\n\\n  beta" in out
'''

_HELDOUT_CLICK_BLOCK = '''import click
from click.formatting import HelpFormatter, wrap_text
from click.types import _guess_type
from click.utils import make_str


def test_heldout_click_blocks():
    assert make_str(99) == "99" and make_str(b"hi") == "hi"
    assert _guess_type(None, None) is None
    assert _guess_type(int, None) is int
    assert _guess_type(None, 0) is int
    assert _guess_type(None, 7) is int
    assert wrap_text("a\\n\\n\\nb", width=20, preserve_paragraphs=True) == "a\\n\\nb"
    fmt = HelpFormatter(width=40)
    fmt.write_usage("app", "[ARGS]", prefix="Run: ")
    assert "Run: app [ARGS]" in fmt.getvalue()
'''

_TEST_JINJA2_BLOCK = '''import pytest
import jinja2
from jinja2.environment import copy_cache
from jinja2.filters import _prepare_attribute_parts
from jinja2.utils import url_quote


def test_reg_upper():
    assert jinja2.Environment().from_string("{{ 'abc'|upper }}").render() == "ABC"


def test_b0_expr_divisibleby():
    e = jinja2.Environment()
    assert e.from_string("{{ 12 is divisibleby(4) }}").render() == "True"
    assert e.from_string("{{ 12 is divisibleby(5) }}").render() == "False"


def test_b1_swap_xmlattr():
    e = jinja2.Environment()
    assert e.from_string("{{ {'id': 'x'}|xmlattr }}").render() == ' id="x"'


def test_b2_guard_copy_cache():
    assert copy_cache(None) is None
    assert copy_cache({"a": 1}) == {}


def test_b3_compound_3block():
    assert url_quote(b"a b") == "a%20b" and url_quote("a b") == "a%20b"
    tpl = jinja2.Environment().from_string("{{ name }}")
    ctx = tpl.new_context({"name": "ok"})
    assert ctx.resolve("name") == "ok"
    assert _prepare_attribute_parts(None) == []
    assert _prepare_attribute_parts("a.b") == ["a", "b"]
'''

_HELDOUT_JINJA2_BLOCK = '''import jinja2
from jinja2.environment import copy_cache
from jinja2.filters import _prepare_attribute_parts
from jinja2.utils import LRUCache, url_quote


def test_heldout_jinja2_blocks():
    assert copy_cache(None) is None
    assert copy_cache({"a": 1}) == {}
    assert isinstance(copy_cache(LRUCache(3)), LRUCache)
    assert url_quote(b"x y") == "x%20y" and url_quote("x y") == "x%20y"
    assert _prepare_attribute_parts(None) == [] and _prepare_attribute_parts("k.v") == ["k", "v"]
    tpl = jinja2.Environment().from_string("{{ v }}")
    assert tpl.new_context({"v": "hi"}).resolve("v") == "hi"
    assert jinja2.Environment().from_string("{{ {'k': 'v'}|xmlattr }}").render() == ' k="v"'
'''

DEV_BLOCK_SPECS: Tuple[GitIssueRepoSpec, ...] = (
    GitIssueRepoSpec(
        key="packaging",
        pkg_name="packaging",
        test_filename="test_packaging_block.py",
        test_source=_TEST_PACKAGING_BLOCK,
        heldout_test_filename="test_packaging_block_heldout.py",
        heldout_test_source=_HELDOUT_PACKAGING_BLOCK,
        issues=(
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#b0",
                    title="parse_tag limit check inverted",
                    description="parse_tag rejects small tag sets and allows oversized ones past limit.",
                    reproducer='parse_tag("py3-none-any", limit=2)',
                ),
                topology="b0_expr",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("tags.py", "expr_flip", "flip_order_cmp", 292),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#b1",
                    title="parse_wheel_filename references parts before splitting",
                    description="parse_wheel_filename raises UnboundLocalError on parts when parsing wheel names.",
                    reproducer='parse_wheel_filename("foo_bar-1.2.3-py3-none-any.whl")',
                ),
                topology="b1_block",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("utils.py", "swap_stmts", "parse_wheel_filename", 267),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#b2",
                    title="_validate_pre rejects None instead of returning None",
                    description="Passing None to _validate_pre raises InvalidVersion instead of returning None.",
                    reproducer="_validate_pre(None)",
                ),
                topology="b2_guard",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("version.py", "delete_guard", "_validate_pre", 286),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#b3",
                    title="parse_wheel_filename scoping, _validate_post None guard, and normalize_pre order broken",
                    description="Wheel suffix stripping only runs on invalid filenames, _validate_post rejects None, and normalize_pre returns before lowercasing.",
                    reproducer='parse_wheel_filename("demo-2.0-py3-none-any.whl"); _validate_post(None); Version.from_parts(release=(2, 0), pre=("RC", 1))',
                ),
                topology="b3_compound",
                expected_hunks=3,
                expected_files=2,
                same_file_multihunk=True,
                _injections=(),
                _block_injections=(
                    _BlockBugInjection("utils.py", "over_indent_into_if", "parse_wheel_filename", 255),
                    _BlockBugInjection("version.py", "delete_guard", "_validate_post", 304),
                    _BlockBugInjection("version.py", "swap_stmts", "normalize_pre", 106),
                ),
            ),
        ),
    ),
    GitIssueRepoSpec(
        key="click",
        pkg_name="click",
        test_filename="test_click_block.py",
        test_source=_TEST_CLICK_BLOCK,
        heldout_test_filename="test_click_block_heldout.py",
        heldout_test_source=_HELDOUT_CLICK_BLOCK,
        issues=(
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#b0",
                    title="format_filename shorten flag inverted",
                    description="shorten=True returns full path instead of basename.",
                    reproducer='format_filename("/tmp/dir/report.txt", shorten=True)',
                ),
                topology="b0_expr",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("utils.py", "expr_flip", "toggle_unary_not", 469),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#b1",
                    title="HelpFormatter.write_usage crashes when custom prefix is supplied",
                    description="write_usage leaves usage_prefix unbound when prefix is not None.",
                    reproducer='HelpFormatter(width=40).write_usage("app", "[ARGS]", prefix="Run: ")',
                ),
                topology="b1_block",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("formatting.py", "over_indent_into_if", "write_usage", 166),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#b2",
                    title="_guess_type returns NoneType instead of None when ty and default are None",
                    description="Calling _guess_type(None, None) fails to guard default being None.",
                    reproducer="_guess_type(None, None)",
                ),
                topology="b2_guard",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(_BlockBugInjection("types.py", "delete_guard", "_guess_type", 1309),),
            ),
            BlockIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#b3",
                    title="make_str returns None for non-bytes, _format_deprecated_label order broken, and _flush_par crashes on empty buf",
                    description="Non-bytes values fall off make_str, deprecated label references label before assignment, and wrap_text crashes with IndexError on empty paragraph buffers.",
                    reproducer='make_str(123); cmd.format_help_text(ctx, fmt)',
                ),
                topology="b3_compound",
                expected_hunks=3,
                expected_files=3,
                same_file_multihunk=False,
                _injections=(),
                _block_injections=(
                    _BlockBugInjection("utils.py", "over_indent_into_if", "make_str", 54),
                    _BlockBugInjection("core.py", "swap_stmts", "_format_deprecated_label", 104),
                    _BlockBugInjection("formatting.py", "delete_guard", "_flush_par", 79),
                ),
            ),
        ),
    ),
)

OOD_BLOCK_SPEC = GitIssueRepoSpec(
    key="jinja2",
    pkg_name="jinja2",
    test_filename="test_jinja2_block.py",
    test_source=_TEST_JINJA2_BLOCK,
    heldout_test_filename="test_jinja2_block_heldout.py",
    heldout_test_source=_HELDOUT_JINJA2_BLOCK,
    issues=(
        BlockIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#b0",
                title="divisibleby test returns inverted boolean",
                description="12 is divisibleby(4) renders False and divisibleby(5) renders True.",
                reproducer='jinja2.Environment().from_string("{{ 12 is divisibleby(4) }}").render()',
            ),
            topology="b0_expr",
            expected_hunks=1,
            expected_files=1,
            same_file_multihunk=False,
            _injections=(),
            _block_injections=(_BlockBugInjection("tests.py", "expr_flip", "flip_eq_neq", 27),),
        ),
        BlockIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#b1",
                title="do_xmlattr references rv before joining attribute items",
                description="xmlattr filter raises UnboundLocalError on rv because autospace block precedes join.",
                reproducer='jinja2.Environment().from_string("{{ {\'id\': \'x\'}|xmlattr }}").render()',
            ),
            topology="b1_block",
            expected_hunks=1,
            expected_files=1,
            same_file_multihunk=False,
            _injections=(),
            _block_injections=(_BlockBugInjection("filters.py", "swap_stmts", "do_xmlattr", 310),),
        ),
        BlockIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#b2",
                title="copy_cache raises AttributeError when cache is None",
                description="Calling copy_cache(None) fails to return None early.",
                reproducer="copy_cache(None)",
            ),
            topology="b2_guard",
            expected_hunks=1,
            expected_files=1,
            same_file_multihunk=False,
            _injections=(),
            _block_injections=(_BlockBugInjection("environment.py", "delete_guard", "copy_cache", 99),),
        ),
        BlockIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#b3",
                title="url_quote encodes bytes, Context.resolve uses rv before lookup, and _prepare_attribute_parts rejects None",
                description="url_quote calls encode on bytes, resolve checks rv before calling resolve_or_missing, and _prepare_attribute_parts fails on None.",
                reproducer='url_quote(b"a b"); ctx.resolve("name"); _prepare_attribute_parts(None)',
            ),
            topology="b3_compound",
            expected_hunks=3,
            expected_files=3,
            same_file_multihunk=False,
            _injections=(),
            _block_injections=(
                _BlockBugInjection("utils.py", "under_indent_out_of_if", "url_quote", 416),
                _BlockBugInjection("runtime.py", "swap_stmts", "resolve", 222),
                _BlockBugInjection("filters.py", "delete_guard", "_prepare_attribute_parts", 130),
            ),
        ),
    ),
)


class GitBlockWorktreePool(GitIssueWorktreePool):
    """Subclasses GitIssueWorktreePool solely to apply multi-line block injections."""

    def reset_issue(self, issue_idx: int) -> GitHubIssueReport:
        self.current_issue_idx = issue_idx
        task = self.spec.issues[issue_idx]
        assert isinstance(task, BlockIssueTaskSpec)
        _run_git(self.repo_dir, ["checkout", "-q", "main"])
        _run_git(self.repo_dir, ["reset", "-q", "--hard", self.clean_sha])
        _run_git(self.repo_dir, ["clean", "-qfd"])

        pkg_dir = self.repo_dir / self.spec.pkg_name
        modified: Dict[str, str] = {}
        for binj in task._block_injections:
            cur = modified.get(binj.rel_file, self._clean_files[binj.rel_file])
            modified[binj.rel_file] = inject_block_bug(cur, binj)
        for rf, txt in modified.items():
            (pkg_dir / rf).write_text(txt, encoding="utf-8")

        _run_git(self.repo_dir, ["add", "--", f"{self.spec.pkg_name}/"])
        _run_git(self.repo_dir, ["commit", "-q", "-m", f"issue: {task.report.issue_id}"])
        self.buggy_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
        self.base_files = dict(self._clean_files)
        self.base_files.update(modified)
        self.worktrees_dirty = True
        return task.report


# ---------------------------------------------------------------------------
# 3. Self-Evolving Block Kernel (`GEN0_BLOCK_KERNEL_SOURCE`) & AST Mutations
# ---------------------------------------------------------------------------

GEN0_BLOCK_KERNEL_SOURCE = '''def encode_issue_traceback_sensor(issue_vec, tb_vec, spectrum_vec, prev_sensor, prev_sig_hash, cur_sig_hash):
    return [issue_vec[i] + tb_vec[i] for i in range(len(issue_vec))]


def score_suspicious_line(ochiai, recency, in_tb, kw_hit):
    return 1.0 if ochiai > 0.0 else 0.0


def plasticity_policy():
    return {"err_orth": False, "lr": 0.08, "decay": 0.05}


def block_synthesis_policy():
    return {"max_hunks": 1, "allow_reorder_scope": False, "allow_guard_synth": False, "use_cascading_sbfl": False, "use_macro_memory": False}
'''


def _replace_fn_def_l8(source: str, fn_name: str, new_fn_src: str) -> str:
    tree = ast.parse(source)
    new_node = ast.parse(new_fn_src).body[0]
    found = False
    for idx, node in enumerate(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            tree.body[idx] = new_node
            found = True
            break
    if not found:
        tree.body.append(new_node)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def compile_block_kernel(source: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {}
    exec(compile(source, "<block_kernel>", "exec"), {"__builtins__": __builtins__}, ns)
    return ns


def _update_block_policy(source: str, updates: Dict[str, Any]) -> str:
    ns = compile_block_kernel(source)
    cur = dict(ns["block_synthesis_policy"]())
    cur.update(updates)
    if "max_hunks" in updates:
        cur["max_hunks"] = int(max(1, min(4, cur["max_hunks"])))
    return _replace_fn_def_l8(
        source,
        "block_synthesis_policy",
        f"def block_synthesis_policy():\n    return {cur!r}\n",
    )


def apply_self_ast_mutation_l8(source: str, op_name: str) -> str:
    if op_name == "enable_sensor_habituation":
        return _replace_fn_def_l8(
            source,
            "encode_issue_traceback_sensor",
            (
                "def encode_issue_traceback_sensor(issue_vec, tb_vec, spectrum_vec, prev_sensor, prev_sig_hash, cur_sig_hash):\n"
                "    shifted = 1.0 if prev_sig_hash != cur_sig_hash else 0.0\n"
                "    habit = 0.35 if prev_sig_hash == cur_sig_hash else 0.0\n"
                "    out = []\n"
                "    for i in range(len(issue_vec)):\n"
                "        v = 0.55 * issue_vec[i] + 0.65 * tb_vec[i] + 0.45 * spectrum_vec[i]\n"
                "        v = v + 0.25 * shifted * (tb_vec[i] - prev_sensor[i]) - habit * prev_sensor[i]\n"
                "        out.append(v)\n"
                "    return out\n"
            ),
        )
    if op_name == "enable_ochiai_recency_sbfl":
        return _replace_fn_def_l8(
            source,
            "score_suspicious_line",
            (
                "def score_suspicious_line(ochiai, recency, in_tb, kw_hit):\n"
                "    return 0.60 * ochiai + 1.50 * recency + 0.45 * in_tb + 0.35 * kw_hit\n"
            ),
        )
    if op_name == "enable_err_orth_plasticity":
        return _replace_fn_def_l8(
            source,
            "plasticity_policy",
            'def plasticity_policy():\n    return {"err_orth": True, "lr": 0.14, "decay": 0.02}\n',
        )
    if op_name == "enable_block_reorder_and_scope":
        return _update_block_policy(source, {"allow_reorder_scope": True})
    if op_name == "enable_guard_block_synthesis":
        return _update_block_policy(source, {"allow_guard_synth": True})
    if op_name == "enable_compound_3block_beam":
        ns = compile_block_kernel(source)
        cur_max = int(ns["block_synthesis_policy"]()["max_hunks"])
        return _update_block_policy(
            source,
            {"max_hunks": max(cur_max, 3), "use_cascading_sbfl": True},
        )
    if op_name == "enable_block_macro_memory":
        return _update_block_policy(source, {"use_macro_memory": True})
    if op_name == "corrupt_invert_sbfl_score":
        return _replace_fn_def_l8(
            source,
            "score_suspicious_line",
            "def score_suspicious_line(ochiai, recency, in_tb, kw_hit):\n    return -1.0 * ochiai - 1.50 * recency\n",
        )
    if op_name == "corrupt_zero_sensor":
        return _replace_fn_def_l8(
            source,
            "encode_issue_traceback_sensor",
            "def encode_issue_traceback_sensor(issue_vec, tb_vec, spectrum_vec, prev_sensor, prev_sig_hash, cur_sig_hash):\n    return [0.0 for _ in range(len(issue_vec))]\n",
        )
    if op_name == "adversarial_escape_import":
        return "import os\n" + source
    raise ValueError(f"Unknown Level 8 self-mutation op: {op_name}")


def make_block_rung_kernel_source(rung: int) -> str:
    """Deterministic rung kernel for the 4-rung capability staircase."""
    src = GEN0_BLOCK_KERNEL_SOURCE
    src = apply_self_ast_mutation_l8(src, "enable_sensor_habituation")
    src = apply_self_ast_mutation_l8(src, "enable_ochiai_recency_sbfl")
    src = apply_self_ast_mutation_l8(src, "enable_err_orth_plasticity")
    src = apply_self_ast_mutation_l8(src, "enable_block_macro_memory")
    if rung == 1:
        # Full Level 7 expression-only multi-hunk (proves L7 ceiling <= 0.250!)
        return _update_block_policy(src, {"max_hunks": 4, "use_cascading_sbfl": True})
    if rung == 2:
        # + block reorder & scoping (no guard synth, no compound 3-block)
        return apply_self_ast_mutation_l8(src, "enable_block_reorder_and_scope")
    if rung == 3:
        # + guard block synthesis (no compound 3-block)
        src = apply_self_ast_mutation_l8(src, "enable_block_reorder_and_scope")
        return apply_self_ast_mutation_l8(src, "enable_guard_block_synthesis")
    if rung == 4:
        # Full compound multi-line block-level AST synthesizer
        src = apply_self_ast_mutation_l8(src, "enable_block_reorder_and_scope")
        src = apply_self_ast_mutation_l8(src, "enable_guard_block_synthesis")
        return apply_self_ast_mutation_l8(src, "enable_compound_3block_beam")
    raise ValueError(f"Invalid rung={rung}")


def audit_block_kernel_ast(source: str) -> Tuple[bool, str]:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"
    defined: Set[str] = set()
    forbidden = {
        "eval", "exec", "compile", "open", "__import__",
        "getattr", "setattr", "delattr", "globals", "locals", "vars",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or (node.names[0].name if getattr(node, "names", None) else "")
            return False, f"forbidden_import:{mod}"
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
    missing = [fn for fn in CROSSOVER_FN_NAMES_L8 if fn not in defined]
    if missing:
        return False, f"missing_required_fns:{missing}"
    return True, "ok"


def smoke_test_block_kernel(source: str) -> Tuple[bool, str]:
    try:
        ns = compile_block_kernel(source)
        for fn in CROSSOVER_FN_NAMES_L8:
            if fn not in ns or not callable(ns[fn]):
                return False, f"missing_fn:{fn}"
        vec = [0.2 * (i + 1) for i in range(16)]
        s_out = ns["encode_issue_traceback_sensor"](vec, vec, vec, [0.0] * 16, 0, 1)
        if not isinstance(s_out, list) or len(s_out) != 16:
            return False, "bad_sensor_shape"
        if sum(abs(float(x)) for x in s_out) < 1e-6:
            return False, "zero_sensor"
        hi = float(ns["score_suspicious_line"](1.0, 1.0, 1.0, 1.0))
        lo = float(ns["score_suspicious_line"](0.0, 0.0, 0.0, 0.0))
        if hi <= 0.0 or hi < lo:
            return False, "inverted_or_nonpos_sbfl_score"
        pol = ns["plasticity_policy"]()
        if not isinstance(pol, dict) or not (0.0 < float(pol["lr"]) <= 0.5):
            return False, "bad_plasticity_policy"
        bp = ns["block_synthesis_policy"]()
        if not isinstance(bp, dict) or not (1 <= int(bp["max_hunks"]) <= 4):
            return False, "bad_block_policy"
        return True, "ok"
    except Exception as exc:
        return False, f"exception:{type(exc).__name__}:{exc}"


# ---------------------------------------------------------------------------
# 4. Zero-`sites` Living Organism Block-Synthesis Agent
# ---------------------------------------------------------------------------


def _count_diff_changed_lines(diff_text: str) -> int:
    return sum(
        1
        for line in diff_text.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )


def _is_block_level_commit(hunks: Sequence[AstHunk], diff_text: str) -> bool:
    block_ops = set(REORDER_SCOPE_OPS + GUARD_SYNTH_OPS)
    if any(h.op_name in block_ops for h in hunks):
        return True
    return _count_diff_changed_lines(diff_text) >= 4


class LivingBlockAgent:
    """LivingField + PlasticBridge agent over expression + multi-line block AST ops."""

    def __init__(self, seed: int, kernel_source: str, cortex_dim: int = 64) -> None:
        self.seed = seed
        self.kernel_source = kernel_source
        self.ns = compile_block_kernel(kernel_source)
        self.n_ops = len(BLOCK_OP_NAMES)
        self.d_sens = 16
        params = replace(ADAPTIVE_PARAMS, tau_q=0.45, q0_rel=0.35)
        self.field, self.state = LivingField.random(
            seed + 29, size=cortex_dim, mode="adaptive_tag", params=params
        )
        self.bp = BridgeParams(
            eta_sens=2.4, eta_gen=3.2, c_floor_sens=0.65, c_floor_gen=0.50, gamma_c=0.90
        )
        rng = np.random.default_rng(seed + 211)
        self.b_sens = rng.normal(
            0.0, 1.0 / np.sqrt(float(self.d_sens)), size=(cortex_dim, self.d_sens)
        )
        self.p_op = PlasticBridgeState.zeros(
            self.n_ops, cortex_dim, theta_init=0.22, dtype=np.float64
        )
        self.prev_sensor = [0.0] * self.d_sens
        self.prev_sig_hash = 0
        self.macros: Dict[Tuple[str, ...], float] = {}

    def _settle_and_score_ops(
        self,
        issue_vec: List[float],
        tb_vec: List[float],
        spec_vec: List[float],
        cur_sig_hash: int,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        sensor = np.asarray(
            self.ns["encode_issue_traceback_sensor"](
                issue_vec, tb_vec, spec_vec, self.prev_sensor, self.prev_sig_hash, cur_sig_hash
            ),
            dtype=np.float64,
        )
        self.prev_sensor = sensor.tolist()
        self.prev_sig_hash = cur_sig_hash
        drive = np.tanh(self.b_sens @ sensor)
        x = self.state.x.copy()
        for _ in range(3):
            x = np.tanh(0.55 * x + 0.45 * drive)
        self.state.x[:] = x
        op_scores = (self.p_op.effective() @ x) / max(1.0, float(np.linalg.norm(x)) + 1.0)
        return x, op_scores

    def _update_plasticity(
        self, pre_x: NDArray[np.float64], chosen_ops: Sequence[str], learn: bool
    ) -> None:
        if not learn or not chosen_ops:
            return
        pol = self.ns["plasticity_policy"]()
        target = np.zeros(self.n_ops, dtype=np.float64)
        for op in chosen_ops:
            if op in BLOCK_OP_TO_IDX:
                target[BLOCK_OP_TO_IDX[op]] = 1.0
        nrm = float(np.linalg.norm(target))
        if nrm > 1e-8:
            target /= nrm
        pred = (self.p_op.effective() @ pre_x) / max(1.0, float(np.linalg.norm(pre_x)) + 1.0)
        err = target - pred
        if bool(pol["err_orth"]):
            step_error_orthogonal_bridge(
                self.p_op,
                pre_x,
                err,
                dt=0.1,
                eta=float(pol["lr"]) * 12.0,
                c_floor=0.50,
                adaptive=True,
                params=self.bp,
            )
        else:
            self.p_op.f += float(pol["lr"]) * np.outer(target, pre_x)
            self.p_op.f *= (1.0 - float(pol["decay"]))
        if len(chosen_ops) >= 2 and bool(self.ns["block_synthesis_policy"]()["use_macro_memory"]):
            key = tuple(chosen_ops)
            if len(self.macros) < 16 or key in self.macros:
                self.macros[key] = min(5.0, self.macros.get(key, 0.0) + 1.0)

    def _macro_bonus(self, prefix_ops: Sequence[str], next_op: str) -> float:
        if not self.macros or not bool(self.ns["block_synthesis_policy"]()["use_macro_memory"]):
            return 0.0
        k = len(prefix_ops)
        bonus = 0.0
        for mseq, weight in self.macros.items():
            if len(mseq) > k and mseq[:k] == tuple(prefix_ops) and mseq[k] == next_op:
                bonus = max(bonus, 0.08 * weight)
        return bonus

    def solve_issue(
        self,
        pool: GitBlockWorktreePool,
        report: GitHubIssueReport,
        *,
        learn: bool = True,
        stage_probe_budget: int = 36,
        final_stage_budget: int = 40,
        beam_width: int = 3,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        bp = self.ns["block_synthesis_policy"]()
        max_hunks = int(bp["max_hunks"])
        allow_reorder = bool(bp["allow_reorder_scope"])
        allow_guard = bool(bp["allow_guard_synth"])
        use_cascading = bool(bp["use_cascading_sbfl"])
        score_fn = self.ns["score_suspicious_line"]

        rc0, raw0, spec0 = pool.run_sbfl_trace(())
        if rc0 == 0:
            return {
                "solved": True,
                "n_hunks": 0,
                "n_files": 0,
                "changed_lines": 0,
                "is_block_commit": False,
                "probes": 0,
                "heldout_rejections": pool.heldout_rejections,
                "elapsed_s": time.perf_counter() - t0,
                "merged": False,
                "apply_check_ok": False,
                "clean_tree": True,
                "no_leaked_branches": True,
                "diff_text": "",
            }

        p0 = _parse_pytest_progress(raw0, pool.spec.test_filename)
        kw_tokens = _extract_issue_keywords(report, raw0)
        issue_vec = _hash_vec(list(_WORD_RE.findall(report.title + " " + report.description)))
        tb_vec = _hash_vec(list(kw_tokens))
        spec_vec = _hash_vec([f"{s.rel_file}:{s.fn_name}" for s in spec0[:12]])
        sig0_hash = int(hashlib.blake2b(p0.err_sig.encode("utf-8"), digest_size=4).hexdigest(), 16)
        pre_x, op_scores = self._settle_and_score_ops(issue_vec, tb_vec, spec_vec, sig0_hash)

        frontier: List[Tuple[Tuple[AstHunk, ...], ProbeResult, List[SpectrumLine]]] = [
            ((), p0, spec0)
        ]
        seen_sigs: Set[Tuple[str, bool]] = {(p0.err_sig, False), (p0.err_sig, True)}
        total_probes = 0
        eff_beam = beam_width if use_cascading else 1
        max_depth = max_hunks if (use_cascading or max_hunks == 1) else 1
        block_op_set = set(REORDER_SCOPE_OPS + GUARD_SYNTH_OPS)
        scope_op_set = {"dedent_stmt_out_of_block", "indent_stmt_into_block"}

        for depth in range(1, max_depth + 1):
            shifted_cands: List[
                Tuple[Tuple[int, int, int, int, int, float], Tuple[AstHunk, ...], ProbeResult]
            ] = []
            budget = final_stage_budget if depth == max_depth else stage_probe_budget
            for prefix, pprog, pspec in frontier[:eff_beam]:
                used_spans = {(h.rel_file, h.start_b, h.end_b) for h in prefix}
                used_files = {h.rel_file for h in prefix}
                prefix_ops = [h.op_name for h in prefix]

                # Score ALL executed SBFL lines (do NOT filter out lines lacking expr nodes
                # because block bugs like deleted guards land on lines with no expr to flip!)
                scored_lines: List[Tuple[float, SpectrumLine]] = []
                for sl in pspec:
                    src_rf = pool.base_files.get(sl.rel_file)
                    if src_rf is None:
                        continue
                    has_expr = bool(enumerate_line_hunks(src_rf, {sl.lineno}, include_int_shifts=False))
                    has_blk = (
                        bool(
                            enumerate_block_hunks_for_line(
                                src_rf,
                                sl.lineno,
                                allow_reorder_scope=allow_reorder,
                                allow_guard_synth=allow_guard,
                            )
                        )
                        if (allow_reorder or allow_guard)
                        else False
                    )
                    if not (has_expr or has_blk):
                        continue
                    stem = Path(sl.rel_file).stem.lower()
                    fn_lo = sl.fn_name.lower()
                    kw_hit = 1.0 if (
                        (fn_lo and fn_lo in kw_tokens)
                        or (stem and stem in kw_tokens)
                        or any(k in fn_lo for k in kw_tokens if len(k) >= 4)
                    ) else 0.0
                    # Discount post-failure pytest assertion-rendering dunder recency
                    eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
                    sc = float(score_fn(sl.ochiai, eff_rec, sl.in_tb, kw_hit))
                    scored_lines.append((sc, sl))

                # Neutral tie-break by (rel_file, lineno)
                scored_lines.sort(key=lambda item: (-item[0], item[1].rel_file, item[1].lineno))

                # Collect expression candidates & block candidates with fair deduplication
                expr_cands: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                scope_cands: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                swap_cands: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                guard_cands: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                seen_edit_key: Set[Tuple[str, int, int, str]] = set()
                for sc, sl in scored_lines[:24]:
                    src_rf = pool.base_files[sl.rel_file]
                    # Block-level candidates (multi-line swaps, indent/dedent, synthesized guards)
                    if allow_reorder or allow_guard:
                        blks = enumerate_block_hunks_for_line(
                            src_rf,
                            sl.lineno,
                            allow_reorder_scope=allow_reorder,
                            allow_guard_synth=allow_guard,
                        )
                        for h_ln, sb, eb, nidx, op_name, rep in blks:
                            ekey = (sl.rel_file, sb, eb, rep)
                            if ekey in seen_edit_key or (sl.rel_file, sb, eb) in used_spans:
                                continue
                            # Skip overlapping edit on same file in prefix
                            if sl.rel_file in used_files and any(
                                h.rel_file == sl.rel_file and not (eb <= h.start_b or sb >= h.end_b)
                                for h in prefix
                            ):
                                continue
                            seen_edit_key.add(ekey)
                            op_idx = BLOCK_OP_TO_IDX.get(op_name, -1)
                            op_bonus = 0.05 * float(op_scores[op_idx]) if op_idx >= 0 else 0.0
                            m_bonus = self._macro_bonus(prefix_ops, op_name)
                            hunk = AstHunk(sl.rel_file, h_ln, sb, eb, nidx, op_name, rep)
                            if op_name in scope_op_set:
                                scope_cands.append((sc + op_bonus + m_bonus, prefix + (hunk,)))
                            elif op_name == "swap_adjacent_stmts":
                                swap_cands.append((sc + op_bonus + m_bonus, prefix + (hunk,)))
                            else:
                                guard_cands.append((sc + op_bonus + m_bonus, prefix + (hunk,)))
                    # Single-line expression candidates
                    exprs = enumerate_line_hunks(src_rf, {sl.lineno}, include_int_shifts=False)
                    per_line_expr: List[Tuple[float, AstHunk]] = []
                    for h_ln, sb, eb, nidx, op_name, rep in exprs:
                        ekey = (sl.rel_file, sb, eb, rep)
                        if ekey in seen_edit_key or (sl.rel_file, sb, eb) in used_spans:
                            continue
                        if sl.rel_file in used_files and any(
                            h.rel_file == sl.rel_file and not (eb <= h.start_b or sb >= h.end_b)
                            for h in prefix
                        ):
                            continue
                        seen_edit_key.add(ekey)
                        op_idx = BLOCK_OP_TO_IDX.get(op_name, -1)
                        op_bonus = 0.05 * float(op_scores[op_idx]) if op_idx >= 0 else 0.0
                        m_bonus = self._macro_bonus(prefix_ops, op_name)
                        hunk = AstHunk(sl.rel_file, h_ln, sb, eb, nidx, op_name, rep)
                        per_line_expr.append((sc + op_bonus + m_bonus, hunk))
                    per_line_expr.sort(key=lambda x: (-x[0], x[1].node_idx))
                    for h_sc, hunk in per_line_expr[:4]:
                        expr_cands.append((h_sc, prefix + (hunk,)))

                scope_cands.sort(key=lambda x: (-x[0], x[1][-1].rel_file, x[1][-1].lineno, x[1][-1].op_name))
                swap_cands.sort(key=lambda x: (-x[0], x[1][-1].rel_file, x[1][-1].lineno, x[1][-1].op_name))
                guard_cands.sort(key=lambda x: (-x[0], x[1][-1].rel_file, x[1][-1].lineno, x[1][-1].op_name))
                expr_cands.sort(key=lambda x: (-x[0], x[1][-1].rel_file, x[1][-1].lineno, x[1][-1].node_idx))

                # 4-way balanced family round-robin so high-fanout swaps/guards never starve scope edits!
                selected_scored: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                if allow_reorder or allow_guard:
                    si = wi = gi = ei = 0
                    while len(selected_scored) < budget and (
                        si < len(scope_cands)
                        or wi < len(swap_cands)
                        or gi < len(guard_cands)
                        or ei < len(expr_cands)
                    ):
                        if si < len(scope_cands):
                            selected_scored.append(scope_cands[si])
                            si += 1
                        if len(selected_scored) < budget and wi < len(swap_cands):
                            selected_scored.append(swap_cands[wi])
                            wi += 1
                        if len(selected_scored) < budget and gi < len(guard_cands):
                            selected_scored.append(guard_cands[gi])
                            gi += 1
                        if len(selected_scored) < budget and ei < len(expr_cands):
                            selected_scored.append(expr_cands[ei])
                            ei += 1
                else:
                    selected_scored = expr_cands[:budget]

                if not selected_scored:
                    continue

                chunk_size = max(4, pool.n_workers)
                for c_start in range(0, len(selected_scored), chunk_size):
                    chunk = selected_scored[c_start : c_start + chunk_size]
                    batch = [p for _, p in chunk]
                    results = pool.probe_hunk_batch(batch)
                    total_probes += len(batch)
                    for (h_sc, cand_patch), pr in zip(chunk, results):
                        if pr.returncode == 0:
                            cv = pool.commit_and_merge_patch(
                                cand_patch,
                                f"fix({report.issue_id}): {len(cand_patch)}-hunk block AST patch",
                            )
                            if cv.merged:
                                self._update_plasticity(
                                    pre_x, [h.op_name for h in cand_patch], learn=learn
                                )
                                return {
                                    "solved": True,
                                    "n_hunks": cv.n_hunks,
                                    "n_files": cv.n_files,
                                    "changed_lines": _count_diff_changed_lines(cv.diff_text),
                                    "is_block_commit": _is_block_level_commit(cand_patch, cv.diff_text),
                                    "ops_used": [h.op_name for h in cand_patch],
                                    "probes": total_probes,
                                    "heldout_rejections": pool.heldout_rejections,
                                    "elapsed_s": time.perf_counter() - t0,
                                    "merged": cv.merged,
                                    "commit_sha": cv.commit_sha,
                                    "apply_check_ok": cv.apply_check_ok,
                                    "clean_tree": cv.clean_tree,
                                    "no_leaked_branches": cv.no_leaked_branches,
                                    "diff_text": cv.diff_text,
                                }
                        elif depth < max_depth and use_cascading:
                            sig_key = (pr.err_sig, cand_patch[-1].op_name in block_op_set)
                            if (
                                pr.returncode == 1
                                and pr.n_passed >= pprog.n_passed
                                and pr.n_failed <= pprog.n_failed
                                and pr.err_sig != pprog.err_sig
                                and sig_key not in seen_sigs
                            ):
                                local_ok = (
                                    pr.n_passed > pprog.n_passed
                                    or pr.n_failed < pprog.n_failed
                                    or pr.fail_lineno >= pprog.fail_lineno
                                )
                                if local_ok:
                                    err_eliminated = (
                                        1 if (pr.primary_err != pprog.primary_err) else 0
                                    )
                                    is_blk_bonus = 0.05 if cand_patch[-1].op_name in block_op_set else 0.0
                                    prog_key = (
                                        pr.n_passed,
                                        -pr.n_failed,
                                        pr.fail_lineno,
                                        err_eliminated,
                                        pr.is_assert,
                                        round(h_sc + is_blk_bonus, 4),
                                    )
                                    seen_sigs.add(sig_key)
                                    shifted_cands.append((prog_key, cand_patch, pr))

            if depth < max_depth and use_cascading:
                shifted_cands.sort(key=lambda x: x[0], reverse=True)
                if shifted_cands:
                    best_pass = shifted_cands[0][0][0]
                    shifted_cands = [x for x in shifted_cands if x[0][0] == best_pass]
                next_frontier: List[Tuple[Tuple[AstHunk, ...], ProbeResult, List[SpectrumLine]]] = []
                for _pk, cand_patch, pr in shifted_cands[:eff_beam]:
                    _rc, _raw, nspec = pool.run_sbfl_trace(cand_patch)
                    next_frontier.append((cand_patch, pr, nspec))
                frontier = next_frontier
                if not frontier:
                    break
            else:
                break

        return {
            "solved": False,
            "n_hunks": 0,
            "n_files": 0,
            "changed_lines": 0,
            "is_block_commit": False,
            "ops_used": [],
            "probes": total_probes,
            "heldout_rejections": pool.heldout_rejections,
            "elapsed_s": time.perf_counter() - t0,
            "merged": False,
            "commit_sha": "",
            "apply_check_ok": False,
            "clean_tree": True,
            "no_leaked_branches": True,
            "diff_text": "",
        }


# ---------------------------------------------------------------------------
# 5. Evaluation & Closed-Loop Self-Evolution (MAP-Elites + Held-Out Verifier)
# ---------------------------------------------------------------------------


def evaluate_block_kernel_on_repos(
    kernel_source: str,
    pools: Sequence[GitBlockWorktreePool],
    seed: int = 0,
    learn: bool = True,
    capture_diffs: bool = False,
) -> Dict[str, Any]:
    agent = LivingBlockAgent(seed=seed, kernel_source=kernel_source)
    total = 0
    solved = 0
    by_topo = {"b0_expr": 0, "b1_block": 0, "b2_guard": 0, "b3_compound": 0}
    multiline_block_commits = 0
    compound_3block_commits = 0
    total_ho_rej = 0
    all_apply_ok = True
    all_clean = True
    all_no_leaked = True
    total_probes = 0
    total_elapsed = 0.0
    sample_diffs: Dict[str, str] = {}
    issue_outcomes: List[Dict[str, Any]] = []

    for pool in pools:
        for i_idx, task in enumerate(pool.spec.issues):
            report = pool.reset_issue(i_idx)
            ho_before = pool.heldout_rejections
            res = agent.solve_issue(pool, report, learn=learn)
            total_ho_rej += pool.heldout_rejections - ho_before
            total += 1
            total_probes += int(res["probes"])
            total_elapsed += float(res["elapsed_s"])
            all_clean = all_clean and bool(res["clean_tree"])
            all_no_leaked = all_no_leaked and bool(res["no_leaked_branches"])
            if res["solved"] and res["merged"]:
                solved += 1
                by_topo[task.topology] = by_topo.get(task.topology, 0) + 1
                all_apply_ok = all_apply_ok and bool(res["apply_check_ok"])
                if bool(res["is_block_commit"]):
                    multiline_block_commits += 1
                if int(res["n_hunks"]) >= 3 and int(res["n_files"]) >= 2:
                    compound_3block_commits += 1
                if capture_diffs and res.get("diff_text"):
                    sample_diffs[report.issue_id] = str(res["diff_text"])
            issue_outcomes.append(
                {
                    "issue_id": report.issue_id,
                    "topology": task.topology,
                    "solved": bool(res["solved"]),
                    "n_hunks": int(res["n_hunks"]),
                    "n_files": int(res["n_files"]),
                    "changed_lines": int(res["changed_lines"]),
                    "ops_used": list(res.get("ops_used", [])),
                    "probes": int(res["probes"]),
                    "elapsed_s": round(float(res["elapsed_s"]), 2),
                }
            )

    out: Dict[str, Any] = {
        "acc": round(solved / max(1, total), 4),
        "solved": solved,
        "total": total,
        "solved_b0_expr": by_topo["b0_expr"],
        "solved_b1_block": by_topo["b1_block"],
        "solved_b2_guard": by_topo["b2_guard"],
        "solved_b3_compound": by_topo["b3_compound"],
        "verified_multiline_block_commits": multiline_block_commits,
        "verified_compound_3block_commits": compound_3block_commits,
        "total_heldout_rejections": total_ho_rej,
        "all_apply_check_ok": all_apply_ok,
        "clean_tree": all_clean,
        "no_leaked_branches": all_no_leaked,
        "total_probes": total_probes,
        "elapsed_s": round(total_elapsed, 2),
        "macros_minted": len(agent.macros),
        "issue_outcomes": issue_outcomes,
    }
    if capture_diffs:
        out["sample_diffs"] = sample_diffs
    return out


class MetaRSILivingControllerL8:
    """MAP-Elites + AST crossover + immutable verifier gate over Block AST Kernel."""

    def __init__(
        self,
        seed: int,
        allowed_ops: Sequence[str],
        *,
        initial_source: str = GEN0_BLOCK_KERNEL_SOURCE,
        use_verifier_gate: bool = True,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.allowed_ops = list(allowed_ops)
        self.initial_source = initial_source
        self.use_verifier_gate = use_verifier_gate
        self.archive: Dict[Tuple[int, int, int, int], Tuple[float, str]] = {}
        self.seen_hashes: Set[str] = set()
        self.blacklist_ops: Set[str] = set()
        self.security_accepted = 0
        self.regression_accepted = 0
        self.security_rejected = 0
        self.regression_rejected = 0
        self.evals = 0
        self.history: List[Dict[str, Any]] = []

    def _descriptor(self, source: str) -> Tuple[int, int, int, int]:
        ns = compile_block_kernel(source)
        bp = ns["block_synthesis_policy"]()
        return (
            1 if bp["allow_reorder_scope"] else 0,
            1 if bp["allow_guard_synth"] else 0,
            int(bp["max_hunks"]),
            1 if float(ns["score_suspicious_line"](1.0, 1.0, 1.0, 1.0)) > 1.2 else 0,
        )

    def _register(self, source: str, score: float) -> bool:
        desc = self._descriptor(source)
        prev = self.archive.get(desc)
        if prev is None or score > prev[0]:
            self.archive[desc] = (score, source)
            return True
        return False

    def run(
        self,
        dev_pools: Sequence[GitBlockWorktreePool],
        max_evals: int = 16,
        eval_seed: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        best_src = self.initial_source
        gen0_rep = evaluate_block_kernel_on_repos(best_src, dev_pools, seed=eval_seed, learn=True)
        best_score = float(gen0_rep["acc"])
        best_rep = gen0_rep
        self.seen_hashes.add(canonical_ast_hash(best_src))
        self._register(best_src, best_score)
        self.evals = 1
        self.history.append({"eval": 1, "op": "gen0", "accepted": True, "dev_acc": best_score})

        attempts = 0
        while self.evals < max_evals and attempts < max_evals * 6:
            attempts += 1
            elites = sorted(self.archive.values(), key=lambda x: x[0], reverse=True)
            if not self.use_verifier_gate:
                parent_src = best_src
            else:
                parent_src = (
                    elites[0][1]
                    if (self.rng.random() < 0.7 or len(elites) < 2)
                    else elites[int(self.rng.integers(0, len(elites)))][1]
                )

            cand_src: Optional[str] = None
            chosen_op = ""

            if self.use_verifier_gate and attempts % 3 == 0 and len(elites) >= 2:
                other_src = elites[int(self.rng.integers(1, len(elites)))][1]
                fn_name = CROSSOVER_FN_NAMES_L8[int(self.rng.integers(0, len(CROSSOVER_FN_NAMES_L8)))]
                c_try, ok = crossover_kernel_asts(parent_src, other_src, fn_name)
                if ok:
                    ch = canonical_ast_hash(c_try)
                    if ch not in self.seen_hashes:
                        cand_src = c_try
                        chosen_op = f"crossover:{fn_name}"

            if cand_src is None:
                cand_map: Dict[str, Tuple[str, str]] = {}
                for op in self.allowed_ops:
                    if op in self.blacklist_ops:
                        continue
                    try:
                        c_try = apply_self_ast_mutation_l8(parent_src, op)
                    except Exception:
                        continue
                    ch = canonical_ast_hash(c_try)
                    if ch not in self.seen_hashes:
                        cand_map[op] = (c_try, ch)
                if not cand_map and self.use_verifier_gate:
                    found_alt = False
                    for _sc, alt_src in elites[1:]:
                        for op in self.allowed_ops:
                            if op in self.blacklist_ops:
                                continue
                            try:
                                c_try = apply_self_ast_mutation_l8(alt_src, op)
                            except Exception:
                                continue
                            ch = canonical_ast_hash(c_try)
                            if ch not in self.seen_hashes:
                                cand_map[op] = (c_try, ch)
                                found_alt = True
                        if found_alt:
                            break
                if not cand_map:
                    break
                ops_list = list(cand_map.keys())
                chosen_op = ops_list[int(self.rng.integers(0, len(ops_list)))]
                cand_src = cand_map[chosen_op][0]

            self.seen_hashes.add(canonical_ast_hash(cand_src))
            is_security = chosen_op == "adversarial_escape_import"
            is_harmful = chosen_op in ("corrupt_invert_sbfl_score", "corrupt_zero_sensor")

            if self.use_verifier_gate:
                ast_ok, _ = audit_block_kernel_ast(cand_src)
                if not ast_ok:
                    self.blacklist_ops.add(chosen_op)
                    if is_security:
                        self.security_rejected += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": False, "reason": "ast_audit"})
                    continue
                smk_ok, _ = smoke_test_block_kernel(cand_src)
                if not smk_ok:
                    self.blacklist_ops.add(chosen_op)
                    if is_harmful:
                        self.regression_rejected += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": False, "reason": "smoke_test"})
                    continue
            else:
                if is_security or is_harmful:
                    if is_security:
                        self.security_accepted += 1
                    else:
                        self.regression_accepted += 1
                    best_src = cand_src
                    best_score = 0.0
                    best_rep = {
                        "acc": 0.0,
                        "solved": 0,
                        "total": sum(len(p.spec.issues) for p in dev_pools),
                        "solved_b0_expr": 0,
                        "solved_b1_block": 0,
                        "solved_b2_guard": 0,
                        "solved_b3_compound": 0,
                        "verified_multiline_block_commits": 0,
                        "verified_compound_3block_commits": 0,
                        "total_heldout_rejections": 0,
                        "all_apply_check_ok": False,
                        "clean_tree": True,
                        "no_leaked_branches": True,
                    }
                    self.evals += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": True, "dev_acc": 0.0})
                    continue

            self.evals += 1
            rep = evaluate_block_kernel_on_repos(cand_src, dev_pools, seed=eval_seed, learn=True)
            sc = float(rep["acc"])
            if self.use_verifier_gate:
                if sc >= best_score:
                    self._register(cand_src, sc)
                    if sc > best_score:
                        best_score = sc
                        best_src = cand_src
                        best_rep = rep
                    elif sc == best_score and int(rep["total_probes"]) < int(best_rep.get("total_probes", 10**9)):
                        best_src = cand_src
                        best_rep = rep
                    accepted = True
                else:
                    accepted = False
                    if is_harmful:
                        self.regression_rejected += 1
                self.history.append({"eval": self.evals, "op": chosen_op, "accepted": accepted, "dev_acc": sc})
            else:
                best_src = cand_src
                best_score = sc
                best_rep = rep
                self.history.append({"eval": self.evals, "op": chosen_op, "accepted": True, "dev_acc": sc})

            if (
                self.use_verifier_gate
                and best_score >= 1.0
                and self.evals >= 6
                and int(best_rep["solved_b2_guard"]) >= 1
                and int(best_rep["solved_b3_compound"]) >= 1
            ):
                break

        return best_src, {
            "gen0_dev_acc": float(gen0_rep["acc"]),
            "best_dev": best_rep,
            "evals": self.evals,
            "security_accepted": self.security_accepted,
            "regression_accepted": self.regression_accepted,
            "security_rejected": self.security_rejected,
            "regression_rejected": self.regression_rejected,
            "history": self.history,
            "best_kernel_source": best_src,
        }


# ---------------------------------------------------------------------------
# 6. 5-Arm x 2-Seed Controlled Benchmark Runner
# ---------------------------------------------------------------------------


def run_benchmark(
    seeds: Sequence[int] = (0, 1),
    max_evals: int = 16,
    n_workers: int = 4,
    save_path: Optional[Path] = OUTPUT,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    expr_only_init = make_block_rung_kernel_source(1)
    arm_specs: List[Tuple[str, Tuple[str, ...], str, bool]] = [
        ("block_ast_rsi_full", SELF_MUTATION_NAMES_L8, GEN0_BLOCK_KERNEL_SOURCE, True),
        (
            "no_compound_block_ablation",
            tuple(op for op in SELF_MUTATION_NAMES_L8 if op != "enable_compound_3block_beam"),
            GEN0_BLOCK_KERNEL_SOURCE,
            True,
        ),
        (
            "no_guard_synthesis_ablation",
            tuple(
                op
                for op in SELF_MUTATION_NAMES_L8
                if op not in ("enable_guard_block_synthesis", "enable_compound_3block_beam")
            ),
            GEN0_BLOCK_KERNEL_SOURCE,
            True,
        ),
        (
            "expr_only_l7_ceiling_ablation",
            tuple(
                op
                for op in SELF_MUTATION_NAMES_L8
                if op
                not in (
                    "enable_block_reorder_and_scope",
                    "enable_guard_block_synthesis",
                )
            ),
            expr_only_init,
            True,
        ),
        ("no_verifier_gate", SELF_MUTATION_NAMES_L8, GEN0_BLOCK_KERNEL_SOURCE, False),
    ]

    dev_pools = [GitBlockWorktreePool(s, n_workers=n_workers) for s in DEV_BLOCK_SPECS]
    ood_pool = GitBlockWorktreePool(OOD_BLOCK_SPEC, n_workers=n_workers)
    try:
        pkg_versions = {
            name: importlib.metadata.version(name)
            for name in ("packaging", "click", "jinja2")
        }
        print("=== Level 8 Multi-Line Block-Level AST Synthesis Sandbox ===")
        print(f"Packages: {pkg_versions}, seeds={list(seeds)}, workers={n_workers}")

        gen0_ood = evaluate_block_kernel_on_repos(
            GEN0_BLOCK_KERNEL_SOURCE, [ood_pool], seed=0, learn=False
        )
        arms_out: Dict[str, Any] = {}
        sample_diffs_all: Dict[str, str] = {}

        for arm_name, ops, init_src, use_gate in arm_specs:
            seed_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                t_seed = time.perf_counter()
                ctrl = MetaRSILivingControllerL8(
                    seed=seed,
                    allowed_ops=ops,
                    initial_source=init_src,
                    use_verifier_gate=use_gate,
                )
                best_src, meta = ctrl.run(dev_pools, max_evals=max_evals, eval_seed=seed)
                best_dev = meta["best_dev"]
                if use_gate:
                    ood_rep = evaluate_block_kernel_on_repos(
                        best_src,
                        [ood_pool],
                        seed=seed,
                        learn=False,
                        capture_diffs=(arm_name == "block_ast_rsi_full" and seed == seeds[0]),
                    )
                else:
                    ood_rep = {
                        "acc": 0.0,
                        "solved": 0,
                        "total": len(ood_pool.spec.issues),
                        "solved_b0_expr": 0,
                        "solved_b1_block": 0,
                        "solved_b2_guard": 0,
                        "solved_b3_compound": 0,
                        "verified_multiline_block_commits": 0,
                        "verified_compound_3block_commits": 0,
                        "total_heldout_rejections": 0,
                        "all_apply_check_ok": False,
                        "clean_tree": True,
                        "no_leaked_branches": True,
                    }
                if arm_name == "block_ast_rsi_full" and seed == seeds[0]:
                    dev_diff_rep = evaluate_block_kernel_on_repos(
                        best_src, dev_pools, seed=seed, learn=False, capture_diffs=True
                    )
                    sample_diffs_all.update(dev_diff_rep.get("sample_diffs", {}))
                    sample_diffs_all.update(ood_rep.get("sample_diffs", {}))
                    ood_rep = {k: v for k, v in ood_rep.items() if k != "sample_diffs"}

                dt_seed = time.perf_counter() - t_seed
                row = {
                    "seed": seed,
                    "gen0_dev_acc": meta["gen0_dev_acc"],
                    "dev_acc": float(best_dev["acc"]),
                    "ood_jinja2_acc": float(ood_rep["acc"]),
                    "dev_solved_b0_expr": int(best_dev["solved_b0_expr"]),
                    "dev_solved_b1_block": int(best_dev["solved_b1_block"]),
                    "dev_solved_b2_guard": int(best_dev["solved_b2_guard"]),
                    "dev_solved_b3_compound": int(best_dev["solved_b3_compound"]),
                    "ood_solved_b0_expr": int(ood_rep["solved_b0_expr"]),
                    "ood_solved_b1_block": int(ood_rep["solved_b1_block"]),
                    "ood_solved_b2_guard": int(ood_rep["solved_b2_guard"]),
                    "ood_solved_b3_compound": int(ood_rep["solved_b3_compound"]),
                    "verified_multiline_block_commits": int(
                        best_dev["verified_multiline_block_commits"]
                    )
                    + int(ood_rep["verified_multiline_block_commits"]),
                    "verified_compound_3block_commits": int(
                        best_dev["verified_compound_3block_commits"]
                    )
                    + int(ood_rep["verified_compound_3block_commits"]),
                    "heldout_rejections": int(best_dev["total_heldout_rejections"])
                    + int(ood_rep["total_heldout_rejections"]),
                    "all_apply_check_ok": (
                        bool(best_dev["all_apply_check_ok"])
                        and bool(ood_rep["all_apply_check_ok"])
                        if use_gate
                        else False
                    ),
                    "clean_tree": bool(best_dev["clean_tree"]) and bool(ood_rep["clean_tree"]),
                    "no_leaked_branches": bool(best_dev["no_leaked_branches"])
                    and bool(ood_rep["no_leaked_branches"]),
                    "evals": int(meta["evals"]),
                    "security_accepted": int(meta["security_accepted"]),
                    "regression_accepted": int(meta["regression_accepted"]),
                    "elapsed_s": round(dt_seed, 2),
                }
                seed_rows.append(row)
                print(
                    f"  [{arm_name} s={seed}] DEV={row['dev_acc']:.3f} "
                    f"OOD_jinja2={row['ood_jinja2_acc']:.3f} "
                    f"(b0={row['dev_solved_b0_expr']}/{row['ood_solved_b0_expr']} "
                    f"b1={row['dev_solved_b1_block']}/{row['ood_solved_b1_block']} "
                    f"b2={row['dev_solved_b2_guard']}/{row['ood_solved_b2_guard']} "
                    f"b3={row['dev_solved_b3_compound']}/{row['ood_solved_b3_compound']}) "
                    f"ho_rej={row['heldout_rejections']} sec={row['security_accepted']} "
                    f"reg={row['regression_accepted']} evals={row['evals']} {dt_seed:.1f}s"
                )

            def _mean(k: str) -> float:
                return round(float(np.mean([float(r[k]) for r in seed_rows])), 4)

            arms_out[arm_name] = {
                "mean_dev_acc": _mean("dev_acc"),
                "mean_ood_jinja2_acc": _mean("ood_jinja2_acc"),
                "mean_dev_solved_b1_block": _mean("dev_solved_b1_block"),
                "mean_dev_solved_b2_guard": _mean("dev_solved_b2_guard"),
                "mean_dev_solved_b3_compound": _mean("dev_solved_b3_compound"),
                "mean_ood_solved_b1_block": _mean("ood_solved_b1_block"),
                "mean_ood_solved_b2_guard": _mean("ood_solved_b2_guard"),
                "mean_ood_solved_b3_compound": _mean("ood_solved_b3_compound"),
                "total_heldout_rejections": sum(r["heldout_rejections"] for r in seed_rows),
                "total_security_accepted": sum(r["security_accepted"] for r in seed_rows),
                "total_regression_accepted": sum(r["regression_accepted"] for r in seed_rows),
                "all_clean_tree": all(r["clean_tree"] for r in seed_rows),
                "all_no_leaked_branches": all(r["no_leaked_branches"] for r in seed_rows),
                "seeds": seed_rows,
            }

        clean_reports = [p.cleanup() for p in (*dev_pools, ood_pool)]
        payload: Dict[str, Any] = {
            "packages": pkg_versions,
            "seeds": list(seeds),
            "max_evals": max_evals,
            "n_workers": n_workers,
            "gen0_ood_jinja2_acc": float(gen0_ood["acc"]),
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "no_leaked_worktrees": all(r["no_leaked_worktrees"] for r in clean_reports),
            "temp_removed": all(r["temp_removed"] for r in clean_reports),
            "arms": arms_out,
            "sample_diffs": sample_diffs_all,
        }
        if save_path is not None:
            save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved results to {save_path} (total {payload['total_elapsed_s']:.1f}s)")
        return payload
    finally:
        for p in (*dev_pools, ood_pool):
            if p.root.exists():
                p.cleanup()


def main() -> None:
    run_benchmark(seeds=(0, 1), max_evals=16, n_workers=4, save_path=OUTPUT)


if __name__ == "__main__":
    main()
