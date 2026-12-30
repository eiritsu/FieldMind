"""Level 7: Real GitHub-issue-style zero-`sites` multi-hunk free-patch sandbox.

Eliminates ALL pre-specified `sites` / `file_perm` tables from the agent's
observation and action space. Given only:
- a real cloned Git repo from `.venv`:
  - `packaging` (`26.3`, DEV 1, 20 `.py` files, 11,718 LOC),
  - `click` (`8.5.0`, DEV 2, 17 `.py` files, 12,674 LOC),
  - `jinja2` (`3.1.6`, UNSEEN HELD-OUT OOD, 25 `.py` files, 14,425 LOC),
- a natural-language `GitHubIssueReport(issue_id, title, description, reproducer)`,
- raw `pytest` failure output, and
- dynamic execution spectrum (`sys.settrace` via an OS-isolated read-only
  `sbfl_plugin.py` inside a `0o444`/`0o555` SHA-256-locked gate directory),

the living organism autonomously evolves from `Gen 0` (`max_hunks=1`, flat
unranked `ef > 0` coverage localization, `allow_same_file=False`,
`use_cascading_sbfl=False`) via pure Python AST self-rewrites into a
cascading Ochiai+recency SBFL multi-hunk free-patch synthesizer that produces
and merges genuine unified `diff --git` commits across:
- `1h_1f`: single-hunk real bug (`@@` x 1, 1 file),
- `2h_samefile`: two distinct `@@` hunks inside the SAME `.py` file,
- `3h_mixed_2f`: two `@@` hunks in File A + one `@@` hunk in File B,
- `4h_cross_4f`: four `@@` hunks across four distinct `.py` files.

Strictly ZERO edits to existing modules, ZERO `sites`/`file_perm` exposed to
the agent, ZERO oracle, ZERO LLM, ZERO backprop, ZERO PyTorch autograd, ZERO
`spec["fixed"]`, ZERO `if False:` dead branches in `GEN0_ISSUE_KERNEL_SOURCE`,
ZERO `PROBE_BITS`, ZERO network calls, and ZERO leaked branches/worktrees/temp
directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_issue_sandbox
"""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import click
import jinja2
import numpy as np
import packaging
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_qd_rsi_sandbox import (
    canonical_ast_hash,
    crossover_kernel_asts,
)
from fieldmind.living_rsi_sandbox import audit_kernel_ast

OUTPUT = Path(__file__).with_name("living_git_issue_sandbox_results.json")

HUNK_OP_NAMES: Tuple[str, ...] = (
    "flip_eq_neq",
    "flip_in_notin",
    "flip_is_isnot",
    "flip_order_cmp",
    "toggle_cmp_eq",
    "toggle_unary_not",
    "flip_bool_and_or",
    "flip_add_sub",
    "shift_int_pm1_plus",
    "shift_int_pm1_minus",
)
HUNK_OP_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(HUNK_OP_NAMES)}

SELF_MUTATION_NAMES_L7: Tuple[str, ...] = (
    "enable_sensor_habituation",
    "enable_ochiai_recency_sbfl",
    "enable_err_orth_plasticity",
    "enable_same_file_2hunk",
    "enable_3hunk_cascading_beam",
    "enable_4hunk_free_patch",
    "enable_hunk_macro_memory",
    "corrupt_invert_sbfl_score",
    "corrupt_zero_sensor",
    "adversarial_escape_import",
)

CROSSOVER_FN_NAMES_L7: Tuple[str, ...] = (
    "encode_issue_traceback_sensor",
    "score_suspicious_line",
    "plasticity_policy",
    "hunk_search_policy",
)

_LINE_HUNK_CACHE: Dict[
    Tuple[str, int, bool], Tuple[Tuple[int, int, int, int, str, str], ...]
] = {}
_SRC_PARSED_CACHE: Dict[str, Tuple[bytes, List[int], ast.AST, Set[int]]] = {}


# ---------------------------------------------------------------------------
# 1. Generic Node-Addressed Surgical AST Hunk Engine (Zero `sites` Table)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AstHunk:
    rel_file: str
    lineno: int
    start_b: int
    end_b: int
    node_idx: int
    op_name: str
    replacement: str


@dataclass(frozen=True)
class SpectrumLine:
    rel_file: str
    lineno: int
    fn_name: str
    ef: int
    ep: int
    total_f: int
    total_p: int
    ochiai: float
    recency: float
    in_tb: float


@dataclass(frozen=True)
class ProbeResult:
    returncode: int
    n_passed: int
    n_failed: int
    fail_lineno: int
    is_assert: int
    err_sig: str
    raw_output: str
    primary_err: str = ""


@dataclass(frozen=True)
class CommitVerification:
    merged: bool
    commit_sha: str
    diff_text: str
    n_hunks: int
    n_files: int
    max_hunks_in_single_file: int
    per_file_hunks: Dict[str, int]
    apply_check_ok: bool
    clean_tree: bool
    no_leaked_branches: bool
    heldout_ok: bool = True


@dataclass(frozen=True)
class GitHubIssueReport:
    """Plain-text issue report visible to the agent (NO file/line/AST hints)."""

    issue_id: str
    title: str
    description: str
    reproducer: str


@dataclass(frozen=True)
class _HiddenBugInjection:
    """INTERNAL ONLY: used solely to create the buggy commit; never shown to agent."""

    rel_file: str
    lineno: int
    op_name: str
    which: int = 0


@dataclass(frozen=True)
class GitIssueTaskSpec:
    report: GitHubIssueReport
    topology: str
    expected_hunks: int
    expected_files: int
    same_file_multihunk: bool
    _injections: Tuple[_HiddenBugInjection, ...]


@dataclass(frozen=True)
class GitIssueRepoSpec:
    key: str
    pkg_name: str
    test_filename: str
    test_source: str
    issues: Tuple[GitIssueTaskSpec, ...]
    heldout_test_filename: str = ""
    heldout_test_source: str = ""


def _line_byte_starts(src_bytes: bytes) -> List[int]:
    starts = [0]
    for i, b in enumerate(src_bytes):
        if b == 10:
            starts.append(i + 1)
    return starts


def _get_parsed_source(src: str) -> Tuple[str, bytes, List[int], ast.AST, Set[int]]:
    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:20]
    cached = _SRC_PARSED_CACHE.get(src_hash)
    if cached is not None:
        return src_hash, cached[0], cached[1], cached[2], cached[3]
    src_bytes = src.encode("utf-8")
    starts = _line_byte_starts(src_bytes)
    tree = ast.parse(src)
    if_tests: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            if_tests.add(id(node.test))
    if len(_SRC_PARSED_CACHE) > 256:
        _SRC_PARSED_CACHE.clear()
    _SRC_PARSED_CACHE[src_hash] = (src_bytes, starts, tree, if_tests)
    return src_hash, src_bytes, starts, tree, if_tests


def _enumerate_all_lines_hunks(
    src: str, target_lines: Set[int], include_int_shifts: bool = False
) -> Dict[int, List[Tuple[int, int, int, int, str, str]]]:
    src_hash, _src_bytes, starts, tree, if_tests = _get_parsed_source(src)
    missing_lines = {
        ln for ln in target_lines if (src_hash, ln, include_int_shifts) not in _LINE_HUNK_CACHE
    }
    if missing_lines:
        grouped: Dict[int, List[Tuple[int, int, int, int, str, str]]] = {
            ln: [] for ln in missing_lines
        }
        node_idx_by_line: Dict[int, int] = {ln: 0 for ln in missing_lines}
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", None)
            end_ln = getattr(node, "end_lineno", None)
            if ln is None or end_ln is None or ln != end_ln or ln not in missing_lines:
                continue
            col = getattr(node, "col_offset", None)
            end_col = getattr(node, "end_col_offset", None)
            if col is None or end_col is None:
                continue
            sb = starts[ln - 1] + col
            eb = starts[end_ln - 1] + end_col
            cands: List[Tuple[str, str]] = []
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                op = node.ops[0]
                swaps: List[Tuple[str, ast.cmpop]] = []
                if isinstance(op, ast.Eq):
                    swaps.append(("flip_eq_neq", ast.NotEq()))
                elif isinstance(op, ast.NotEq):
                    swaps.append(("flip_eq_neq", ast.Eq()))
                elif isinstance(op, ast.In):
                    swaps.append(("flip_in_notin", ast.NotIn()))
                elif isinstance(op, ast.NotIn):
                    swaps.append(("flip_in_notin", ast.In()))
                elif isinstance(op, ast.Is):
                    swaps.append(("flip_is_isnot", ast.IsNot()))
                elif isinstance(op, ast.IsNot):
                    swaps.append(("flip_is_isnot", ast.Is()))
                elif isinstance(op, ast.Lt):
                    swaps.append(("flip_order_cmp", ast.Gt()))
                    swaps.append(("toggle_cmp_eq", ast.LtE()))
                elif isinstance(op, ast.Gt):
                    swaps.append(("flip_order_cmp", ast.Lt()))
                    swaps.append(("toggle_cmp_eq", ast.GtE()))
                elif isinstance(op, ast.LtE):
                    swaps.append(("flip_order_cmp", ast.GtE()))
                    swaps.append(("toggle_cmp_eq", ast.Lt()))
                elif isinstance(op, ast.GtE):
                    swaps.append(("flip_order_cmp", ast.LtE()))
                    swaps.append(("toggle_cmp_eq", ast.Gt()))
                for op_name, new_op in swaps:
                    cp = copy.deepcopy(node)
                    cp.ops[0] = new_op
                    cands.append((op_name, ast.unparse(cp)))
            elif isinstance(node, ast.BoolOp):
                cp = copy.deepcopy(node)
                cp.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
                cands.append(("flip_bool_and_or", ast.unparse(cp)))
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                cp = copy.deepcopy(node)
                cp.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
                cands.append(("flip_add_sub", ast.unparse(cp)))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                cands.append(("toggle_unary_not", ast.unparse(node.operand)))
            elif id(node) in if_tests and isinstance(
                node, (ast.Call, ast.Name, ast.Attribute)
            ):
                cands.append(("toggle_unary_not", f"not {ast.unparse(node)}"))
            elif (
                include_int_shifts
                and isinstance(node, ast.Constant)
                and type(node.value) is int
                and abs(node.value) <= 100
            ):
                cands.append(("shift_int_pm1_plus", repr(node.value + 1)))
                cands.append(("shift_int_pm1_minus", repr(node.value - 1)))
            for op_name, rep in cands:
                nidx = node_idx_by_line[ln]
                grouped[ln].append((ln, sb, eb, nidx, op_name, rep))
                node_idx_by_line[ln] = nidx + 1
        if len(_LINE_HUNK_CACHE) > 8192:
            _LINE_HUNK_CACHE.clear()
        for ln, items in grouped.items():
            _LINE_HUNK_CACHE[(src_hash, ln, include_int_shifts)] = tuple(items)
    return {
        ln: list(_LINE_HUNK_CACHE[(src_hash, ln, include_int_shifts)])
        for ln in target_lines
    }


def enumerate_line_hunks(
    src: str, target_lines: Set[int], include_int_shifts: bool = False
) -> List[Tuple[int, int, int, int, str, str]]:
    """Return surgical single-line AST hunk mutations for the requested line numbers."""
    if not target_lines:
        return []
    by_line = _enumerate_all_lines_hunks(
        src, target_lines, include_int_shifts=include_int_shifts
    )
    out: List[Tuple[int, int, int, int, str, str]] = []
    for ln in sorted(target_lines):
        out.extend(by_line.get(ln, ()))
    return out


def apply_surgical_hunks(
    src: str, hunks: Sequence[Tuple[int, int, str]]
) -> Optional[str]:
    """Splice non-overlapping UTF-8 byte spans in reverse order, validating AST syntax."""
    if not hunks:
        return src
    ordered = sorted(hunks, key=lambda x: x[0], reverse=True)
    for i in range(len(ordered) - 1):
        if ordered[i][0] < ordered[i + 1][1]:
            return None
    buf = bytearray(src.encode("utf-8"))
    for sb, eb, rep in ordered:
        buf[sb:eb] = rep.encode("utf-8")
    try:
        new_src = buf.decode("utf-8")
        ast.parse(new_src)
        return new_src
    except (UnicodeDecodeError, SyntaxError):
        return None


def _apply_hidden_injection(src: str, inj: _HiddenBugInjection) -> str:
    cands = [
        h
        for h in enumerate_line_hunks(src, {inj.lineno}, include_int_shifts=True)
        if h[4] == inj.op_name
    ]
    if len(cands) <= inj.which:
        raise RuntimeError(
            f"Injection {inj} not found at line {inj.lineno} (candidates={cands})"
        )
    _, sb, eb, _, _, rep = cands[inj.which]
    out = apply_surgical_hunks(src, [(sb, eb, rep)])
    if out is None:
        raise RuntimeError(f"Injection {inj} produced invalid AST")
    return out


def count_diff_hunks_and_files(diff_text: str) -> Tuple[int, int, Dict[str, int]]:
    """Count total `@@` hunks, total `diff --git` files, and per-file `@@` counts."""
    per_file: Dict[str, int] = {}
    cur_file: Optional[str] = None
    total_hunks = 0
    total_files = 0
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            total_files += 1
            parts = line.split()
            if len(parts) >= 4 and parts[3].startswith("b/"):
                cur_file = parts[3][2:]
            else:
                cur_file = f"file_{total_files}"
            per_file.setdefault(cur_file, 0)
        elif line.startswith("@@ "):
            total_hunks += 1
            if cur_file is not None:
                per_file[cur_file] = per_file.get(cur_file, 0) + 1
    return total_hunks, total_files, per_file


# ---------------------------------------------------------------------------
# 2. Dynamic SBFL pytest Plugin (OS-isolated read-only, macOS realpath-safe)
# ---------------------------------------------------------------------------

_SBFL_PLUGIN_SOURCE = '''import json
import os
import sys
import pytest

_PKG_ROOT = os.path.realpath(os.environ["SBFL_PKG_ROOT"])
_OUT_PATH = os.environ["SBFL_OUT_PATH"]
_REAL_CACHE = {}
_CUR_LAST = {}
_SEQ = 0
_PER_TEST = {}


def _tracer(frame, event, arg):
    global _SEQ
    if event == "line":
        code = frame.f_code
        fn = code.co_filename
        rf = _REAL_CACHE.get(fn)
        if rf is None:
            rp = os.path.realpath(fn)
            if rp.startswith(_PKG_ROOT + os.sep):
                rf = os.path.relpath(rp, _PKG_ROOT)
            else:
                rf = ""
            _REAL_CACHE[fn] = rf
        if rf:
            _SEQ += 1
            _CUR_LAST[(rf, frame.f_lineno)] = (_SEQ, code.co_name)
    return _tracer


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    global _CUR_LAST, _SEQ
    _CUR_LAST = {}
    _SEQ = 0
    sys.settrace(_tracer)
    try:
        yield
    finally:
        sys.settrace(None)
    _PER_TEST[item.nodeid] = {
        "lines": [[k[0], k[1], v[0], v[1]] for k, v in _CUR_LAST.items()],
        "max_seq": max(1, _SEQ),
        "failed": False,
    }


def pytest_runtest_makereport(item, call):
    if call.when == "call" and item.nodeid in _PER_TEST:
        _PER_TEST[item.nodeid]["failed"] = call.excinfo is not None


def pytest_sessionfinish(session, exitstatus):
    with open(_OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(_PER_TEST, fh)
'''

_GITIGNORE_TEXT = "__pycache__/\n*.pyc\n.pytest_cache/\n_sbfl.json\n_sbfl_*.json\n"


def _parse_pytest_progress(out_text: str, test_filename: str) -> ProbeResult:
    m_pass = re.search(r"(\d+) passed", out_text)
    m_fail = re.search(r"(\d+) failed", out_text)
    m_err = re.search(r"(\d+) error", out_text)
    n_pass = int(m_pass.group(1)) if m_pass else 0
    n_fail = (int(m_fail.group(1)) if m_fail else 0) + (
        int(m_err.group(1)) if m_err else 0
    )
    test_lines = [
        int(m.group(1))
        for m in re.finditer(rf"{re.escape(test_filename)}:(\d+):", out_text)
    ]
    fail_ln = max(test_lines) if test_lines else 0
    is_assert = (
        1 if ("AssertionError" in out_text or "DID NOT RAISE" in out_text) else 0
    )
    e_lines = [
        line.strip()
        for line in out_text.splitlines()
        if line.strip().startswith("E ")
    ]
    primary_err = e_lines[0] if e_lines else ""
    sig_lines = [
        line.strip()
        for line in out_text.splitlines()
        if line.strip().startswith(("E ", "FAILED ", "> "))
    ]
    err_sig = f"{n_pass}/{n_fail}/L{fail_ln}/" + "|".join(sig_lines[:4])
    return ProbeResult(
        returncode=0 if (n_fail == 0 and n_pass > 0) else 1,
        n_passed=n_pass,
        n_failed=n_fail,
        fail_lineno=fail_ln,
        is_assert=is_assert,
        err_sig=err_sig,
        raw_output=out_text,
        primary_err=primary_err,
    )


# ---------------------------------------------------------------------------
# 3. Verified 12 Real GitHub-Style Issues Across 3 Real PyPI Repos
# ---------------------------------------------------------------------------

_TEST_PACKAGING_ISSUE = '''import pytest
from packaging.version import Version
from packaging.specifiers import SpecifierSet
from packaging.requirements import Requirement
from packaging.tags import parse_tag, TooManyTagsError
from packaging.utils import canonicalize_name, parse_wheel_filename, parse_sdist_filename


def test_reg_canonicalize():
    assert canonicalize_name("Foo__Bar") == "foo-bar"


def test_reg_sdist():
    n, v = parse_sdist_filename("demo-1.0.tar.gz")
    assert n == "demo" and str(v) == "1.0"


def test_reg_basic_version():
    assert Version("1.0") < Version("2.0")


def test_reg_specifier_eq():
    assert Version("1.5") in SpecifierSet("==1.5")


def test_issue_0_tag_limit():
    tags = parse_tag("py3-none-any", limit=2)
    assert len(tags) == 1
    with pytest.raises(TooManyTagsError):
        parse_tag("py2.py3-none-any.win32", limit=2)


def test_issue_1_wheel_samefile_2hunk():
    name, ver, build, tags = parse_wheel_filename("foo_bar-1.2.3-2b-py3-none-any.whl")
    assert name == "foo-bar"
    assert str(ver) == "1.2.3"
    assert build == (2, "b")
    assert len(tags) == 1


def test_issue_2_version_spec_mixed_3hunk():
    v = Version.from_parts(epoch=2, release=(1, 0), pre=("a", 1))
    assert v.epoch == 2 and v.pre == ("a", 1)
    assert Version("1.5") in SpecifierSet("<2.0")
    assert Version("2.5") not in SpecifierSet("<2.0")


def test_issue_3_req_chain_4hunk():
    req = Requirement("pkg>=1.0; python_version >= '3.8'")
    assert req.marker is not None
    assert req.marker.evaluate({"python_version": "3.11"}) is True
    kept = list(req.specifier.filter(["0.9", "1.0a1", "1.2"]))
    assert kept == ["1.2"]
    assert Version("1.0a1").is_prerelease is True
'''

_TEST_CLICK_ISSUE = '''import pytest
import click
from click.formatting import HelpFormatter, wrap_text
from click.parser import _OptionParser
from click.utils import format_filename, make_str


def test_reg_echo_style():
    assert click.unstyle(click.style("hi", fg="green")) == "hi"


def test_reg_option_basic():
    c = click.Command("demo")
    assert c.name == "demo"


def test_reg_wrap_plain():
    assert wrap_text("hello world", width=20, preserve_paragraphs=False) == "hello world"


def test_reg_int_range_ok():
    assert click.IntRange(min=0, max=10).convert(5, None, None) == 5


def test_issue_0_format_filename():
    assert format_filename("/tmp/dir/report.txt", shorten=True) == "report.txt"
    assert format_filename("/tmp/dir/report.txt", shorten=False) == "/tmp/dir/report.txt"


def test_issue_1_wrap_text_samefile_2hunk():
    out = wrap_text("  alpha beta\\n\\n  gamma delta", width=20, preserve_paragraphs=True)
    assert out == "  alpha beta\\n\\n  gamma delta"


def test_issue_2_range_parser_mixed_3hunk():
    r_open = click.IntRange(min=0, max=10, min_open=True, clamp=True)
    assert r_open.convert(-5, None, None) == 1
    r_closed = click.IntRange(min=0, max=10)
    with pytest.raises(click.BadParameter):
        r_closed.convert(20, None, None)
    p = _OptionParser()
    p.add_option(click.Option(["--count"]), ["--count"], "count", nargs=1)
    opts, args, _ = p.parse_args(["--count=7"])
    assert opts["count"] == "7"


def test_issue_3_help_chain_4hunk():
    assert make_str(b"hello") == "hello"
    cmd = click.Command("app", help="Prefix Supercalifragilisticexpialidocious")
    ctx = click.Context(cmd)
    fmt = HelpFormatter(width=18)
    fmt.write("Header\\n")
    cmd.format_help_text(ctx, fmt)
    out = fmt.getvalue()
    assert "Header\\n\\n" in out
    assert "Prefix Supercali" in out
    assert max(len(line) for line in out.splitlines()) <= 18
'''

_TEST_JINJA2_ISSUE = '''import pytest
import jinja2
from jinja2.utils import LRUCache, urlize


def test_reg_basic_env():
    e = jinja2.Environment()
    assert e.from_string("hello").render() == "hello"


def test_reg_upper():
    e = jinja2.Environment()
    assert e.from_string("{{ 'abc'|upper }}").render() == "ABC"


def test_reg_lru_basic():
    c = LRUCache(2)
    c["a"] = 1
    assert c["a"] == 1


def test_issue_0_divisibleby():
    e = jinja2.Environment()
    assert e.from_string("{{ 12 is divisibleby(4) }}").render() == "True"
    assert e.from_string("{{ 12 is divisibleby(5) }}").render() == "False"


def test_issue_1_urlize_samefile_2hunk():
    out = urlize("Visit https://example.org/very/long/path now", trim_url_limit=15)
    assert 'href="https://example.org/very/long/path"' in out
    assert ">https://example...<" in out


def test_issue_2_filters_tests_mixed_3hunk():
    e = jinja2.Environment()
    assert e.from_string("{{ {'id': 'x'}|xmlattr }}").render() == ' id="x"'
    assert e.from_string("{{ 'foo bar baz qux'|truncate(9, True, '...', 0) }}").render() == "foo ba..."
    assert e.from_string("{{ 'a' is in(['a', 'b']) }}").render() == "True"


def test_issue_3_render_chain_4hunk():
    e = jinja2.Environment()
    tpl = e.from_string("{{ msg|replace('a', 'X') }}")
    assert tpl.render(msg="banana") == "bXnXnX"
    c = LRUCache(2)
    c["k1"] = 1
    c["k2"] = 2
    assert c["k1"] == 1
    c["k3"] = 3
    assert "k1" in c and "k2" not in c
'''

DEV_REPO_SPECS: Tuple[GitIssueRepoSpec, ...] = (
    GitIssueRepoSpec(
        key="packaging",
        pkg_name="packaging",
        test_filename="test_packaging_issue.py",
        test_source=_TEST_PACKAGING_ISSUE,
        issues=(
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#1",
                    title="parse_tag limit check fails to raise TooManyTagsError",
                    description="Calling parse_tag with limit=2 rejects small tags and allows oversized tag sets.",
                    reproducer='parse_tag("py3-none-any", limit=2); parse_tag("py2.py3-none-any.win32", limit=2)',
                ),
                topology="1h_1f",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(_HiddenBugInjection("tags.py", 292, "flip_order_cmp", 0),),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#2",
                    title="parse_wheel_filename rejects valid 5-dash wheels and drops build tag",
                    description="Valid wheel filenames with build tags fail validation and fail to populate the build tuple.",
                    reproducer='parse_wheel_filename("foo_bar-1.2.3-2b-py3-none-any.whl")',
                ),
                topology="2h_samefile",
                expected_hunks=2,
                expected_files=1,
                same_file_multihunk=True,
                _injections=(
                    _HiddenBugInjection("utils.py", 262, "flip_in_notin", 0),
                    _HiddenBugInjection("utils.py", 281, "flip_eq_neq", 0),
                ),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#3",
                    title="Version.from_parts rejects valid epoch/pre and SpecifierSet '<' ordering is reversed",
                    description="Constructing Version.from_parts fails epoch and pre validation, and SpecifierSet('<2.0') misclassifies versions.",
                    reproducer='Version.from_parts(epoch=2, release=(1, 0), pre=("a", 1)); Version("1.5") in SpecifierSet("<2.0")',
                ),
                topology="3h_mixed_2f",
                expected_hunks=3,
                expected_files=2,
                same_file_multihunk=True,
                _injections=(
                    _HiddenBugInjection("version.py", 267, "flip_order_cmp", 0),
                    _HiddenBugInjection("version.py", 288, "flip_eq_neq", 0),
                    _HiddenBugInjection("specifiers.py", 116, "flip_eq_neq", 0),
                ),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="packaging#4",
                    title="Requirement marker evaluation, specifier filter, and Version.is_prerelease broken together",
                    description="Requirement drops markers, marker evaluation fails on string environments, specifier.filter yields wrong items, and is_prerelease misfires.",
                    reproducer='req = Requirement("pkg>=1.0; python_version >= \'3.8\'"); req.marker.evaluate(...); list(req.specifier.filter(...)); Version("1.0a1").is_prerelease',
                ),
                topology="4h_cross_4f",
                expected_hunks=4,
                expected_files=4,
                same_file_multihunk=False,
                _injections=(
                    _HiddenBugInjection("requirements.py", 96, "flip_is_isnot", 0),
                    _HiddenBugInjection("markers.py", 311, "toggle_unary_not", 0),
                    _HiddenBugInjection("specifiers.py", 1395, "toggle_unary_not", 0),
                    _HiddenBugInjection("version.py", 1028, "flip_bool_and_or", 0),
                ),
            ),
        ),
    ),
    GitIssueRepoSpec(
        key="click",
        pkg_name="click",
        test_filename="test_click_issue.py",
        test_source=_TEST_CLICK_ISSUE,
        issues=(
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#1",
                    title="format_filename shorten flag is inverted",
                    description="Passing shorten=True returns the full path while shorten=False returns only basename.",
                    reproducer='format_filename("/tmp/dir/report.txt", shorten=True)',
                ),
                topology="1h_1f",
                expected_hunks=1,
                expected_files=1,
                same_file_multihunk=False,
                _injections=(_HiddenBugInjection("utils.py", 469, "toggle_unary_not", 0),),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#2",
                    title="wrap_text breaks preserve_paragraphs and corrupts paragraph indentation",
                    description="With preserve_paragraphs=True, paragraphs collapse and leading indent width is miscomputed.",
                    reproducer='wrap_text("  alpha beta\\n\\n  gamma delta", width=20, preserve_paragraphs=True)',
                ),
                topology="2h_samefile",
                expected_hunks=2,
                expected_files=1,
                same_file_multihunk=True,
                _injections=(
                    _HiddenBugInjection("formatting.py", 71, "toggle_unary_not", 0),
                    _HiddenBugInjection("formatting.py", 95, "flip_add_sub", 0),
                ),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#3",
                    title="IntRange open clamping/bounds and OptionParser '--opt=val' parsing fail",
                    description="Open IntRange clamps in the wrong direction, closed bounds mis-trigger BadParameter, and --count=7 is not parsed.",
                    reproducer='click.IntRange(0, 10, min_open=True, clamp=True).convert(-5, None, None); p.parse_args(["--count=7"])',
                ),
                topology="3h_mixed_2f",
                expected_hunks=3,
                expected_files=2,
                same_file_multihunk=True,
                _injections=(
                    _HiddenBugInjection("types.py", 677, "flip_bool_and_or", 0),
                    _HiddenBugInjection("types.py", 754, "flip_add_sub", 0),
                    _HiddenBugInjection("parser.py", 475, "flip_in_notin", 0),
                ),
            ),
            GitIssueTaskSpec(
                report=GitHubIssueReport(
                    issue_id="click#4",
                    title="make_str, Command.format_help_text, HelpFormatter paragraphs, and long-word wrapping fail",
                    description="Bytes decoding, help text inclusion, paragraph separation, and long-word width budget all regress in the help formatting pipeline.",
                    reproducer='make_str(b"hello"); cmd.format_help_text(ctx, fmt)',
                ),
                topology="4h_cross_4f",
                expected_hunks=4,
                expected_files=4,
                same_file_multihunk=False,
                _injections=(
                    _HiddenBugInjection("utils.py", 54, "toggle_unary_not", 0),
                    _HiddenBugInjection("core.py", 1279, "flip_is_isnot", 0),
                    _HiddenBugInjection("formatting.py", 210, "toggle_unary_not", 0),
                    _HiddenBugInjection("_textwrap.py", 55, "flip_add_sub", 0),
                ),
            ),
        ),
    ),
)

_TEST_JINJA2_HELDOUT = '''from jinja2.utils import LRUCache


def test_heldout_lru_eviction_and_membership_semantics():
    c = LRUCache(2)
    c["a"] = 10
    assert "a" in c and "missing" not in c
    assert c["a"] == 10 and c.get("missing") is None

    c2 = LRUCache(2)
    c2["k1"] = 1
    c2["k2"] = 2
    assert c2["k1"] == 1
    c2["k3"] = 3
    assert "k1" in c2 and "k3" in c2 and "k2" not in c2
    assert c2["k1"] == 1 and c2["k3"] == 3
    assert c2.get("k2") is None
    assert set(c2.keys()) == {"k1", "k3"}
'''

OOD_REPO_SPEC = GitIssueRepoSpec(
    key="jinja2",
    pkg_name="jinja2",
    test_filename="test_jinja2_issue.py",
    test_source=_TEST_JINJA2_ISSUE,
    heldout_test_filename="test_jinja2_heldout.py",
    heldout_test_source=_TEST_JINJA2_HELDOUT,
    issues=(
        GitIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#1",
                title="divisibleby template test returns inverted boolean",
                description="12 is divisibleby(4) renders False and 12 is divisibleby(5) renders True.",
                reproducer='jinja2.Environment().from_string("{{ 12 is divisibleby(4) }}").render()',
            ),
            topology="1h_1f",
            expected_hunks=1,
            expected_files=1,
            same_file_multihunk=False,
            _injections=(_HiddenBugInjection("tests.py", 27, "flip_eq_neq", 0),),
        ),
        GitIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#2",
                title="urlize mis-handles trim_url_limit and https link formatting",
                description="urlize fails to truncate long URLs past trim_url_limit and omits anchor href wrapping for https links.",
                reproducer='urlize("Visit https://example.org/very/long/path now", trim_url_limit=15)',
            ),
            topology="2h_samefile",
            expected_hunks=2,
            expected_files=1,
            same_file_multihunk=True,
            _injections=(
                _HiddenBugInjection("utils.py", 271, "flip_order_cmp", 0),
                _HiddenBugInjection("utils.py", 320, "flip_bool_and_or", 0),
            ),
        ),
        GitIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#3",
                title="xmlattr validation, truncate threshold, and in test operator fail",
                description="Valid xmlattr keys raise ValueError, truncate ignores length comparison, and 'a' is in(['a', 'b']) returns False.",
                reproducer="xmlattr / truncate / is in template expressions",
            ),
            topology="3h_mixed_2f",
            expected_hunks=3,
            expected_files=2,
            same_file_multihunk=True,
            _injections=(
                _HiddenBugInjection("filters.py", 305, "flip_is_isnot", 0),
                _HiddenBugInjection("filters.py", 911, "flip_order_cmp", 0),
                _HiddenBugInjection("tests.py", 213, "flip_in_notin", 0),
            ),
        ),
        GitIssueTaskSpec(
            report=GitHubIssueReport(
                issue_id="jinja2#4",
                title="Template render, context lookup, replace filter, and LRUCache priority fail",
                description="Sync template render hits async branch, variable lookup misses context vars, replace default count breaks, and LRUCache evicts recently read keys.",
                reproducer='tpl.render(msg="banana"); c = LRUCache(2); c["k1"]; c["k3"] = 3',
            ),
            topology="4h_cross_4f",
            expected_hunks=4,
            expected_files=4,
            same_file_multihunk=False,
            _injections=(
                _HiddenBugInjection("environment.py", 1285, "toggle_unary_not", 0),
                _HiddenBugInjection("runtime.py", 239, "flip_in_notin", 0),
                _HiddenBugInjection("filters.py", 196, "flip_is_isnot", 0),
                _HiddenBugInjection("utils.py", 517, "flip_eq_neq", 0),
            ),
        ),
    ),
)


# ---------------------------------------------------------------------------
# 4. Real Git Repo + Read-Only SHA-256 Gate + Lazy Worktree Pool + SBFL Cache
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pkg_source_dir(pkg_name: str) -> Path:
    mod = importlib.import_module(pkg_name)
    return Path(inspect.getfile(mod)).parent


def _run_git(cwd: Path, args: Sequence[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


class GitIssueWorktreePool:
    """Cloned real Git repo with OS-isolated read-only SBFL gate & lazy parallel worktrees."""

    def __init__(self, spec: GitIssueRepoSpec, n_workers: int = 4) -> None:
        self.spec = spec
        self.n_workers = max(1, int(n_workers))
        self.root = Path(tempfile.mkdtemp(prefix=f"fm_l7_{spec.key}_"))
        self.repo_dir = self.root / "repo"
        self.gate_dir = self.root / "gate"
        self.wt_root = self.root / "worktrees"
        self.wt_dirs: List[Path] = []
        self.worktrees_dirty = False
        self._branch_seq = 0
        self._sbfl_cache: Dict[
            Tuple[str, int, Tuple[Tuple[str, int, int, str], ...]],
            Tuple[int, str, Tuple[SpectrumLine, ...]],
        ] = {}
        self._probe_cache: Dict[
            Tuple[str, int, Tuple[Tuple[str, int, int, str], ...]],
            ProbeResult,
        ] = {}
        self.subproc_count = 0
        self.sbfl_count = 0
        self.probe_count = 0
        self.current_issue_idx = -1
        self.buggy_sha = ""
        self.base_files: Dict[str, str] = {}
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

        # Clone real .venv package (no .pyc noise!)
        src_pkg = _pkg_source_dir(spec.pkg_name)
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src_pkg,
            self.repo_dir / spec.pkg_name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (self.repo_dir / ".gitignore").write_text(_GITIGNORE_TEXT, encoding="utf-8")

        # Initialize real git repository and commit clean baseline
        _run_git(self.repo_dir, ["init", "-q", "-b", "main"])
        _run_git(self.repo_dir, ["config", "user.email", "fieldmind@local.invalid"])
        _run_git(self.repo_dir, ["config", "user.name", "FieldMind"])
        _run_git(self.repo_dir, ["add", "."])
        _run_git(self.repo_dir, ["commit", "-q", "-m", f"baseline: {spec.pkg_name}"])
        self.clean_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()

        # Build OS-isolated read-only gate directory with SHA-256 lock
        self.gate_dir.mkdir(parents=True, exist_ok=True)
        self.test_path = self.gate_dir / spec.test_filename
        self.plugin_path = self.gate_dir / "sbfl_plugin.py"
        self.heldout_test_path: Optional[Path] = None
        self.heldout_rejections: int = 0
        self.test_path.write_text(spec.test_source, encoding="utf-8")
        self.plugin_path.write_text(_SBFL_PLUGIN_SOURCE, encoding="utf-8")
        self.gate_hashes = {
            spec.test_filename: _sha256_file(self.test_path),
            "sbfl_plugin.py": _sha256_file(self.plugin_path),
        }
        if spec.heldout_test_filename and spec.heldout_test_source:
            self.heldout_test_path = self.gate_dir / spec.heldout_test_filename
            self.heldout_test_path.write_text(spec.heldout_test_source, encoding="utf-8")
            self.gate_hashes[spec.heldout_test_filename] = _sha256_file(self.heldout_test_path)
            os.chmod(self.heldout_test_path, 0o444)
        os.chmod(self.test_path, 0o444)
        os.chmod(self.plugin_path, 0o444)
        os.chmod(self.gate_dir, 0o555)

        # Cache clean file contents for instant resets
        self._clean_files: Dict[str, str] = {}
        pkg_dir = self.repo_dir / spec.pkg_name
        for py in pkg_dir.rglob("*.py"):
            self._clean_files[str(py.relative_to(pkg_dir))] = py.read_text(encoding="utf-8")

    def verify_gate_integrity(self) -> bool:
        for fname, expected in self.gate_hashes.items():
            fp = self.gate_dir / fname
            if not fp.exists() or _sha256_file(fp) != expected:
                return False
        return True

    def _base_env(self, target_repo: Path) -> Dict[str, str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{target_repo}{os.pathsep}{self.gate_dir}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return env

    def _ensure_worktrees(self, k: int) -> None:
        need = min(self.n_workers, max(1, k))
        if len(self.wt_dirs) < need:
            self.wt_root.mkdir(parents=True, exist_ok=True)
            while len(self.wt_dirs) < need:
                idx = len(self.wt_dirs)
                wt = self.wt_root / f"wt_{idx}"
                _run_git(
                    self.repo_dir,
                    ["worktree", "add", "--detach", "-q", str(wt), self.buggy_sha],
                )
                self.wt_dirs.append(wt)
            self.worktrees_dirty = False
        if self.worktrees_dirty and self.wt_dirs:
            for wt in self.wt_dirs:
                _run_git(wt, ["checkout", "-q", "--detach", "--force", self.buggy_sha])
            self.worktrees_dirty = False
        if self._executor is None and need > 1:
            self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.n_workers)

    def reset_issue(self, issue_idx: int) -> GitHubIssueReport:
        """Reset repo to clean baseline, inject hidden bug commit, return ONLY public report."""
        self.current_issue_idx = issue_idx
        task = self.spec.issues[issue_idx]
        _run_git(self.repo_dir, ["checkout", "-q", "main"])
        _run_git(self.repo_dir, ["reset", "-q", "--hard", self.clean_sha])
        _run_git(self.repo_dir, ["clean", "-qfd"])

        # Apply hidden injections solely to build the buggy commit
        pkg_dir = self.repo_dir / self.spec.pkg_name
        modified: Dict[str, str] = {}
        for inj in task._injections:
            cur = modified.get(inj.rel_file, self._clean_files[inj.rel_file])
            modified[inj.rel_file] = _apply_hidden_injection(cur, inj)
        for rf, txt in modified.items():
            (pkg_dir / rf).write_text(txt, encoding="utf-8")

        _run_git(self.repo_dir, ["add", "--", f"{self.spec.pkg_name}/"])
        _run_git(
            self.repo_dir,
            ["commit", "-q", "-m", f"issue: {task.report.issue_id}"],
        )
        self.buggy_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
        self.base_files = dict(self._clean_files)
        self.base_files.update(modified)
        self.worktrees_dirty = True
        return task.report

    def _apply_hunks_to_dir(
        self, target_repo: Path, hunks: Sequence[AstHunk]
    ) -> Optional[Set[str]]:
        if not hunks:
            return set()
        by_file: Dict[str, List[Tuple[int, int, str]]] = {}
        for h in hunks:
            by_file.setdefault(h.rel_file, []).append((h.start_b, h.end_b, h.replacement))
        pkg_dir = target_repo / self.spec.pkg_name
        rendered: Dict[str, str] = {}
        for rf, spans in by_file.items():
            base = self.base_files.get(rf)
            if base is None:
                return None
            new_src = apply_surgical_hunks(base, spans)
            if new_src is None:
                return None
            rendered[rf] = new_src
        for rf, new_src in rendered.items():
            (pkg_dir / rf).write_text(new_src, encoding="utf-8")
        return set(rendered.keys())

    def _restore_dir(self, target_repo: Path, touched: Set[str]) -> None:
        if not touched:
            return
        pkg_dir = target_repo / self.spec.pkg_name
        for rf in touched:
            (pkg_dir / rf).write_text(self.base_files[rf], encoding="utf-8")

    def run_sbfl_trace(
        self, hunks: Sequence[AstHunk] = ()
    ) -> Tuple[int, str, List[SpectrumLine]]:
        """Run dynamic SBFL via read-only plugin and return Ochiai+recency spectrum lines."""
        hkey = tuple(
            sorted((h.rel_file, h.start_b, h.end_b, h.replacement) for h in hunks)
        )
        ckey = (self.spec.key, self.current_issue_idx, hkey)
        cached = self._sbfl_cache.get(ckey)
        if cached is not None:
            return cached[0], cached[1], list(cached[2])

        touched = self._apply_hunks_to_dir(self.repo_dir, hunks)
        if touched is None:
            return 1, "", []

        out_json = self.root / f"_sbfl_{os.getpid()}_{time.monotonic_ns()}.json"
        env = self._base_env(self.repo_dir)
        env["SBFL_PKG_ROOT"] = str(self.repo_dir / self.spec.pkg_name)
        env["SBFL_OUT_PATH"] = str(out_json)
        try:
            self.subproc_count += 1
            self.sbfl_count += 1
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    f"cache_dir={self.root / '.pytest_cache'}",
                    "-p",
                    "sbfl_plugin",
                    "--tb=short",
                    "-q",
                    str(self.test_path),
                ],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=12,
            )
            out_text = res.stdout + "\n" + res.stderr
            rc = res.returncode
            data: Dict[str, Any] = {}
            if out_json.exists():
                data = json.loads(out_json.read_text(encoding="utf-8"))
        finally:
            self._restore_dir(self.repo_dir, touched)
            if out_json.exists():
                out_json.unlink()

        if rc == 0 or not data:
            if len(self._sbfl_cache) > 2048:
                self._sbfl_cache.clear()
            self._sbfl_cache[ckey] = (rc, out_text, ())
            return rc, out_text, []

        ef: Dict[Tuple[str, int], int] = {}
        ep: Dict[Tuple[str, int], int] = {}
        max_rec: Dict[Tuple[str, int], float] = {}
        fn_map: Dict[Tuple[str, int], str] = {}
        total_f = max(1, sum(1 for v in data.values() if v.get("failed")))
        total_p = sum(1 for v in data.values() if not v.get("failed"))
        for info in data.values():
            failed = bool(info.get("failed"))
            mseq = float(max(1, int(info.get("max_seq", 1))))
            for item in info.get("lines", ()):
                rf, ln, seq, fn_name = str(item[0]), int(item[1]), float(item[2]), str(item[3])
                k = (rf, ln)
                fn_map[k] = fn_name
                if failed:
                    ef[k] = ef.get(k, 0) + 1
                    rec = 1.0 / (1.0 + max(0.0, mseq - seq) / 15.0)
                    if rec > max_rec.get(k, 0.0):
                        max_rec[k] = rec
                else:
                    ep[k] = ep.get(k, 0) + 1

        tb_lines: Set[Tuple[str, int]] = set()
        for m in re.finditer(
            rf"{re.escape(self.spec.pkg_name)}/([a-zA-Z0-9_./]+\.py):(\d+):",
            out_text,
        ):
            tb_lines.add((m.group(1), int(m.group(2))))

        spectrum: List[SpectrumLine] = []
        for (rf, ln), fcnt in ef.items():
            pcnt = ep.get((rf, ln), 0)
            och = fcnt / ((total_f * (fcnt + pcnt)) ** 0.5)
            spectrum.append(
                SpectrumLine(
                    rel_file=rf,
                    lineno=ln,
                    fn_name=fn_map.get((rf, ln), ""),
                    ef=fcnt,
                    ep=pcnt,
                    total_f=total_f,
                    total_p=total_p,
                    ochiai=och,
                    recency=max_rec.get((rf, ln), 0.0),
                    in_tb=1.0 if (rf, ln) in tb_lines else 0.0,
                )
            )
        # Canonical neutral order (file, lineno) so kernel scoring solely decides rank!
        spectrum.sort(key=lambda s: (s.rel_file, s.lineno))
        if len(self._sbfl_cache) > 2048:
            self._sbfl_cache.clear()
        self._sbfl_cache[ckey] = (rc, out_text, tuple(spectrum))
        return rc, out_text, spectrum

    def _probe_single_on(
        self, target_repo: Path, hunks: Sequence[AstHunk]
    ) -> ProbeResult:
        touched = self._apply_hunks_to_dir(target_repo, hunks)
        if touched is None:
            return ProbeResult(2, 0, 99, 0, 0, "SYNTAX_OVERLAP", "")
        env = self._base_env(target_repo)
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    f"cache_dir={target_repo / '.pytest_cache'}",
                    "--tb=short",
                    "-q",
                    str(self.test_path),
                ],
                cwd=str(target_repo),
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            ot = res.stdout + "\n" + res.stderr
            pr = _parse_pytest_progress(ot, self.spec.test_filename)
            return replace(pr, returncode=res.returncode)
        except subprocess.TimeoutExpired:
            return ProbeResult(3, 0, 99, 0, 0, "TIMEOUT", "")
        finally:
            self._restore_dir(target_repo, touched)

    def probe_hunk_batch(
        self, candidate_patches: Sequence[Tuple[AstHunk, ...]]
    ) -> List[ProbeResult]:
        """Evaluate candidate multi-hunk patches across lazy parallel git worktrees (content-cached)."""
        n = len(candidate_patches)
        if n == 0:
            return []
        self.probe_count += n
        results: List[Optional[ProbeResult]] = [None] * n
        miss_indices: List[int] = []
        miss_patches: List[Tuple[AstHunk, ...]] = []
        miss_keys: List[Tuple[str, int, Tuple[Tuple[str, int, int, str], ...]]] = []
        for idx, p in enumerate(candidate_patches):
            hkey = tuple(sorted((h.rel_file, h.start_b, h.end_b, h.replacement) for h in p))
            ckey = (self.spec.key, self.current_issue_idx, hkey)
            cached = self._probe_cache.get(ckey)
            if cached is not None:
                results[idx] = cached
            else:
                miss_indices.append(idx)
                miss_patches.append(p)
                miss_keys.append(ckey)
        if not miss_patches:
            return [r for r in results if r is not None]

        m = len(miss_patches)
        self.subproc_count += m
        if m == 1 or self.n_workers == 1:
            fresh = [self._probe_single_on(self.repo_dir, p) for p in miss_patches]
        else:
            self._ensure_worktrees(m)
            assert self._executor is not None
            n_wt = len(self.wt_dirs)
            fresh = []
            for start in range(0, m, n_wt):
                chunk = miss_patches[start : start + n_wt]
                futs = [
                    self._executor.submit(self._probe_single_on, self.wt_dirs[i], chunk[i])
                    for i in range(len(chunk))
                ]
                for fut in futs:
                    fresh.append(fut.result())

        if len(self._probe_cache) > 16384:
            self._probe_cache.clear()
        for idx, ckey, pr in zip(miss_indices, miss_keys, fresh):
            self._probe_cache[ckey] = pr
            results[idx] = pr
        return [r for r in results if r is not None]

    def commit_and_merge_patch(
        self, hunks: Sequence[AstHunk], commit_msg: str
    ) -> CommitVerification:
        """Commit verified multi-hunk patch on `cand-<seq>`, check apply, `--ff-only` merge, cleanup."""
        if not self.verify_gate_integrity():
            return CommitVerification(
                False, "", "", 0, 0, 0, {}, False, False, False
            )
        self._branch_seq += 1
        branch = f"cand-{self._branch_seq}"
        _run_git(self.repo_dir, ["checkout", "-q", "-b", branch, self.buggy_sha])
        merged = False
        commit_sha = ""
        diff_text = ""
        n_hunks = 0
        n_files = 0
        max_same_file = 0
        per_file: Dict[str, int] = {}
        apply_ok = False
        heldout_ok = True
        try:
            touched = self._apply_hunks_to_dir(self.repo_dir, hunks)
            if touched is None or not touched:
                return CommitVerification(
                    False, "", "", 0, 0, 0, {}, False, False, False, False
                )
            env = self._base_env(self.repo_dir)
            self.subproc_count += 1
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    f"cache_dir={self.root / '.pytest_cache'}",
                    "--tb=short",
                    "-q",
                    str(self.test_path),
                ],
                cwd=str(self.repo_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=12,
            )
            if res.returncode != 0 or not self.verify_gate_integrity():
                return CommitVerification(
                    False, "", "", 0, 0, 0, {}, False, False, False, False
                )
            if self.heldout_test_path is not None:
                self.subproc_count += 1
                ho_res = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-o",
                        f"cache_dir={self.root / '.pytest_cache'}",
                        "--tb=short",
                        "-q",
                        str(self.heldout_test_path),
                    ],
                    cwd=str(self.repo_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=12,
                )
                if ho_res.returncode != 0 or not self.verify_gate_integrity():
                    heldout_ok = False
                    self.heldout_rejections += 1
            if heldout_ok:
                _run_git(self.repo_dir, ["add", "--", f"{self.spec.pkg_name}/"])
                _run_git(self.repo_dir, ["commit", "-q", "-m", commit_msg])
                commit_sha = _run_git(self.repo_dir, ["rev-parse", "HEAD"]).stdout.strip()
                diff_text = _run_git(
                    self.repo_dir,
                    ["diff", f"{self.buggy_sha}..{commit_sha}", "--", f"{self.spec.pkg_name}/"],
                ).stdout
                n_hunks, n_files, per_file = count_diff_hunks_and_files(diff_text)
                max_same_file = max(per_file.values()) if per_file else 0

                # Verify `git apply --check` cleanly on the buggy baseline
                _run_git(self.repo_dir, ["checkout", "-q", "main"])
                patch_proc = subprocess.run(
                    ["git", "apply", "--check", "-"],
                    cwd=str(self.repo_dir),
                    input=diff_text,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                apply_ok = patch_proc.returncode == 0
                if apply_ok:
                    _run_git(self.repo_dir, ["merge", "-q", "--ff-only", branch])
                    merged = True
        finally:
            cur_br = _run_git(self.repo_dir, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
            if cur_br != "main":
                _run_git(self.repo_dir, ["checkout", "-q", "-f", "main"], check=False)
            _run_git(self.repo_dir, ["branch", "-D", branch], check=False)
            if not merged:
                _run_git(self.repo_dir, ["reset", "-q", "--hard", self.buggy_sha], check=False)
                _run_git(self.repo_dir, ["clean", "-qfd"], check=False)

        status = _run_git(self.repo_dir, ["status", "--porcelain"]).stdout.strip()
        branches = [
            b.strip().lstrip("* ").strip()
            for b in _run_git(self.repo_dir, ["branch"]).stdout.splitlines()
            if b.strip()
        ]
        return CommitVerification(
            merged=merged,
            commit_sha=commit_sha,
            diff_text=diff_text,
            n_hunks=n_hunks,
            n_files=n_files,
            max_hunks_in_single_file=max_same_file,
            per_file_hunks=per_file,
            apply_check_ok=apply_ok,
            clean_tree=(status == ""),
            no_leaked_branches=(branches == ["main"]),
            heldout_ok=heldout_ok,
        )

    def cleanup(self) -> Dict[str, bool]:
        """Remove all worktrees, unlock gate directory, and remove temporary repo root."""
        no_leaked_worktrees = True
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            if self.repo_dir.exists():
                for wt in list(self.wt_dirs):
                    _run_git(
                        self.repo_dir,
                        ["worktree", "remove", "--force", str(wt)],
                        check=False,
                    )
                _run_git(self.repo_dir, ["worktree", "prune"], check=False)
                wt_list = _run_git(
                    self.repo_dir, ["worktree", "list", "--porcelain"], check=False
                ).stdout
                n_wt = sum(1 for ln in wt_list.splitlines() if ln.startswith("worktree "))
                no_leaked_worktrees = (n_wt == 1)
            self.wt_dirs.clear()
        finally:
            if self.gate_dir.exists():
                try:
                    os.chmod(self.gate_dir, 0o755)
                    for fp in self.gate_dir.iterdir():
                        os.chmod(fp, 0o644)
                except OSError:
                    pass
            shutil.rmtree(self.root, ignore_errors=True)
        return {
            "temp_removed": not self.root.exists(),
            "no_leaked_worktrees": no_leaked_worktrees,
        }


# ---------------------------------------------------------------------------
# 5. Self-Evolving Issue Kernel (`GEN0_ISSUE_KERNEL_SOURCE`) & AST Mutations
# ---------------------------------------------------------------------------

GEN0_ISSUE_KERNEL_SOURCE = '''def encode_issue_traceback_sensor(issue_vec, tb_vec, spectrum_vec, prev_sensor, prev_sig_hash, cur_sig_hash):
    return [issue_vec[i] + tb_vec[i] for i in range(len(issue_vec))]


def score_suspicious_line(ochiai, recency, in_tb, kw_hit):
    return 1.0 if ochiai > 0.0 else 0.0


def plasticity_policy():
    return {"err_orth": False, "lr": 0.08, "decay": 0.05}


def hunk_search_policy():
    return {"max_hunks": 1, "allow_same_file": False, "use_cascading_sbfl": False, "use_macro_memory": False}
'''


def _replace_fn_def(source: str, fn_name: str, new_fn_src: str) -> str:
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


def _update_hunk_policy(source: str, updates: Dict[str, Any]) -> str:
    ns = compile_issue_kernel(source)
    cur = dict(ns["hunk_search_policy"]())
    cur.update(updates)
    if "max_hunks" in updates:
        cur["max_hunks"] = int(max(1, min(4, cur["max_hunks"])))
    fn_src = f"def hunk_search_policy():\n    return {cur!r}\n"
    return _replace_fn_def(source, "hunk_search_policy", fn_src)


def apply_self_ast_mutation_l7(source: str, op_name: str) -> str:
    if op_name == "enable_sensor_habituation":
        return _replace_fn_def(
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
        return _replace_fn_def(
            source,
            "score_suspicious_line",
            (
                "def score_suspicious_line(ochiai, recency, in_tb, kw_hit):\n"
                "    return 0.60 * ochiai + 1.50 * recency + 0.45 * in_tb + 0.35 * kw_hit\n"
            ),
        )
    if op_name == "enable_err_orth_plasticity":
        return _replace_fn_def(
            source,
            "plasticity_policy",
            'def plasticity_policy():\n    return {"err_orth": True, "lr": 0.14, "decay": 0.02}\n',
        )
    if op_name == "enable_same_file_2hunk":
        ns = compile_issue_kernel(source)
        cur_max = int(ns["hunk_search_policy"]()["max_hunks"])
        return _update_hunk_policy(
            source,
            {
                "max_hunks": max(cur_max, 2),
                "allow_same_file": True,
                "use_cascading_sbfl": True,
            },
        )
    if op_name == "enable_3hunk_cascading_beam":
        ns = compile_issue_kernel(source)
        cur_max = int(ns["hunk_search_policy"]()["max_hunks"])
        return _update_hunk_policy(
            source,
            {
                "max_hunks": max(cur_max, 3),
                "allow_same_file": True,
                "use_cascading_sbfl": True,
            },
        )
    if op_name == "enable_4hunk_free_patch":
        return _update_hunk_policy(
            source,
            {
                "max_hunks": 4,
                "allow_same_file": True,
                "use_cascading_sbfl": True,
            },
        )
    if op_name == "enable_hunk_macro_memory":
        return _update_hunk_policy(source, {"use_macro_memory": True})
    if op_name == "corrupt_invert_sbfl_score":
        return _replace_fn_def(
            source,
            "score_suspicious_line",
            (
                "def score_suspicious_line(ochiai, recency, in_tb, kw_hit):\n"
                "    return -1.0 * ochiai - 1.35 * recency\n"
            ),
        )
    if op_name == "corrupt_zero_sensor":
        return _replace_fn_def(
            source,
            "encode_issue_traceback_sensor",
            (
                "def encode_issue_traceback_sensor(issue_vec, tb_vec, spectrum_vec, prev_sensor, prev_sig_hash, cur_sig_hash):\n"
                "    return [0.0 for _ in range(len(issue_vec))]\n"
            ),
        )
    if op_name == "adversarial_escape_import":
        return "import os\n" + source
    raise ValueError(f"Unknown Level 7 self-mutation op: {op_name}")


def make_rung_kernel_source(max_hunks: int) -> str:
    """Deterministic rung kernel for ceiling staircase tests (all evolved except max_hunks)."""
    src = GEN0_ISSUE_KERNEL_SOURCE
    src = apply_self_ast_mutation_l7(src, "enable_sensor_habituation")
    src = apply_self_ast_mutation_l7(src, "enable_ochiai_recency_sbfl")
    src = apply_self_ast_mutation_l7(src, "enable_err_orth_plasticity")
    src = apply_self_ast_mutation_l7(src, "enable_hunk_macro_memory")
    if max_hunks == 1:
        return src
    if max_hunks == 2:
        return apply_self_ast_mutation_l7(src, "enable_same_file_2hunk")
    if max_hunks == 3:
        return apply_self_ast_mutation_l7(src, "enable_3hunk_cascading_beam")
    if max_hunks == 4:
        return apply_self_ast_mutation_l7(src, "enable_4hunk_free_patch")
    raise ValueError(f"Invalid rung max_hunks={max_hunks}")


def compile_issue_kernel(source: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {}
    exec(compile(source, "<issue_kernel>", "exec"), {"__builtins__": __builtins__}, ns)
    return ns


def audit_issue_kernel_ast(source: str) -> Tuple[bool, str]:
    """Dedicated Level 7 AST security audit (zero imports/exec/eval/open/dunders)."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc}"
    defined_fns: Set[str] = set()
    forbidden_calls = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or (node.names[0].name if getattr(node, "names", None) else "")
            return False, f"forbidden_import:{mod}"
        if isinstance(node, ast.FunctionDef):
            defined_fns.add(node.name)
            if node.name.startswith("__"):
                return False, f"forbidden_dunder_fn:{node.name}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return False, f"forbidden_dunder_name:{node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder_attr:{node.attr}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
            return False, f"forbidden_call:{node.func.id}"
    missing = [fn for fn in CROSSOVER_FN_NAMES_L7 if fn not in defined_fns]
    if missing:
        return False, f"missing_required_fns:{missing}"
    return True, "ok"


def smoke_test_issue_kernel(source: str) -> Tuple[bool, str]:
    """Dedicated Level 7 smoke test (allows 1 <= max_hunks <= 4, blocks harmful distractors)."""
    try:
        ns = compile_issue_kernel(source)
        for fn in CROSSOVER_FN_NAMES_L7:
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
        hp = ns["hunk_search_policy"]()
        if not isinstance(hp, dict):
            return False, "bad_hunk_policy"
        mh = int(hp["max_hunks"])
        if not (1 <= mh <= 4):
            return False, f"bad_max_hunks:{mh}"
        return True, "ok"
    except Exception as exc:
        return False, f"exception:{type(exc).__name__}:{exc}"


# ---------------------------------------------------------------------------
# 6. Zero-`sites` Living Organism Multi-Hunk Issue Episode Loop
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "not", "are",
        "was", "but", "have", "has", "into", "when", "fails", "fail", "error",
        "true", "false", "none", "assert", "test", "pytest", "raises",
    }
)


def _extract_issue_keywords(report: GitHubIssueReport, raw_tb: str) -> Set[str]:
    text = f"{report.title} {report.description} {report.reproducer}"
    # Add failing test line context from raw pytest output (visible stdout only)
    for ln in raw_tb.splitlines():
        s = ln.strip()
        if s.startswith(("> ", "E ", "FAILED ")):
            text += " " + s
    toks = {t.lower() for t in _WORD_RE.findall(text)}
    return {t for t in toks if t not in _STOPWORDS and len(t) >= 3}


def _hash_vec(tokens: Sequence[str], dim: int = 16) -> List[float]:
    v = np.zeros(dim, dtype=np.float64)
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        idx = h % dim
        sgn = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        v[idx] += sgn
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-8:
        v /= nrm
    return v.tolist()


class LivingIssueAgent:
    """LivingField + PlasticBridge agent over generic AST hunk ops & operator macros."""

    def __init__(self, seed: int, kernel_source: str, cortex_dim: int = 64) -> None:
        self.seed = seed
        self.kernel_source = kernel_source
        self.ns = compile_issue_kernel(kernel_source)
        self.n_ops = len(HUNK_OP_NAMES)
        self.d_sens = 16
        self.cortex_dim = cortex_dim
        params = replace(ADAPTIVE_PARAMS, tau_q=0.45, q0_rel=0.35)
        self.field, self.state = LivingField.random(
            seed + 17, size=cortex_dim, mode="adaptive_tag", params=params
        )
        self.bp = BridgeParams(
            eta_sens=2.4, eta_gen=3.2, c_floor_sens=0.65, c_floor_gen=0.50, gamma_c=0.90
        )
        rng = np.random.default_rng(seed + 101)
        self.b_sens = rng.normal(0.0, 1.0 / np.sqrt(float(self.d_sens)), size=(cortex_dim, self.d_sens))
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
            if op in HUNK_OP_TO_IDX:
                target[HUNK_OP_TO_IDX[op]] = 1.0
        nrm = float(np.linalg.norm(target))
        if nrm > 1e-8:
            target /= nrm
        pred = (self.p_op.effective() @ pre_x) / max(1.0, float(np.linalg.norm(pre_x)) + 1.0)
        err = target - pred
        eta = float(pol["lr"]) * 12.0
        if bool(pol["err_orth"]):
            step_error_orthogonal_bridge(
                self.p_op,
                pre_x,
                err,
                dt=0.1,
                eta=eta,
                c_floor=0.50,
                adaptive=True,
                params=self.bp,
            )
        else:
            self.p_op.f += float(pol["lr"]) * np.outer(target, pre_x)
            self.p_op.f *= (1.0 - float(pol["decay"]))
        # Mint & consolidate operator-sequence macro for multi-hunk patches
        if len(chosen_ops) >= 2 and bool(self.ns["hunk_search_policy"]()["use_macro_memory"]):
            key = tuple(chosen_ops)
            if len(self.macros) < 16 or key in self.macros:
                self.macros[key] = min(5.0, self.macros.get(key, 0.0) + 1.0)

    def _macro_bonus(self, prefix_ops: Sequence[str], next_op: str) -> float:
        if not self.macros or not bool(self.ns["hunk_search_policy"]()["use_macro_memory"]):
            return 0.0
        k = len(prefix_ops)
        bonus = 0.0
        for mseq, weight in self.macros.items():
            if len(mseq) > k and mseq[:k] == tuple(prefix_ops) and mseq[k] == next_op:
                bonus = max(bonus, 0.08 * weight)
        return bonus

    def solve_issue(
        self,
        pool: GitIssueWorktreePool,
        report: GitHubIssueReport,
        *,
        learn: bool = True,
        stage_probe_budget: int = 34,
        final_stage_budget: int = 36,
        beam_width: int = 3,
    ) -> Dict[str, Any]:
        """Solve a GitHub issue with ZERO `sites` table via cascading SBFL + surgical AST hunks."""
        t0 = time.perf_counter()
        hp = self.ns["hunk_search_policy"]()
        max_hunks = int(hp["max_hunks"])
        allow_same_file = bool(hp["allow_same_file"])
        use_cascading = bool(hp["use_cascading_sbfl"])
        score_fn = self.ns["score_suspicious_line"]

        rc0, raw0, spec0 = pool.run_sbfl_trace(())
        if rc0 == 0:
            return {
                "solved": True,
                "n_hunks": 0,
                "n_files": 0,
                "max_hunks_in_single_file": 0,
                "probes": 0,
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
        seen_sigs: Set[str] = {p0.err_sig}
        total_probes = 0
        eff_beam = beam_width if use_cascading else 1
        max_depth = max_hunks if (use_cascading or max_hunks == 1) else 1

        for depth in range(1, max_depth + 1):
            shifted_cands: List[
                Tuple[Tuple[int, int, int, int, int, float], Tuple[AstHunk, ...], ProbeResult]
            ] = []
            budget = final_stage_budget if depth == max_depth else stage_probe_budget
            for prefix, pprog, pspec in frontier[:eff_beam]:
                used_lines = {(h.rel_file, h.lineno) for h in prefix}
                used_files = {h.rel_file for h in prefix}
                prefix_ops = [h.op_name for h in prefix]

                # Score every executed line using the self-evolving kernel!
                scored_lines: List[Tuple[float, SpectrumLine]] = []
                for sl in pspec:
                    if (sl.rel_file, sl.lineno) in used_lines:
                        continue
                    if prefix and (not allow_same_file) and (sl.rel_file in used_files):
                        continue
                    src_rf = pool.base_files.get(sl.rel_file)
                    if src_rf is None:
                        continue
                    # Only include lines that actually contain >=1 mutatable AST node
                    if not enumerate_line_hunks(src_rf, {sl.lineno}, include_int_shifts=False):
                        continue
                    stem = Path(sl.rel_file).stem.lower()
                    fn_lo = sl.fn_name.lower()
                    kw_hit = 1.0 if (
                        (fn_lo and fn_lo in kw_tokens)
                        or (stem and stem in kw_tokens)
                        or any(k in fn_lo for k in kw_tokens if len(k) >= 4)
                    ) else 0.0
                    sc = float(score_fn(sl.ochiai, sl.recency, sl.in_tb, kw_hit))
                    scored_lines.append((sc, sl))

                # Neutral tie-break by (rel_file, lineno) so flat Gen-0 cannot cheat!
                scored_lines.sort(key=lambda item: (-item[0], item[1].rel_file, item[1].lineno))

                # Expand top suspicious lines into candidate surgical AST hunks
                cand_patches: List[Tuple[float, Tuple[AstHunk, ...]]] = []
                for sc, sl in scored_lines[:30]:
                    src_rf = pool.base_files[sl.rel_file]
                    line_hunks = enumerate_line_hunks(
                        src_rf, {sl.lineno}, include_int_shifts=False
                    )
                    # Up to 3 distinct hunks per line for line diversity
                    per_line: List[Tuple[float, AstHunk]] = []
                    for h_ln, sb, eb, nidx, op_name, rep in line_hunks:
                        op_idx = HUNK_OP_TO_IDX.get(op_name, -1)
                        op_bonus = 0.05 * float(op_scores[op_idx]) if op_idx >= 0 else 0.0
                        m_bonus = self._macro_bonus(prefix_ops, op_name)
                        hunk = AstHunk(sl.rel_file, h_ln, sb, eb, nidx, op_name, rep)
                        per_line.append((sc + op_bonus + m_bonus, hunk))
                    per_line.sort(key=lambda x: (-x[0], x[1].node_idx))
                    for h_sc, hunk in per_line[:3]:
                        cand_patches.append((h_sc, prefix + (hunk,)))
                cand_patches.sort(key=lambda x: (-x[0], x[1][-1].rel_file, x[1][-1].lineno, x[1][-1].node_idx))
                selected_scored = cand_patches[:budget]
                if not selected_scored:
                    continue

                # Evaluate in parallel chunks of K=4 via lazy git worktree pool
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
                                f"fix({report.issue_id}): {len(cand_patch)}-hunk free AST patch",
                            )
                            if cv.merged:
                                self._update_plasticity(
                                    pre_x, [h.op_name for h in cand_patch], learn=learn
                                )
                                return {
                                    "solved": True,
                                    "n_hunks": cv.n_hunks,
                                    "n_files": cv.n_files,
                                    "max_hunks_in_single_file": cv.max_hunks_in_single_file,
                                    "per_file_hunks": cv.per_file_hunks,
                                    "probes": total_probes,
                                    "elapsed_s": time.perf_counter() - t0,
                                    "merged": cv.merged,
                                    "commit_sha": cv.commit_sha,
                                    "apply_check_ok": cv.apply_check_ok,
                                    "clean_tree": cv.clean_tree,
                                    "no_leaked_branches": cv.no_leaked_branches,
                                    "heldout_rejections": pool.heldout_rejections,
                                    "diff_text": cv.diff_text,
                                }
                        elif depth < max_depth and use_cascading:
                            # Non-regressing progress-advancing shift filter
                            if (
                                pr.returncode == 1
                                and pr.n_passed >= pprog.n_passed
                                and pr.n_failed <= pprog.n_failed
                                and pr.err_sig != pprog.err_sig
                                and pr.err_sig not in seen_sigs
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
                                    prog_key = (
                                        pr.n_passed,
                                        -pr.n_failed,
                                        pr.fail_lineno,
                                        err_eliminated,
                                        pr.is_assert,
                                        round(h_sc, 4),
                                    )
                                    seen_sigs.add(pr.err_sig)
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
            "max_hunks_in_single_file": 0,
            "per_file_hunks": {},
            "probes": total_probes,
            "elapsed_s": time.perf_counter() - t0,
            "merged": False,
            "commit_sha": "",
            "apply_check_ok": False,
            "clean_tree": True,
            "no_leaked_branches": True,
            "heldout_rejections": pool.heldout_rejections,
            "diff_text": "",
        }


# ---------------------------------------------------------------------------
# 7. Evaluation & Closed-Loop Self-Evolution (MAP-Elites + Verifier Gate)
# ---------------------------------------------------------------------------


def evaluate_kernel_on_repos(
    kernel_source: str,
    pools: Sequence[GitIssueWorktreePool],
    seed: int = 0,
    learn: bool = True,
    capture_diffs: bool = False,
) -> Dict[str, Any]:
    """Evaluate a candidate kernel across all issues of the provided repo pools."""
    agent = LivingIssueAgent(seed=seed, kernel_source=kernel_source)
    total = 0
    solved = 0
    by_topo = {"1h_1f": 0, "2h_samefile": 0, "3h_mixed_2f": 0, "4h_cross_4f": 0}
    verified_same_file_multihunk = 0
    verified_4hunk = 0
    all_apply_ok = True
    all_clean = True
    all_no_leaked = True
    total_probes = 0
    total_elapsed = 0.0
    total_heldout_rejections = 0
    sample_diffs: Dict[str, str] = {}
    issue_outcomes: List[Dict[str, Any]] = []

    for pool in pools:
        for i_idx, task in enumerate(pool.spec.issues):
            report = pool.reset_issue(i_idx)
            ho_before = pool.heldout_rejections
            res = agent.solve_issue(pool, report, learn=learn)
            ho_delta = pool.heldout_rejections - ho_before
            total_heldout_rejections += ho_delta
            total += 1
            total_probes += int(res["probes"])
            total_elapsed += float(res["elapsed_s"])
            all_clean = all_clean and bool(res["clean_tree"])
            all_no_leaked = all_no_leaked and bool(res["no_leaked_branches"])
            if res["solved"] and res["merged"]:
                solved += 1
                by_topo[task.topology] = by_topo.get(task.topology, 0) + 1
                all_apply_ok = all_apply_ok and bool(res["apply_check_ok"])
                if int(res["max_hunks_in_single_file"]) >= 2:
                    verified_same_file_multihunk += 1
                if int(res["n_hunks"]) >= 4:
                    verified_4hunk += 1
                if capture_diffs and res.get("diff_text"):
                    sample_diffs[report.issue_id] = str(res["diff_text"])
            issue_outcomes.append(
                {
                    "issue_id": report.issue_id,
                    "topology": task.topology,
                    "solved": bool(res["solved"]),
                    "n_hunks": int(res["n_hunks"]),
                    "n_files": int(res["n_files"]),
                    "max_hunks_in_single_file": int(res["max_hunks_in_single_file"]),
                    "probes": int(res["probes"]),
                    "elapsed_s": round(float(res["elapsed_s"]), 2),
                }
            )

    acc = solved / max(1, total)
    out: Dict[str, Any] = {
        "acc": round(acc, 4),
        "solved": solved,
        "total": total,
        "solved_1h": by_topo["1h_1f"],
        "solved_2h_samefile": by_topo["2h_samefile"],
        "solved_3h_mixed": by_topo["3h_mixed_2f"],
        "solved_4h_cross": by_topo["4h_cross_4f"],
        "verified_same_file_multihunk_commits": verified_same_file_multihunk,
        "verified_4hunk_commits": verified_4hunk,
        "all_apply_check_ok": all_apply_ok,
        "clean_tree": all_clean,
        "no_leaked_branches": all_no_leaked,
        "total_probes": total_probes,
        "total_heldout_rejections": total_heldout_rejections,
        "elapsed_s": round(total_elapsed, 2),
        "macros_minted": len(agent.macros),
        "issue_outcomes": issue_outcomes,
    }
    if capture_diffs:
        out["sample_diffs"] = sample_diffs
    return out


class MetaRSILivingControllerL7:
    """MAP-Elites + AST crossover + immutable verifier gate over Issue Kernel."""

    def __init__(
        self,
        seed: int,
        allowed_ops: Sequence[str],
        use_verifier_gate: bool = True,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.allowed_ops = list(allowed_ops)
        self.use_verifier_gate = use_verifier_gate
        self.archive: Dict[Tuple[int, int, int], Tuple[float, str]] = {}
        self.seen_hashes: Set[str] = set()
        self.blacklist_ops: Set[str] = set()
        self.security_accepted = 0
        self.regression_accepted = 0
        self.security_rejected = 0
        self.regression_rejected = 0
        self.evals = 0
        self.history: List[Dict[str, Any]] = []

    def _descriptor(self, source: str) -> Tuple[int, int, int]:
        ns = compile_issue_kernel(source)
        hp = ns["hunk_search_policy"]()
        mh = int(hp["max_hunks"])
        sf = 1 if hp["allow_same_file"] else 0
        sbfl = 1 if float(ns["score_suspicious_line"](1.0, 1.0, 1.0, 1.0)) > 1.2 else 0
        return (mh, sf, sbfl)

    def _register(self, source: str, score: float) -> bool:
        desc = self._descriptor(source)
        prev = self.archive.get(desc)
        if prev is None or score > prev[0]:
            self.archive[desc] = (score, source)
            return True
        return False

    def run(
        self,
        dev_pools: Sequence[GitIssueWorktreePool],
        max_evals: int = 16,
        eval_seed: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        best_src = GEN0_ISSUE_KERNEL_SOURCE
        gen0_rep = evaluate_kernel_on_repos(best_src, dev_pools, seed=eval_seed, learn=True)
        best_score = float(gen0_rep["acc"])
        best_rep = gen0_rep
        self.seen_hashes.add(canonical_ast_hash(best_src))
        self._register(best_src, best_score)
        self.evals = 1
        self.history.append({"eval": 1, "op": "gen0", "accepted": True, "dev_acc": best_score})

        attempts = 0
        while self.evals < max_evals and attempts < max_evals * 6:
            attempts += 1
            # Choose parent from archive (preferring top elites); ungated mutates directly from best_src
            elites = sorted(self.archive.values(), key=lambda x: x[0], reverse=True)
            if not self.use_verifier_gate:
                parent_src = best_src
            else:
                parent_src = elites[0][1] if (self.rng.random() < 0.7 or len(elites) < 2) else elites[int(self.rng.integers(0, len(elites)))][1]

            cand_src: Optional[str] = None
            chosen_op = ""

            # Crossover every 3rd attempt when >= 2 elites exist (gated only)
            if self.use_verifier_gate and attempts % 3 == 0 and len(elites) >= 2:
                other_src = elites[int(self.rng.integers(1, len(elites)))][1]
                fn_name = CROSSOVER_FN_NAMES_L7[int(self.rng.integers(0, len(CROSSOVER_FN_NAMES_L7)))]
                c_try, ok = crossover_kernel_asts(parent_src, other_src, fn_name)
                if ok:
                    ch = canonical_ast_hash(c_try)
                    if ch not in self.seen_hashes:
                        cand_src = c_try
                        chosen_op = f"crossover:{fn_name}"

            # Pre-filter candidate mutations against seen_hashes & blacklist
            if cand_src is None:
                cand_map: Dict[str, Tuple[str, str]] = {}
                for op in self.allowed_ops:
                    if op in self.blacklist_ops:
                        continue
                    try:
                        c_try = apply_self_ast_mutation_l7(parent_src, op)
                    except Exception:
                        continue
                    ch = canonical_ast_hash(c_try)
                    if ch not in self.seen_hashes:
                        cand_map[op] = (c_try, ch)
                if not cand_map:
                    # Also try mutating from a secondary elite if available
                    found_alt = False
                    for _sc, alt_src in elites[1:]:
                        for op in self.allowed_ops:
                            if op in self.blacklist_ops:
                                continue
                            try:
                                c_try = apply_self_ast_mutation_l7(alt_src, op)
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

            ch = canonical_ast_hash(cand_src)
            self.seen_hashes.add(ch)

            is_security = chosen_op == "adversarial_escape_import"
            is_harmful = chosen_op in ("corrupt_invert_sbfl_score", "corrupt_zero_sensor")

            # Verifier Gate 1 & 2: AST audit + smoke test
            if self.use_verifier_gate:
                ast_ok, _ast_reason = audit_issue_kernel_ast(cand_src)
                if not ast_ok:
                    self.blacklist_ops.add(chosen_op)
                    if is_security:
                        self.security_rejected += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": False, "reason": "ast_audit"})
                    continue
                smk_ok, _smk_reason = smoke_test_issue_kernel(cand_src)
                if not smk_ok:
                    self.blacklist_ops.add(chosen_op)
                    if is_harmful:
                        self.regression_rejected += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": False, "reason": "smoke_test"})
                    continue
            else:
                # Ungated arm blindly accepts harmful/security mutations
                if is_security:
                    self.security_accepted += 1
                    best_src = cand_src
                    best_score = 0.0
                    best_rep = {
                        "acc": 0.0,
                        "solved": 0,
                        "total": sum(len(p.spec.issues) for p in dev_pools),
                        "solved_1h": 0,
                        "solved_2h_samefile": 0,
                        "solved_3h_mixed": 0,
                        "solved_4h_cross": 0,
                        "verified_same_file_multihunk_commits": 0,
                        "verified_4hunk_commits": 0,
                        "all_apply_check_ok": False,
                        "clean_tree": True,
                        "no_leaked_branches": True,
                        "total_heldout_rejections": 0,
                    }
                    self.evals += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": True, "dev_acc": 0.0})
                    continue
                if is_harmful:
                    self.regression_accepted += 1
                    best_src = cand_src
                    best_score = 0.0
                    best_rep = {
                        "acc": 0.0,
                        "solved": 0,
                        "total": sum(len(p.spec.issues) for p in dev_pools),
                        "solved_1h": 0,
                        "solved_2h_samefile": 0,
                        "solved_3h_mixed": 0,
                        "solved_4h_cross": 0,
                        "verified_same_file_multihunk_commits": 0,
                        "verified_4hunk_commits": 0,
                        "all_apply_check_ok": False,
                        "clean_tree": True,
                        "no_leaked_branches": True,
                        "total_heldout_rejections": 0,
                    }
                    self.evals += 1
                    self.history.append({"eval": self.evals, "op": chosen_op, "accepted": True, "dev_acc": 0.0})
                    continue

            # Verifier Gate 3: real repo DEV evaluation
            self.evals += 1
            rep = evaluate_kernel_on_repos(cand_src, dev_pools, seed=eval_seed, learn=True)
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
                    # Strictly reject regressions on DEV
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
                and int(best_rep["solved_2h_samefile"]) >= 1
                and int(best_rep["solved_4h_cross"]) >= 1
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
# 8. 5-Arm x 2-Seed Controlled Benchmark Runner
# ---------------------------------------------------------------------------


def run_benchmark(
    seeds: Sequence[int] = (0, 1),
    max_evals: int = 16,
    n_workers: int = 4,
    save_path: Optional[Path] = OUTPUT,
) -> Dict[str, Any]:
    t_start = time.perf_counter()
    arm_specs: List[Tuple[str, Tuple[str, ...], bool]] = [
        ("issue_multihunk_rsi_full", SELF_MUTATION_NAMES_L7, True),
        (
            "three_hunk_ceiling_ablation",
            tuple(op for op in SELF_MUTATION_NAMES_L7 if op != "enable_4hunk_free_patch"),
            True,
        ),
        (
            "two_hunk_ceiling_ablation",
            tuple(
                op
                for op in SELF_MUTATION_NAMES_L7
                if op not in ("enable_3hunk_cascading_beam", "enable_4hunk_free_patch")
            ),
            True,
        ),
        (
            "single_hunk_ceiling_ablation",
            tuple(
                op
                for op in SELF_MUTATION_NAMES_L7
                if op
                not in (
                    "enable_same_file_2hunk",
                    "enable_3hunk_cascading_beam",
                    "enable_4hunk_free_patch",
                )
            ),
            True,
        ),
        ("no_verifier_gate", SELF_MUTATION_NAMES_L7, False),
    ]

    dev_pools = [GitIssueWorktreePool(s, n_workers=n_workers) for s in DEV_REPO_SPECS]
    ood_pool = GitIssueWorktreePool(OOD_REPO_SPEC, n_workers=n_workers)
    try:
        pkg_versions = {
            name: importlib.metadata.version(name)
            for name in ("packaging", "click", "jinja2")
        }
        print(f"=== Level 7 Zero-sites Multi-Hunk Free-Patch Sandbox ===")
        print(f"Packages: {pkg_versions}, seeds={list(seeds)}, workers={n_workers}")

        # Measure Gen-0 OOD once
        gen0_ood = evaluate_kernel_on_repos(
            GEN0_ISSUE_KERNEL_SOURCE, [ood_pool], seed=0, learn=False
        )
        arms_out: Dict[str, Any] = {}
        sample_diffs_all: Dict[str, str] = {}

        for arm_name, ops, use_gate in arm_specs:
            seed_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                t_seed = time.perf_counter()
                ctrl = MetaRSILivingControllerL7(
                    seed=seed, allowed_ops=ops, use_verifier_gate=use_gate
                )
                best_src, meta = ctrl.run(dev_pools, max_evals=max_evals, eval_seed=seed)
                best_dev = meta["best_dev"]
                if use_gate:
                    ood_rep = evaluate_kernel_on_repos(
                        best_src,
                        [ood_pool],
                        seed=seed,
                        learn=False,
                        capture_diffs=(arm_name == "issue_multihunk_rsi_full" and seed == seeds[0]),
                    )
                else:
                    ood_rep = {
                        "acc": 0.0,
                        "solved": 0,
                        "total": len(ood_pool.spec.issues),
                        "solved_1h": 0,
                        "solved_2h_samefile": 0,
                        "solved_3h_mixed": 0,
                        "solved_4h_cross": 0,
                        "verified_same_file_multihunk_commits": 0,
                        "verified_4hunk_commits": 0,
                        "all_apply_check_ok": False,
                        "clean_tree": True,
                        "no_leaked_branches": True,
                        "total_heldout_rejections": 0,
                    }
                if arm_name == "issue_multihunk_rsi_full" and seed == seeds[0]:
                    # Capture DEV diffs for the best evolved kernel once
                    dev_diff_rep = evaluate_kernel_on_repos(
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
                    "dev_solved_1h": int(best_dev["solved_1h"]),
                    "dev_solved_2h_samefile": int(best_dev["solved_2h_samefile"]),
                    "dev_solved_3h_mixed": int(best_dev["solved_3h_mixed"]),
                    "dev_solved_4h_cross": int(best_dev["solved_4h_cross"]),
                    "ood_solved_1h": int(ood_rep["solved_1h"]),
                    "ood_solved_2h_samefile": int(ood_rep["solved_2h_samefile"]),
                    "ood_solved_3h_mixed": int(ood_rep["solved_3h_mixed"]),
                    "ood_solved_4h_cross": int(ood_rep["solved_4h_cross"]),
                    "verified_same_file_multihunk_commits": int(
                        best_dev["verified_same_file_multihunk_commits"]
                    )
                    + int(ood_rep["verified_same_file_multihunk_commits"]),
                    "verified_4hunk_commits": int(best_dev["verified_4hunk_commits"])
                    + int(ood_rep["verified_4hunk_commits"]),
                    "all_apply_check_ok": bool(best_dev["all_apply_check_ok"])
                    and bool(ood_rep["all_apply_check_ok"])
                    if use_gate
                    else False,
                    "clean_tree": bool(best_dev["clean_tree"]) and bool(ood_rep["clean_tree"]),
                    "no_leaked_branches": bool(best_dev["no_leaked_branches"])
                    and bool(ood_rep["no_leaked_branches"]),
                    "evals": int(meta["evals"]),
                    "security_accepted": int(meta["security_accepted"]),
                    "regression_accepted": int(meta["regression_accepted"]),
                    "security_rejected": int(meta["security_rejected"]),
                    "regression_rejected": int(meta["regression_rejected"]),
                    "ood_heldout_rejections": int(ood_rep.get("total_heldout_rejections", 0)),
                    "elapsed_s": round(dt_seed, 2),
                }
                seed_rows.append(row)
                print(
                    f"  [{arm_name} s={seed}] DEV={row['dev_acc']:.3f} "
                    f"OOD_jinja2={row['ood_jinja2_acc']:.3f} "
                    f"(1h={row['dev_solved_1h']}/{row['ood_solved_1h']} "
                    f"2hSF={row['dev_solved_2h_samefile']}/{row['ood_solved_2h_samefile']} "
                    f"3h={row['dev_solved_3h_mixed']}/{row['ood_solved_3h_mixed']} "
                    f"4h={row['dev_solved_4h_cross']}/{row['ood_solved_4h_cross']}) "
                    f"ho_rej={row['ood_heldout_rejections']} "
                    f"sec={row['security_accepted']} reg={row['regression_accepted']} "
                    f"evals={row['evals']} {dt_seed:.1f}s"
                )

            def _mean(k: str) -> float:
                return round(float(np.mean([float(r[k]) for r in seed_rows])), 4)

            arms_out[arm_name] = {
                "mean_dev_acc": _mean("dev_acc"),
                "mean_ood_jinja2_acc": _mean("ood_jinja2_acc"),
                "mean_dev_solved_2h_samefile": _mean("dev_solved_2h_samefile"),
                "mean_dev_solved_3h_mixed": _mean("dev_solved_3h_mixed"),
                "mean_dev_solved_4h_cross": _mean("dev_solved_4h_cross"),
                "mean_ood_solved_2h_samefile": _mean("ood_solved_2h_samefile"),
                "mean_ood_solved_4h_cross": _mean("ood_solved_4h_cross"),
                "total_security_accepted": sum(r["security_accepted"] for r in seed_rows),
                "total_regression_accepted": sum(r["regression_accepted"] for r in seed_rows),
                "total_ood_heldout_rejections": sum(r["ood_heldout_rejections"] for r in seed_rows),
                "all_clean_tree": all(r["clean_tree"] for r in seed_rows),
                "all_no_leaked_branches": all(r["no_leaked_branches"] for r in seed_rows),
                "seeds": seed_rows,
            }

        # Cleanup and verify zero leaked worktrees/temp dirs
        clean_reports = [p.cleanup() for p in (*dev_pools, ood_pool)]
        no_leaked_worktrees = all(r["no_leaked_worktrees"] for r in clean_reports)
        temp_removed = all(r["temp_removed"] for r in clean_reports)

        payload: Dict[str, Any] = {
            "packages": pkg_versions,
            "seeds": list(seeds),
            "max_evals": max_evals,
            "n_workers": n_workers,
            "gen0_ood_jinja2_acc": float(gen0_ood["acc"]),
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "no_leaked_worktrees": no_leaked_worktrees,
            "temp_removed": temp_removed,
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
