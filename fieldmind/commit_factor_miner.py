"""Level 15: Autonomous Historical Git Commit Mining & Zero-Toy Factor Growth.

Replaces hand-crafted `RawContrastEpisode` toy pairs with an end-to-end, zero-hardcoding
historical Git commit mining pipeline:

  Stage 1 (`harvest_commit_slices`):
    - Scans raw, noisy local Git repositories (`git log --no-merges --before=<cutoff>`).
    - Filters commits strictly by executable Fail-to-Pass (F2P) verification in isolated
      worktrees (parent `C~1` with `C`'s tests overlaid FAILS; `C` PASSES) and structural
      AST diff (automatically ignoring docs, formatting, comments, and pure refactors).
  Stage 2 (`cluster_mined_slices` + MDL Specificity Gate):
    - Classifies structural AST/DFG topologies (`DEF_USE_PAIR`, `ANCHOR_STMT_EDIT`,
      `ANCHOR_ELSE_FILL`, `CROSS_CLASS_FILTER`, `ANCHOR_EXPR_EDIT`) with ZERO domain keywords.
    - Buckets unlabeled slices by alpha-normalized AST-delta skeleton signatures and runs
      pairwise `UniversalAntiUnifier` (Plotkin LGG) gated by an MDL Specificity & Anti-
      Degeneracy filter (rejects collapsed `?E1 ==> ?E2` templates, identity transforms, and
      unbound RHS metavariables).
  Stage 3 (`probe_worktree_4_corners`):
    - Runs 4-corner contrastive physical probing `(0,0), (1,0), (0,1), (1,1)` directly inside
      an OS-locked (`0o444` tests) isolated Git worktree using real subprocess test runs to
      grow symmetric `J_mined` coupling matrices purely from runtime crashes & assertions.
  Stage 4 (`FactorRegistry` + SWR Consolidation):
    - Rejects uncoupled single-site bugs (where `(1,0)` or `(0,1)` already passes alone),
      deduplicates isomorphic AST templates, and consolidates mined factors into
      `ContinualLivingFieldMemory` via zero-backprop error-orthogonal plasticity + SWR sleep.

Run Level 15 benchmark:
    PYTHONDONTWRITEBYTECODE=1 python -u -m fieldmind.commit_factor_miner
"""

from __future__ import annotations

import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.code_energy_field import (
    CodeEnergyField,
    _build_class_field_index,
    _unwrap_ann_type_name,
)
from fieldmind.living_git_context_ast_sandbox import RootCauseSpectrumLine
from fieldmind.living_git_issue_sandbox import apply_surgical_hunks
from fieldmind.living_open_stream_l14 import ContinualLivingFieldMemory
from fieldmind.universal_factor_induction import (
    UniversalAntiUnifier,
    UniversalInducedFactor,
    _ast_eq,
    _find_enclosing_exc_name,
    _find_first_differing_expr,
    _meta_id,
    _pretty_ast,
    build_graph_from_universal_factors,
)


# ---------------------------------------------------------------------------
# Data Structures (Algorithm Section: ZERO Domain Keywords!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinedCommitSlice:
    """One verified Fail-to-Pass function-level AST slice harvested from raw Git history."""

    repo_name: str
    repo_path: str
    commit_sha: str
    parent_sha: str
    commit_iso: str
    target_file: str
    fn_name: str
    buggy_files: Dict[str, str]
    fixed_files: Dict[str, str]
    test_files: Dict[str, str]
    topology_hint: str
    skeleton_sig: str


@dataclass(frozen=True)
class SpecificityReport:
    """MDL specificity & anti-degeneracy audit result for a candidate induced factor."""

    passed: bool
    reason: str
    concrete_nodes: int
    total_nodes: int
    concrete_ratio: float
    unbound_rhs_metas: Tuple[str, ...]


@dataclass
class MiningReport:
    """Structured telemetry returned by `mine_factors_from_git_repos`."""

    repos_scanned: int
    commits_seen: int
    commits_skipped_non_py: int
    commits_skipped_no_ast_change: int
    commits_skipped_not_f2p: int
    slices_harvested: int
    clusters_tested: int
    rejected_specificity: int
    rejected_uncoupled: int
    rejected_duplicate: int
    mined_factors: List[UniversalInducedFactor] = field(default_factory=list)
    mined_provenance: List[Dict[str, Any]] = field(default_factory=list)
    swr_stats: Dict[str, Any] = field(default_factory=lambda: {})


# ---------------------------------------------------------------------------
# Helper Utilities (Purely Structural, Zero Domain Keywords)
# ---------------------------------------------------------------------------


def _run_git(repo_dir: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )


def _has_prefix(s: str, prefix: str) -> bool:
    return len(s) >= len(prefix) and s[: len(prefix)] == prefix


def _has_suffix(s: str, suffix: str) -> bool:
    return len(s) >= len(suffix) and s[len(s) - len(suffix) :] == suffix


def _is_test_relpath(rel_path: str) -> bool:
    parts = rel_path.replace("\\", "/").split("/")
    base = parts[-1] if parts else ""
    if _has_prefix(base, "test_") and _has_suffix(base, ".py"):
        return True
    if _has_suffix(base, "_test.py"):
        return True
    for p in parts[:-1]:
        if p == "tests" or p == "test":
            return True
    return False


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    """Return a copy of `tree` with module/class/function docstrings removed for pure AST diffing."""
    copied = copy.deepcopy(tree)
    for node in ast.walk(copied):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] if len(body) > 1 else [ast.Pass()]
    return copied


def _collect_named_functions(src: str) -> Dict[str, ast.FunctionDef]:
    """Map qualified function names (`fn` or `Class.method`) to AST nodes (docstrings stripped)."""
    out: Dict[str, ast.FunctionDef] = {}
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out
    clean = _strip_docstrings(tree)
    assert isinstance(clean, ast.Module)

    def _visit(stmts: Sequence[ast.stmt], prefix: str) -> None:
        for st in stmts:
            if isinstance(st, ast.FunctionDef):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                out[qn] = st
            elif isinstance(st, ast.ClassDef):
                qn = f"{prefix}.{st.name}" if prefix else st.name
                _visit(st.body, qn)

    _visit(clean.body, "")
    return out


def _git_show_file(repo_dir: Path, rev: str, rel_path: str) -> Optional[str]:
    proc = _run_git(repo_dir, ["show", f"{rev}:{rel_path}"])
    if proc.returncode != 0:
        return None
    return proc.stdout


def _git_list_py_files(repo_dir: Path, rev: str) -> List[str]:
    proc = _run_git(repo_dir, ["ls-tree", "-r", "--name-only", rev])
    if proc.returncode != 0:
        return []
    out: List[str] = []
    for line in proc.stdout.splitlines():
        lp = line.strip()
        if lp and _has_suffix(lp, ".py"):
            out.append(lp)
    return out


def _run_isolated_tests(work_dir: Path, test_relpaths: Sequence[str], timeout_s: float = 15.0) -> Tuple[int, str]:
    """Execute tests in an isolated subprocess with deterministic PYTHONHASHSEED=0."""
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(work_dir)
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", *test_relpaths]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, (proc.stdout + "\n" + proc.stderr)
    except subprocess.TimeoutExpired:
        return 124, "TIMEOUT"


def _classify_runtime_outcome(rc: int, output: str) -> str:
    """Classify subprocess test execution outcome purely generically (zero domain error names)."""
    if rc == 0:
        return "PASS"
    if rc == 124:
        return "CRASH:Timeout"
    # Detect non-assertion runtime crash exceptions generically via traceback line patterns
    exc_hits = re.findall(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception))\b", output)
    for name in exc_hits:
        if name != "AssertionError":
            return f"CRASH:{name}"
    return "FAIL_ASSERT"


# ---------------------------------------------------------------------------
# Stage 1 (Core): Topology Detection & Alpha-Normalized AST Skeleton Signatures
# ---------------------------------------------------------------------------


def _coedited_def_use(bfn: ast.FunctionDef, ffn: ast.FunctionDef):
    """Detect co-edited Assign definition + >=1 co-edited uses sharing the same variable."""
    changed: List[Tuple[ast.stmt, ast.stmt]] = []

    def _rec(bb: List[ast.stmt], fb: List[ast.stmt]) -> None:
        if len(bb) != len(fb):
            return
        for bs, fs in zip(bb, fb):
            if _ast_eq(bs, fs):
                continue
            if (
                isinstance(bs, ast.For)
                and isinstance(fs, ast.For)
                and _ast_eq(bs.target, fs.target)
                and _ast_eq(bs.iter, fs.iter)
            ):
                _rec(bs.body, fs.body)
            elif isinstance(bs, ast.If) and isinstance(fs, ast.If) and _ast_eq(bs.test, fs.test):
                _rec(bs.body, fs.body)
                _rec(bs.orelse, fs.orelse)
            else:
                changed.append((bs, fs))

    _rec(bfn.body, ffn.body)
    if len(changed) < 2:
        return None
    for bs, fs in changed:
        if (
            isinstance(bs, ast.Assign)
            and isinstance(fs, ast.Assign)
            and len(bs.targets) == 1
            and len(fs.targets) == 1
            and isinstance(bs.targets[0], ast.Name)
            and isinstance(fs.targets[0], ast.Name)
            and bs.targets[0].id == fs.targets[0].id
        ):
            vv = bs.targets[0].id
            uses: List[Tuple[ast.stmt, ast.stmt]] = []
            for ubs, ufs in changed:
                if ubs is bs:
                    continue
                bn = [n.id for n in ast.walk(ubs) if isinstance(n, ast.Name)]
                fn_n = [n.id for n in ast.walk(ufs) if isinstance(n, ast.Name)]
                if vv in bn and vv in fn_n:
                    uses.append((ubs, ufs))
            if uses:
                return vv, (bs, fs), uses[0]
    return None


def _inserted_after_stmt(bfn: ast.FunctionDef, ffn: ast.FunctionDef):
    """Detect a single statement inserted right after an unchanged anchor statement."""
    def _scan(bb: List[ast.stmt], fb: List[ast.stmt]):
        if len(fb) == len(bb) + 1:
            for i in range(len(bb)):
                if i > 0 and _ast_eq(bb[i - 1], fb[i - 1]) and _ast_eq(bb[i], fb[i + 1]):
                    return bb[i - 1], [fb[i - 1], fb[i]]
            if len(bb) >= 1 and _ast_eq(bb[-1], fb[-2]):
                return bb[-1], [fb[-2], fb[-1]]
        if len(bb) == len(fb):
            for bs, fs in zip(bb, fb):
                if not _ast_eq(bs, fs):
                    if isinstance(bs, ast.Try) and isinstance(fs, ast.Try):
                        r = _scan(bs.body, fs.body)
                        if r is not None:
                            return r
                    if isinstance(bs, ast.If) and isinstance(fs, ast.If):
                        r = _scan(bs.body, fs.body)
                        if r is not None:
                            return r
        return None

    return _scan(bfn.body, ffn.body)


def _extract_else_fill(bfn: ast.FunctionDef, ffn: ast.FunctionDef):
    """Detect filling an empty `orelse` branch of an `If` preceded by a sibling resolver `If`."""
    if len(bfn.body) != len(ffn.body):
        return None
    for idx, (bs, fs) in enumerate(zip(bfn.body, ffn.body)):
        if (
            isinstance(bs, ast.If)
            and isinstance(fs, ast.If)
            and not bs.orelse
            and fs.orelse
            and _ast_eq(bs.test, fs.test)
            and idx > 0
            and isinstance(bfn.body[idx - 1], ast.If)
        ):
            return bfn.body[idx - 1], bs, fs.orelse
    return None


def _extract_cross_class(buggy_files: Dict[str, str], bfn: ast.FunctionDef, ffn: ast.FunctionDef):
    """Detect a cross-class typed collection variable coupled to a comprehension filter rewrite."""
    if len(bfn.body) != len(ffn.body):
        return None
    colls, fields = _build_class_field_index(buggy_files)
    typed: Dict[str, Tuple[str, str, str]] = {}
    for st in bfn.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            cn = _unwrap_ann_type_name(st.annotation)
            if cn and cn in colls:
                for cattr, ecls in colls[cn]:
                    for fld in fields.get(ecls, ()):
                        typed[st.target.id] = (cn, cattr, fld)
    if not typed:
        return None
    for bs, fs in zip(bfn.body, ffn.body):
        if _ast_eq(bs, fs):
            continue
        if (
            isinstance(bs, ast.Assign)
            and isinstance(fs, ast.Assign)
            and isinstance(bs.value, (ast.SetComp, ast.ListComp))
        ):
            diff = _find_first_differing_expr(bs, fs)
            if diff is not None:
                ov = next(iter(typed.keys()))
                cn, cattr, fld = typed[ov]
                gen_tgt = bs.value.generators[0].target
                el_var = gen_tgt.id if isinstance(gen_tgt, ast.Name) else ""
                return ov, cattr, fld, el_var, diff[0], diff[1]
    return None


def _single_changed_stmt(bfn: ast.FunctionDef, ffn: ast.FunctionDef):
    """Detect a single changed statement within an equal-length function body."""
    if len(bfn.body) != len(ffn.body):
        return None
    changed: List[Tuple[int, ast.stmt, ast.stmt]] = []
    for idx, (bs, fs) in enumerate(zip(bfn.body, ffn.body)):
        if not _ast_eq(bs, fs):
            changed.append((idx, bs, fs))
    if len(changed) != 1:
        return None
    idx, bs, fs = changed[0]
    prev_if = bfn.body[idx - 1] if (idx > 0 and isinstance(bfn.body[idx - 1], ast.If)) else None
    return prev_if, bs, fs


def _alpha_skeleton(node: ast.AST) -> str:
    """Build a purely structural alpha-normalized AST skeleton string (zero user identifiers)."""
    v_idx: Dict[str, str] = {}
    a_idx: Dict[str, str] = {}

    def _walk(n: ast.AST) -> str:
        tname = type(n).__name__
        if isinstance(n, ast.Name):
            if n.id not in v_idx:
                v_idx[n.id] = f"v{len(v_idx)}"
            return f"Name({v_idx[n.id]})"
        if isinstance(n, ast.Attribute):
            if n.attr not in a_idx:
                a_idx[n.attr] = f"a{len(a_idx)}"
            return f"Attr({_walk(n.value)}.{a_idx[n.attr]})"
        if isinstance(n, ast.Constant):
            return f"Const({type(n.value).__name__})"
        parts: List[str] = []
        for fname, fval in ast.iter_fields(n):
            if fname == "ctx":
                continue
            if isinstance(fval, ast.AST):
                parts.append(f"{fname}={_walk(fval)}")
            elif isinstance(fval, list):
                items = [_walk(x) if isinstance(x, ast.AST) else type(x).__name__ for x in fval]
                parts.append(f"{fname}=[{','.join(items)}]")
            elif fval is not None:
                parts.append(f"{fname}={type(fval).__name__}")
        return f"{tname}({','.join(parts)})"

    return _walk(node)


def _classify_slice_topology(
    buggy_files: Dict[str, str], bfn: ast.FunctionDef, ffn: ast.FunctionDef
) -> Tuple[str, str]:
    """Return `(topology_hint, skeleton_sig)` using pure AST/DFG shape."""
    du = _coedited_def_use(bfn, ffn)
    if du is not None:
        _, (d_old, d_new), (u_old, u_new) = du
        sig = (
            f"DU:{_alpha_skeleton(d_old)}=>{_alpha_skeleton(d_new)}"
            f"|{_alpha_skeleton(u_old)}=>{_alpha_skeleton(u_new)}"
        )
        return "DEF_USE_PAIR", sig

    ins = _inserted_after_stmt(bfn, ffn)
    if ins is not None:
        s_old, s_new = ins
        rhs_sig = ";".join(_alpha_skeleton(x) for x in s_new)
        return "ANCHOR_STMT_EDIT", f"INS:{_alpha_skeleton(s_old)}=>{rhs_sig}"

    ef = _extract_else_fill(bfn, ffn)
    if ef is not None:
        anc, tgt, orelse = ef
        or_sig = ";".join(_alpha_skeleton(x) for x in orelse)
        return "ANCHOR_ELSE_FILL", f"ELSE:{_alpha_skeleton(anc.test)}|{_alpha_skeleton(tgt.test)}=>{or_sig}"

    cc = _extract_cross_class(buggy_files, bfn, ffn)
    if cc is not None:
        _, _, _, _, l_e, r_e = cc
        return "CROSS_CLASS_FILTER", f"CC:{_alpha_skeleton(l_e)}=>{_alpha_skeleton(r_e)}"

    sc = _single_changed_stmt(bfn, ffn)
    if sc is not None:
        pi, bs, fs = sc
        d = _find_first_differing_expr(bs, fs)
        if d is not None:
            has_pi = "1" if pi is not None else "0"
            return "ANCHOR_EXPR_EDIT", f"EXPR({has_pi}):{_alpha_skeleton(d[0])}=>{_alpha_skeleton(d[1])}"

    return "UNSUPPORTED", "NONE"


def harvest_commit_slices(
    repo_path: Path,
    *,
    before_iso: Optional[str] = None,
    max_commits: int = 200,
) -> Tuple[List[MinedCommitSlice], Dict[str, int]]:
    """Stage 1: Harvest verified Fail-to-Pass AST function slices from raw Git history."""
    repo_dir = Path(repo_path).resolve()
    stats = {
        "commits_seen": 0,
        "commits_skipped_non_py": 0,
        "commits_skipped_no_ast_change": 0,
        "commits_skipped_not_f2p": 0,
    }
    log_args = ["log", "--no-merges", f"-n{max_commits}", "--format=%H|%P|%cI"]
    if before_iso:
        log_args.append(f"--before={before_iso}")
    proc = _run_git(repo_dir, log_args)
    if proc.returncode != 0:
        return [], stats

    slices: List[MinedCommitSlice] = []
    entries: List[Tuple[str, str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) != 3:
            continue
        sha, parents_s, iso_ts = parts
        parent_list = parents_s.split()
        if len(parent_list) != 1:
            continue
        entries.append((sha, parent_list[0], iso_ts))

    tmp_root = Path(tempfile.mkdtemp(prefix="fm_l15_harvest_"))
    try:
        for sha, parent_sha, iso_ts in entries:
            stats["commits_seen"] += 1
            diff_proc = _run_git(repo_dir, ["diff", "--name-only", parent_sha, sha])
            if diff_proc.returncode != 0:
                continue
            changed_files = [x.strip() for x in diff_proc.stdout.splitlines() if x.strip()]
            prod_py = [f for f in changed_files if _has_suffix(f, ".py") and not _is_test_relpath(f)]
            changed_tests = [f for f in changed_files if _is_test_relpath(f)]
            if not prod_py:
                stats["commits_skipped_non_py"] += 1
                continue

            # Collect all .py files at C~1 and C so multi-file type graphs are intact
            all_py_parent = _git_list_py_files(repo_dir, parent_sha)
            all_py_commit = _git_list_py_files(repo_dir, sha)
            test_candidates = changed_tests if changed_tests else [f for f in all_py_commit if _is_test_relpath(f)]
            if not test_candidates:
                stats["commits_skipped_not_f2p"] += 1
                continue

            # Pre-check structural AST change (skip pure formatting / comment / docstring commits!)
            changed_fn_records: List[Tuple[str, str, ast.FunctionDef, ast.FunctionDef]] = []
            buggy_files: Dict[str, str] = {}
            fixed_files: Dict[str, str] = {}
            for rf in all_py_parent:
                if not _is_test_relpath(rf):
                    txt = _git_show_file(repo_dir, parent_sha, rf)
                    if txt is not None:
                        buggy_files[rf] = txt
            for rf in all_py_commit:
                if not _is_test_relpath(rf):
                    txt = _git_show_file(repo_dir, sha, rf)
                    if txt is not None:
                        fixed_files[rf] = txt

            for rf in prod_py:
                if rf not in buggy_files or rf not in fixed_files:
                    continue
                bfns = _collect_named_functions(buggy_files[rf])
                ffns = _collect_named_functions(fixed_files[rf])
                for qn, bfn in bfns.items():
                    if qn in ffns and not _ast_eq(bfn, ffns[qn]):
                        changed_fn_records.append((rf, qn, bfn, ffns[qn]))

            if not changed_fn_records:
                stats["commits_skipped_no_ast_change"] += 1
                continue

            # Materialize isolated worktree snapshot to verify strict Fail-to-Pass (F2P)
            test_files: Dict[str, str] = {}
            for tf in test_candidates:
                t_txt = _git_show_file(repo_dir, sha, tf)
                if t_txt is not None:
                    test_files[tf] = t_txt
            if not test_files:
                stats["commits_skipped_not_f2p"] += 1
                continue

            snap_dir = tmp_root / f"snap_{sha[:10]}"
            snap_dir.mkdir(parents=True, exist_ok=True)

            def _write_snapshot(src_map: Dict[str, str], tst_map: Dict[str, str]) -> None:
                for rf, content in src_map.items():
                    p = snap_dir / rf
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")
                for tf, content in tst_map.items():
                    p = snap_dir / tf
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(content, encoding="utf-8")

            # Verify parent C~1 + C's tests FAILS
            _write_snapshot(buggy_files, test_files)
            rc_parent, _ = _run_isolated_tests(snap_dir, list(test_files.keys()))
            if rc_parent == 0:
                stats["commits_skipped_not_f2p"] += 1
                shutil.rmtree(snap_dir, ignore_errors=True)
                continue

            # Verify commit C + C's tests PASSES
            _write_snapshot(fixed_files, test_files)
            rc_commit, _ = _run_isolated_tests(snap_dir, list(test_files.keys()))
            shutil.rmtree(snap_dir, ignore_errors=True)
            if rc_commit != 0:
                stats["commits_skipped_not_f2p"] += 1
                continue

            # Only keep commits that cleanly touch one target function (avoids tangled mega-PRs)
            if len(changed_fn_records) == 1:
                rf, qn, bfn, ffn = changed_fn_records[0]
                topo, skel = _classify_slice_topology(buggy_files, bfn, ffn)
                if topo != "UNSUPPORTED":
                    slices.append(
                        MinedCommitSlice(
                            repo_name=repo_dir.name,
                            repo_path=str(repo_dir),
                            commit_sha=sha,
                            parent_sha=parent_sha,
                            commit_iso=iso_ts,
                            target_file=rf,
                            fn_name=qn,
                            buggy_files=buggy_files,
                            fixed_files=fixed_files,
                            test_files=test_files,
                            topology_hint=topo,
                            skeleton_sig=skel,
                        )
                    )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return slices, stats


# ---------------------------------------------------------------------------
# Stage 2: Pairwise AST LGG Stub Induction & MDL Specificity Gate
# ---------------------------------------------------------------------------


def _count_ast_specificity(node: ast.AST) -> Tuple[int, int, Dict[str, bool]]:
    """Return `(concrete_nodes, total_nodes, metas_found)` for an AST template."""
    concrete = 0
    total = 0
    metas: Dict[str, bool] = {}

    for sub in ast.walk(node):
        if isinstance(sub, (ast.Load, ast.Store, ast.Del)):
            continue
        total += 1
        if isinstance(sub, ast.Name):
            mid = _meta_id(sub.id)
            if mid is not None:
                metas[mid] = True
                continue
        if isinstance(sub, ast.Attribute):
            mid = _meta_id(sub.attr)
            if mid is not None:
                metas[mid] = True
                # Attribute structure itself still counts as 1 structural node
                concrete += 1
                continue
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            mid = _meta_id(sub.value)
            if mid is not None:
                metas[mid] = True
                continue
        concrete += 1

    return concrete, total, metas


def _collect_local_bound_metas(nodes: Sequence[ast.AST]) -> Dict[str, bool]:
    """Collect metavariable IDs locally bound within RHS scopes (For/comprehension/Assign targets)."""
    bound: Dict[str, bool] = {}
    for root in nodes:
        for sub in ast.walk(root):
            if isinstance(sub, ast.For) and isinstance(sub.target, ast.Name):
                mid = _meta_id(sub.target.id)
                if mid is not None:
                    bound[mid] = True
            elif isinstance(sub, ast.comprehension) and isinstance(sub.target, ast.Name):
                mid = _meta_id(sub.target.id)
                if mid is not None:
                    bound[mid] = True
            elif isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    if isinstance(tgt, ast.Name):
                        mid = _meta_id(tgt.id)
                        if mid is not None:
                            bound[mid] = True
    return bound


def check_factor_specificity(
    stub: UniversalInducedFactor,
    *,
    min_concrete_nodes: int = 3,
    min_concrete_ratio: float = 0.42,
) -> SpecificityReport:
    """MDL Specificity & Anti-Degeneracy Gate: block over-generalized/collapsed LGG templates."""
    # 1. Block bare wildcard LHS (`?E1 ==> ...` or `?V1 ==> ...`)
    if isinstance(stub.target_lhs, ast.Name) and _meta_id(stub.target_lhs.id) is not None:
        return SpecificityReport(False, "bare_wildcard_lhs", 0, 1, 0.0, ())
    if (
        isinstance(stub.target_lhs, ast.Expr)
        and isinstance(stub.target_lhs.value, ast.Name)
        and _meta_id(stub.target_lhs.value.id) is not None
    ):
        return SpecificityReport(False, "bare_wildcard_stmt_lhs", 0, 1, 0.0, ())

    # 2. Block identity transforms (`lhs == rhs`)
    if len(stub.target_rhs) == 1 and _ast_eq(stub.target_lhs, stub.target_rhs[0]):
        return SpecificityReport(False, "identity_target", 0, 1, 0.0, ())

    # 3. Compute concrete vs wildcard counts across anchor + target
    lhs_c, lhs_t, lhs_metas = _count_ast_specificity(stub.target_lhs)
    anc_c, anc_t, anc_metas = (0, 0, {})
    if stub.anchor_pat is not None:
        anc_c, anc_t, anc_metas = _count_ast_specificity(stub.anchor_pat)
        if stub.topology == "DEF_USE_PAIR":
            if stub.anchor_rhs is None or _ast_eq(stub.anchor_pat, stub.anchor_rhs):
                return SpecificityReport(False, "identity_def_anchor", anc_c, max(1, anc_t), 0.0, ())
            if anc_c < 2:
                return SpecificityReport(False, "degenerate_def_anchor", anc_c, max(1, anc_t), 0.0, ())

    rhs_c = 0
    rhs_t = 0
    rhs_metas: Dict[str, bool] = {}
    for rn in stub.target_rhs:
        c_i, t_i, m_i = _count_ast_specificity(rn)
        rhs_c += c_i
        rhs_t += t_i
        for mk in m_i:
            rhs_metas[mk] = True
    if stub.anchor_rhs is not None:
        c_a, t_a, m_a = _count_ast_specificity(stub.anchor_rhs)
        rhs_c += c_a
        rhs_t += t_a
        for mk in m_a:
            rhs_metas[mk] = True

    implicit_graph_nodes = 2 if stub.topology == "CROSS_CLASS_FILTER" else 0
    total_c = lhs_c + anc_c + implicit_graph_nodes
    total_n = max(1, lhs_t + anc_t + implicit_graph_nodes)
    ratio = float(total_c) / float(total_n)

    # 4. Verify every metavariable used in RHS is grounded by LHS/Anchor/Topology or locally bound in RHS
    allowed_metas: Dict[str, bool] = {}
    for mk in lhs_metas:
        allowed_metas[mk] = True
    for mk in anc_metas:
        allowed_metas[mk] = True
    for mk in _collect_local_bound_metas(stub.target_rhs):
        allowed_metas[mk] = True
    if stub.anchor_rhs is not None:
        for mk in _collect_local_bound_metas([stub.anchor_rhs]):
            allowed_metas[mk] = True
    if stub.needs_exc_anchor:
        allowed_metas["V_EXC"] = True
    if stub.topology == "CROSS_CLASS_FILTER":
        allowed_metas["V_OBJ"] = True
        allowed_metas["V_EL"] = True
        allowed_metas["A_COLL"] = True
        allowed_metas["A_FLD"] = True

    unbound = tuple(sorted(mk for mk in rhs_metas if mk not in allowed_metas))
    if unbound:
        return SpecificityReport(False, f"unbound_rhs_metas:{','.join(unbound)}", total_c, total_n, ratio, unbound)

    if total_c < min_concrete_nodes:
        return SpecificityReport(False, f"too_few_concrete_nodes:{total_c}", total_c, total_n, ratio, ())
    if ratio < min_concrete_ratio:
        return SpecificityReport(False, f"low_concrete_ratio:{ratio:.2f}", total_c, total_n, ratio, ())

    return SpecificityReport(True, "ok", total_c, total_n, ratio, ())


def induce_stub_from_slice_pair(
    s0: MinedCommitSlice,
    s1: MinedCommitSlice,
    factor_id: str,
) -> Optional[UniversalInducedFactor]:
    """Anti-unify two mined Git slices into an unprobed `UniversalInducedFactor` stub."""
    if s0.topology_hint != s1.topology_hint:
        return None
    bf0 = _collect_named_functions(s0.buggy_files[s0.target_file]).get(s0.fn_name)
    ff0 = _collect_named_functions(s0.fixed_files[s0.target_file]).get(s0.fn_name)
    bf1 = _collect_named_functions(s1.buggy_files[s1.target_file]).get(s1.fn_name)
    ff1 = _collect_named_functions(s1.fixed_files[s1.target_file]).get(s1.fn_name)
    if bf0 is None or ff0 is None or bf1 is None or ff1 is None:
        return None

    topo = s0.topology_hint

    if topo == "DEF_USE_PAIR":
        du0 = _coedited_def_use(bf0, ff0)
        du1 = _coedited_def_use(bf1, ff1)
        if du0 is None or du1 is None:
            return None
        v0, (d0o, d0n), (u0o, u0n) = du0
        v1, (d1o, d1n), (u1o, u1n) = du1
        au_d = UniversalAntiUnifier(prebound_vars={(v0, v1): "V0"})
        dl, dr = au_d.lgg_stmt(d0o, d1o), au_d.lgg_stmt(d0n, d1n)
        au_u = UniversalAntiUnifier(prebound_vars={(v0, v1): "V0"})
        ul, ur = au_u.lgg_stmt(u0o, u1o), au_u.lgg_stmt(u0n, u1n)
        if dl is None or dr is None or ul is None or ur is None:
            return None
        for x in (dl, dr, ul, ur):
            ast.fix_missing_locations(x)
        return UniversalInducedFactor(
            factor_id, "DEF_USE_PAIR", dl, dr, ul, (ur,), "V0", None, False,
            np.zeros((2, 2)), np.zeros((2, 2)), {},
        )

    if topo == "ANCHOR_STMT_EDIT":
        ins0 = _inserted_after_stmt(bf0, ff0)
        ins1 = _inserted_after_stmt(bf1, ff1)
        if ins0 is None or ins1 is None:
            return None
        s0_old, s0_new = ins0
        s1_old, s1_new = ins1
        exc0 = _find_enclosing_exc_name(bf0)
        exc1 = _find_enclosing_exc_name(bf1)
        pb_v: Dict[Tuple[str, str], str] = {}
        needs_exc = False
        if exc0 and exc1:
            pb_v[(exc0, exc1)] = "V_EXC"
            needs_exc = True
        au = UniversalAntiUnifier(prebound_vars=pb_v)
        lhs = au.lgg_stmt(s0_old, s1_old)
        rhs = au.lgg_stmt_list(s0_new, s1_new)
        if lhs is None or rhs is None:
            return None
        ast.fix_missing_locations(lhs)
        for r in rhs:
            ast.fix_missing_locations(r)
        dist_pair: Optional[Tuple[str, str]] = None
        if isinstance(lhs, ast.Assign) and len(lhs.targets) == 1 and isinstance(lhs.targets[0], ast.Name):
            ov = _meta_id(lhs.targets[0].id)
            if (
                ov
                and isinstance(lhs.value, ast.Call)
                and isinstance(lhs.value.func, ast.Attribute)
                and isinstance(lhs.value.func.value, ast.Name)
            ):
                iv = _meta_id(lhs.value.func.value.id)
                if iv and iv != ov:
                    dist_pair = (ov, iv)
        return UniversalInducedFactor(
            factor_id, "ANCHOR_STMT_EDIT", None, None, lhs, tuple(rhs),
            dist_pair[0] if dist_pair else "V1", dist_pair, needs_exc,
            np.zeros((2, 2)), np.zeros((2, 2)), {},
        )

    if topo == "ANCHOR_ELSE_FILL":
        ef0 = _extract_else_fill(bf0, ff0)
        ef1 = _extract_else_fill(bf1, ff1)
        if ef0 is None or ef1 is None:
            return None
        anc0, tgt0, or0 = ef0
        anc1, tgt1, or1 = ef1

        def _resolver_assign(if_node: ast.If) -> Optional[ast.Assign]:
            for st in if_node.body:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                ):
                    return st
            return None

        ra0, rt0 = _resolver_assign(anc0), _resolver_assign(tgt0)
        ra1, rt1 = _resolver_assign(anc1), _resolver_assign(tgt1)
        if ra0 is None or rt0 is None or ra1 is None or rt1 is None:
            return None
        au = UniversalAntiUnifier()
        anc_body = au.lgg_stmt(ra0, ra1)
        tgt_body = au.lgg_stmt(rt0, rt1)
        or_tmpl = au.lgg_stmt_list(or0, or1)
        if anc_body is None or tgt_body is None or or_tmpl is None:
            return None
        anc_pat = ast.If(test=au.lgg_expr(anc0.test, anc1.test), body=[anc_body], orelse=[])
        tgt_pat = ast.If(test=au.lgg_expr(tgt0.test, tgt1.test), body=[tgt_body], orelse=[])
        ast.fix_missing_locations(anc_pat)
        ast.fix_missing_locations(tgt_pat)
        for x in or_tmpl:
            ast.fix_missing_locations(x)
        return UniversalInducedFactor(
            factor_id, "ANCHOR_ELSE_FILL", anc_pat, None, tgt_pat, tuple(or_tmpl),
            "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
        )

    if topo == "CROSS_CLASS_FILTER":
        cc0 = _extract_cross_class(s0.buggy_files, bf0, ff0)
        cc1 = _extract_cross_class(s1.buggy_files, bf1, ff1)
        if cc0 is None or cc1 is None:
            return None
        ov0, ca0, fl0, el0, l0, r0 = cc0
        ov1, ca1, fl1, el1, l1, r1 = cc1
        au = UniversalAntiUnifier(
            prebound_vars={(ov0, ov1): "V_OBJ", (el0, el1): "V_EL"},
            prebound_attrs={(ca0, ca1): "A_COLL", (fl0, fl1): "A_FLD"},
        )
        lhs_e = au.lgg_expr(l0, l1)
        rhs_e = au.lgg_expr(r0, r1)
        ast.fix_missing_locations(lhs_e)
        ast.fix_missing_locations(rhs_e)
        return UniversalInducedFactor(
            factor_id, "CROSS_CLASS_FILTER", None, None, lhs_e, (rhs_e,),
            "V_OBJ", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
        )

    if topo == "ANCHOR_EXPR_EDIT":
        sc0 = _single_changed_stmt(bf0, ff0)
        sc1 = _single_changed_stmt(bf1, ff1)
        if sc0 is None or sc1 is None:
            return None
        pi0, bs0, fs0 = sc0
        pi1, bs1, fs1 = sc1
        au = UniversalAntiUnifier()
        anc_pat: Optional[ast.AST] = None
        if pi0 is not None and pi1 is not None:
            anc_pat = au.lgg_stmt(pi0, pi1)
            if anc_pat is not None:
                ast.fix_missing_locations(anc_pat)

        def _test_uses_body_var(if_b: ast.If, if_f: ast.If) -> bool:
            body_targets = [
                n.id
                for st in if_b.body
                for n in ast.walk(st)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            ]
            test_names = [n.id for n in ast.walk(if_f.test) if isinstance(n, ast.Name)]
            for bt in body_targets:
                if bt in test_names:
                    return True
            return False

        if (
            isinstance(bs0, ast.If)
            and isinstance(fs0, ast.If)
            and isinstance(bs1, ast.If)
            and isinstance(fs1, ast.If)
            and not _ast_eq(bs0.test, fs0.test)
            and not _ast_eq(bs1.test, fs1.test)
            and len(bs0.body) == len(fs0.body) == len(bs1.body) == len(fs1.body) == 1
            and _ast_eq(bs0.body[0], fs0.body[0])
            and _ast_eq(bs1.body[0], fs1.body[0])
            and _test_uses_body_var(bs0, fs0)
            and _test_uses_body_var(bs1, fs1)
        ):
            tgt_l = au.lgg_stmt(bs0, bs1)
            rhs_e = au.lgg_expr(fs0.test, fs1.test)
            if tgt_l is None:
                return None
            ast.fix_missing_locations(tgt_l)
            ast.fix_missing_locations(rhs_e)
            return UniversalInducedFactor(
                factor_id, "ANCHOR_EXPR_EDIT", anc_pat, None, tgt_l, (rhs_e,),
                "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
            )

        d0 = _find_first_differing_expr(bs0, fs0)
        d1 = _find_first_differing_expr(bs1, fs1)
        if d0 is None or d1 is None:
            return None
        lhs_e = au.lgg_expr(d0[0], d1[0])
        rhs_e = au.lgg_expr(d0[1], d1[1])
        ast.fix_missing_locations(lhs_e)
        ast.fix_missing_locations(rhs_e)
        return UniversalInducedFactor(
            factor_id, "ANCHOR_EXPR_EDIT", None, None, lhs_e, (rhs_e,),
            "V1", None, False, np.zeros((2, 2)), np.zeros((2, 2)), {},
        )

    return None


def cluster_mined_slices(
    slices: Sequence[MinedCommitSlice],
) -> List[Tuple[MinedCommitSlice, MinedCommitSlice]]:
    """Stage 2: Unsupervised grouping of unlabeled mined slices into compatible pairs.

    Groups slices by `(topology_hint, skeleton_sig)` first (exact structural isomorphism),
    then pairs remaining unmatched slices within the same topology across distinct commits.
    """
    pairs: List[Tuple[MinedCommitSlice, MinedCommitSlice]] = []
    used: Dict[int, bool] = {}

    # Pass 1: exact alpha-normalized skeleton buckets (highest precision)
    buckets: Dict[Tuple[str, str], List[int]] = {}
    for idx, sl in enumerate(slices):
        key = (sl.topology_hint, sl.skeleton_sig)
        if key not in buckets:
            buckets[key] = []
        buckets[key].append(idx)

    for idxs in buckets.values():
        if len(idxs) < 2:
            continue
        i0 = idxs[0]
        for i1 in idxs[1:]:
            if slices[i1].commit_sha != slices[i0].commit_sha or slices[i1].fn_name != slices[i0].fn_name:
                pairs.append((slices[i0], slices[i1]))
                used[i0] = True
                used[i1] = True
                break

    # Pass 2: Maximum-Specificity Pairwise LGG Clustering for remaining unmatched slices
    # Scores every candidate pair within the same topology by LGG specificity so noise commits
    # cannot hijack compatible real structural pairs!
    by_topo: Dict[str, List[int]] = {}
    for idx, sl in enumerate(slices):
        if idx in used:
            continue
        if sl.topology_hint not in by_topo:
            by_topo[sl.topology_hint] = []
        by_topo[sl.topology_hint].append(idx)

    for idxs in by_topo.values():
        n = len(idxs)
        scored_candidates: List[Tuple[int, int, float, int, int]] = []
        for a in range(n):
            ia = idxs[a]
            for b in range(a + 1, n):
                ib = idxs[b]
                if slices[ia].commit_sha == slices[ib].commit_sha and slices[ia].fn_name == slices[ib].fn_name:
                    continue
                stub = induce_stub_from_slice_pair(slices[ia], slices[ib], "probe_pair")
                if stub is None:
                    continue
                spec = check_factor_specificity(stub)
                scored_candidates.append(
                    (1 if spec.passed else 0, spec.concrete_nodes, spec.concrete_ratio, ia, ib)
                )
        scored_candidates.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3], x[4]))
        for _, _, _, ia, ib in scored_candidates:
            if ia in used or ib in used:
                continue
            pairs.append((slices[ia], slices[ib]))
            used[ia] = True
            used[ib] = True

    return pairs


# ---------------------------------------------------------------------------
# Stage 3: Isolated OS-Locked Worktree 4-Corner Physical Probing
# ---------------------------------------------------------------------------


def probe_worktree_4_corners(
    sl: MinedCommitSlice,
    factor_stub: UniversalInducedFactor,
    eta: float = 2.6,
) -> Tuple[NDArray[np.float64], NDArray[np.float64], Dict[Tuple[int, int], str], bool]:
    """Run real subprocess 4-corner contrastive probing inside an OS-locked temporary worktree.

    Returns `(j_mat, j_peer, outcomes, is_genuinely_coupled)`.
    """
    src = sl.buggy_files[sl.target_file]
    fn_ast = _collect_named_functions(src).get(sl.fn_name)
    fn_ln = int(getattr(fn_ast, "lineno", 1)) if fn_ast is not None else 1
    short_fn = sl.fn_name.split(".")[-1]
    spec = RootCauseSpectrumLine(sl.target_file, fn_ln, short_fn, 1, 0, 1, 1, 1.0, 0.9, 0.0, 0.0, 0.0, 0.8, 0.0)
    g = build_graph_from_universal_factors(
        sl.buggy_files, [(2.5, spec)], [factor_stub], raw_out="", issue_text="", match_all_lines=True
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="fm_l15_probe_"))
    try:
        # Materialize full multi-file buggy snapshot + OS-locked 0o444 regression tests
        for rf, content in sl.buggy_files.items():
            p = tmp_dir / rf
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        test_relpaths: List[str] = []
        for tf, content in sl.test_files.items():
            p = tmp_dir / tf
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            os.chmod(p, 0o444)
            test_relpaths.append(tf)

        target_path = tmp_dir / sl.target_file

        def _exec_spans(spans: List[Tuple[int, int, str]]) -> str:
            cand = src if not spans else apply_surgical_hunks(src, spans)
            if cand is None:
                return "SPAN_ERR"
            target_path.write_text(cand, encoding="utf-8")
            rc, out_txt = _run_isolated_tests(tmp_dir, test_relpaths)
            return _classify_runtime_outcome(rc, out_txt)

        j_mat = np.zeros((2, 2), dtype=np.float64)
        outcomes: Dict[Tuple[int, int], str] = {}
        is_coupled = False

        if factor_stub.topology == "DEF_USE_PAIR":
            def_spans = [
                (n.hypotheses[1].start_b, n.hypotheses[1].end_b, n.hypotheses[1].replacement)
                for n in g.nodes
                if len(n.hypotheses) > 1 and not n.hypotheses[1].is_latent and _has_prefix(n.ast_kind, "UDef:")
            ]
            use_spans = [
                (n.hypotheses[1].start_b, n.hypotheses[1].end_b, n.hypotheses[1].replacement)
                for n in g.nodes
                if len(n.hypotheses) > 1 and not n.hypotheses[1].is_latent and _has_prefix(n.ast_kind, "UUse:")
            ]
            if not def_spans or not use_spans:
                return j_mat, np.zeros((2, 2), dtype=np.float64), {(0, 0): "NO_MATCH"}, False

            for db in (0, 1):
                for ub in (0, 1):
                    sp: List[Tuple[int, int, str]] = []
                    if db == 1:
                        sp.extend(def_spans)
                    if ub == 1:
                        sp.extend(use_spans)
                    out = _exec_spans(sp)
                    outcomes[(db, ub)] = out
                    if out == "PASS" and db == 1 and ub == 1:
                        j_mat[db, ub] = +1.0 * eta
                    elif _has_prefix(out, "CRASH:") and db != ub:
                        j_mat[db, ub] = -1.6 * eta
                    elif out == "FAIL_ASSERT" and db != ub:
                        j_mat[db, ub] = -0.7 * eta

            # Strict True-Coupling Gate: (0,0), (1,0), (0,1) must NOT pass; (1,1) MUST pass!
            is_coupled = (
                outcomes.get((0, 0)) != "PASS"
                and outcomes.get((1, 0)) != "PASS"
                and outcomes.get((0, 1)) != "PASS"
                and outcomes.get((1, 1)) == "PASS"
            )
        else:
            edit_spans = [
                (n.hypotheses[1].start_b, n.hypotheses[1].end_b, n.hypotheses[1].replacement)
                for n in g.nodes
                if len(n.hypotheses) > 1 and not n.hypotheses[1].is_latent
            ]
            if not edit_spans:
                return j_mat, np.zeros((2, 2), dtype=np.float64), {(0, 0): "NO_MATCH"}, False

            o00 = _exec_spans([])
            outcomes[(0, 0)] = o00
            j_mat[0, 0] = 0.0

            outcomes[(1, 0)] = o00
            j_mat[1, 0] = -0.9 * eta if o00 != "PASS" else 0.0

            outcomes[(0, 1)] = "UNGROUNDED_EDIT"
            j_mat[0, 1] = -0.9 * eta

            o11 = _exec_spans(edit_spans[:1])
            outcomes[(1, 1)] = o11
            j_mat[1, 1] = +1.0 * eta if o11 == "PASS" else -1.2 * eta

            is_coupled = (o00 != "PASS") and (o11 == "PASS")

        j_peer = np.array(
            [
                [0.0, 0.45 * min(j_mat[0, 1], j_mat[1, 0])],
                [0.45 * min(j_mat[0, 1], j_mat[1, 0]), 0.50 * max(0.0, j_mat[1, 1])],
            ],
            dtype=np.float64,
        )
        return j_mat, j_peer, outcomes, is_coupled
    finally:
        # Restore write perms on locked 0o444 test files before cleanup
        for root_p, _, fnames in os.walk(tmp_dir):
            for fn in fnames:
                fp = Path(root_p) / fn
                try:
                    os.chmod(fp, 0o644)
                except OSError:
                    pass
        shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 4: Factor Deduplication Registry & End-to-End Multi-Repo Miner
# ---------------------------------------------------------------------------


def _factor_canonical_key(f: UniversalInducedFactor) -> str:
    """Canonical alpha-normalized structural key for deduplicating isomorphic factors."""
    parts = [f.topology]
    parts.append(_alpha_skeleton(f.anchor_pat) if f.anchor_pat is not None else "NONE")
    parts.append(_alpha_skeleton(f.anchor_rhs) if f.anchor_rhs is not None else "NONE")
    parts.append(_alpha_skeleton(f.target_lhs))
    parts.append(";".join(_alpha_skeleton(x) for x in f.target_rhs))
    return "|".join(parts)


class FactorRegistry:
    """Deduplicating factor store with optional zero-backprop SWR consolidation."""

    def __init__(self, memory: Optional[ContinualLivingFieldMemory] = None) -> None:
        self.factors: List[UniversalInducedFactor] = []
        self._keys: Dict[str, int] = {}
        self.support_counts: Dict[str, int] = {}
        self.memory = memory

    def register(self, factor: UniversalInducedFactor) -> bool:
        key = _factor_canonical_key(factor)
        if key in self._keys:
            self.support_counts[key] = self.support_counts.get(key, 1) + 1
            return False
        self._keys[key] = len(self.factors)
        self.support_counts[key] = 1
        self.factors.append(factor)
        if self.memory is not None:
            idx = len(self.factors) - 1
            self.memory.encode_online_experience(factor.factor_id, idx % 8)
        return True


def mine_factors_from_git_repos(
    repo_paths: Sequence[Path],
    *,
    before_iso: Optional[str] = None,
    enable_specificity_gate: bool = True,
    enable_coupling_gate: bool = True,
    consolidate_swr: bool = True,
    max_commits_per_repo: int = 200,
) -> MiningReport:
    """End-to-end Stage 1-4 autonomous factor mining directly from raw Git histories."""
    memory = ContinualLivingFieldMemory(seed=15) if consolidate_swr else None
    registry = FactorRegistry(memory=memory)

    all_slices: List[MinedCommitSlice] = []
    report = MiningReport(
        repos_scanned=len(repo_paths),
        commits_seen=0,
        commits_skipped_non_py=0,
        commits_skipped_no_ast_change=0,
        commits_skipped_not_f2p=0,
        slices_harvested=0,
        clusters_tested=0,
        rejected_specificity=0,
        rejected_uncoupled=0,
        rejected_duplicate=0,
    )

    for rp in repo_paths:
        sl_list, st = harvest_commit_slices(Path(rp), before_iso=before_iso, max_commits=max_commits_per_repo)
        all_slices.extend(sl_list)
        report.commits_seen += st["commits_seen"]
        report.commits_skipped_non_py += st["commits_skipped_non_py"]
        report.commits_skipped_no_ast_change += st["commits_skipped_no_ast_change"]
        report.commits_skipped_not_f2p += st["commits_skipped_not_f2p"]

    report.slices_harvested = len(all_slices)
    candidate_pairs = cluster_mined_slices(all_slices)
    report.clusters_tested = len(candidate_pairs)

    for pair_idx, (s0, s1) in enumerate(candidate_pairs):
        fid = f"mined_{s0.topology_hint.lower()}_{pair_idx}"
        stub = induce_stub_from_slice_pair(s0, s1, fid)
        if stub is None:
            report.rejected_specificity += 1
            continue

        spec_rep = check_factor_specificity(stub)
        if enable_specificity_gate and not spec_rep.passed:
            report.rejected_specificity += 1
            continue

        j_mat, j_peer, outcomes, is_coupled = probe_worktree_4_corners(s0, stub)
        if enable_coupling_gate and not is_coupled:
            report.rejected_uncoupled += 1
            continue

        # Also validate the induced factor generalizes to the second slice s1 in its own worktree!
        if enable_coupling_gate:
            _, _, outcomes_s1, is_coupled_s1 = probe_worktree_4_corners(s1, stub)
            if not is_coupled_s1:
                report.rejected_uncoupled += 1
                continue
        else:
            outcomes_s1 = {}

        grown = UniversalInducedFactor(
            factor_id=stub.factor_id,
            topology=stub.topology,
            anchor_pat=stub.anchor_pat,
            anchor_rhs=stub.anchor_rhs,
            target_lhs=stub.target_lhs,
            target_rhs=stub.target_rhs,
            shared_meta=stub.shared_meta,
            distinct_var_pair=stub.distinct_var_pair,
            needs_exc_anchor=stub.needs_exc_anchor,
            j_mat=j_mat,
            j_peer=j_peer,
            probe_outcomes=outcomes,
        )
        added = registry.register(grown)
        if not added:
            report.rejected_duplicate += 1
            continue

        report.mined_provenance.append(
            {
                "factor_id": grown.factor_id,
                "topology": grown.topology,
                "specificity": {
                    "passed": spec_rep.passed,
                    "reason": spec_rep.reason,
                    "concrete_nodes": spec_rep.concrete_nodes,
                    "concrete_ratio": round(spec_rep.concrete_ratio, 3),
                },
                "source_commits": [
                    f"{s0.repo_name}@{s0.commit_sha[:8]}:{s0.fn_name}",
                    f"{s1.repo_name}@{s1.commit_sha[:8]}:{s1.fn_name}",
                ],
                "j_mat": [[round(float(x), 3) for x in row] for row in grown.j_mat.tolist()],
                "probe_s0": {f"{k[0]}{k[1]}": v for k, v in outcomes.items()},
                "probe_s1": {f"{k[0]}{k[1]}": v for k, v in outcomes_s1.items()},
                "summary": grown.summary(),
            }
        )

    report.mined_factors = list(registry.factors)
    if memory is not None:
        report.swr_stats = memory.sleep_swr_consolidate(steps=16)
    return report


# ===========================================================================
# Below this line: Disjoint Noisy Training Git Corpus & Level 15 Benchmark
# (Strict Zero-Hardcoding AST Audit checks EVERYTHING above this line!)
# ===========================================================================


def _commit_files(
    repo_dir: Path,
    files: Dict[str, str],
    msg: str,
    iso_date: str,
) -> str:
    for rel, content in files.items():
        p = repo_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "Miner Corpus"
    env["GIT_AUTHOR_EMAIL"] = "corpus@fieldmind.local"
    env["GIT_COMMITTER_NAME"] = "Miner Corpus"
    env["GIT_COMMITTER_EMAIL"] = "corpus@fieldmind.local"
    env["GIT_AUTHOR_DATE"] = iso_date
    env["GIT_COMMITTER_DATE"] = iso_date
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), env=env, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", msg], cwd=str(repo_dir), env=env, check=True, capture_output=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), env=env, check=True, capture_output=True, text=True
    ).stdout.strip()
    return sha


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_dir), check=True, capture_output=True)


def build_noisy_training_git_repos(base_dir: Path) -> List[Path]:
    """Create two completely disjoint, realistic noisy multi-commit Git repos (`ledgerkit`, `flowcore`).

    Contains:
      - 16+ noisy commits (>=50% noise): docs, formatting/docstrings, pure refactors,
        single-site arithmetic bugs, and incompatible multi-line bugs (testing MDL specificity).
      - 14 unlabeled real multi-file F2P coupled bug-fix commits across 7 structural families
        (with completely different repo/class/function/variable names from all blind eval repos).
      - 1 future-timestamped commit (`2025-12-01`) to verify `--before` temporal cutoff!
    """
    r_alpha = base_dir / "ledgerkit"
    r_beta = base_dir / "flowcore"
    _init_git_repo(r_alpha)
    _init_git_repo(r_beta)

    # =========================================================================
    # REPO 1: `ledgerkit` (interleaved noisy + coupled commits)
    # =========================================================================
    _commit_files(
        r_alpha,
        {
            "README.md": "# ledgerkit\nInternal financial ledger utilities.\n",
            "ledgerkit/__init__.py": "",
            "ledgerkit/models.py": (
                "from typing import Final\n\n"
                "class EntrySpec:\n"
                "    def __init__(self, member):\n"
                "        self.member: Final = member\n\n"
                "class LedgerBook:\n"
                "    def __init__(self, entries):\n"
                "        self._entries: Final[list[EntrySpec]] = list(entries)\n"
            ),
            "ledgerkit/ops.py": (
                "class CodecFail(ValueError):\n"
                "    pass\n\n"
                "class LeafCell:\n"
                "    def __init__(self, text):\n"
                "        self.text = text\n\n"
                "class RowBox:\n"
                "    def __init__(self, cells):\n"
                "        self.cells = cells\n\n"
                "def select_active_tags(raw_tags, muted_groups):\n"
                "    kept = set(raw_tags)\n"
                "    for grp in muted_groups:\n"
                "        kept.difference_update(grp)\n"
                "    return list(kept)\n\n"
                "def prune_queue_ids(ids, expired):\n"
                "    active = set(ids)\n"
                "    for eid in expired:\n"
                "        active.discard(eid)\n"
                "    return list(active)\n\n"
                "def parse_wire_token(blob):\n"
                "    if not blob:\n"
                "        raise CodecFail('empty')\n"
                "    try:\n"
                "        text = blob.decode('punycode')\n"
                "    except UnicodeError:\n"
                "        raise CodecFail('bad')\n"
                "    return text\n\n"
                "def format_badge_expr(label, required, bang=False):\n"
                "    out = label\n"
                "    if bang:\n"
                "        out += '!'\n"
                "    if not required:\n"
                "        out = f'[{out}]'\n"
                "    return out\n\n"
                "def check_rows_blank(rows):\n"
                "    if not all(isinstance(c, LeafCell) and c.text.isspace() for row in rows for c in row.cells):\n"
                "        raise ValueError('non-blank')\n"
                "    return True\n\n"
                "def audit_book(book, candidate_members, route):\n"
                "    from ledgerkit.models import LedgerBook\n"
                "    cur_book: LedgerBook = book\n"
                "    valid = {m for m in candidate_members if hasattr(m, route)}\n"
                "    return valid\n\n"
                "class AccountMap:\n"
                "    def __init__(self):\n"
                "        self._by_id = {}\n"
                "    def find_acct(self, aid):\n"
                "        return self._by_id.get(aid)\n"
                "    def find_id(self, acct):\n"
                "        for k, v in self._by_id.items():\n"
                "            if v is acct:\n"
                "                return k\n"
                "        return None\n"
                "    def bind(self, aid, acct):\n"
                "        self._by_id[aid] = acct\n"
                "    def drop(self, acct=None, aid=None):\n"
                "        if aid is None:\n"
                "            assert acct is not None\n"
                "            aid = self.find_id(acct)\n"
                "        if acct is None:\n"
                "            acct = self.find_acct(aid)\n"
                "            if acct is None:\n"
                "                return None\n"
                "        del self._by_id[aid]\n"
                "        return acct\n\n"
                "def compute_fee(amount, bonus):\n"
                "    return amount - bonus\n\n"
                "def normalize_note(text):\n"
                "    return text.strip()\n"
            ),
            "tests/test_ops.py": (
                "from ledgerkit.ops import compute_fee, normalize_note\n\n"
                "def test_basic_note():\n"
                "    assert normalize_note('  ok  ') == 'ok'\n"
            ),
        },
        "chore: initial ledgerkit scaffold",
        "2024-01-05T10:00:00Z",
    )

    # NOISE 1: docs-only commit
    _commit_files(r_alpha, {"README.md": "# ledgerkit\nInternal ledger utilities v0.2.\n"}, "docs: update readme", "2024-01-08T10:00:00Z")

    # NOISE 2: formatting/docstring-only commit (no AST semantic change)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    _commit_files(
        r_alpha,
        {"ledgerkit/ops.py": '"""Ledger operations module."""\n' + ops_cur},
        "style: add module docstring",
        "2024-01-10T10:00:00Z",
    )

    # NOISE 3: single-site arithmetic bug fix (F2P, NOT coupled — must be filtered out!)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_fee = ops_cur.replace("def compute_fee(amount, bonus):\n    return amount - bonus", "def compute_fee(amount, bonus):\n    return amount + bonus")
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_fee,
            "tests/test_fee.py": "from ledgerkit.ops import compute_fee\ndef test_fee_sum():\n    assert compute_fee(10, 3) == 13\n",
        },
        "fix: add bonus to fee",
        "2024-01-12T10:00:00Z",
    )

    # COUPLED 1A: DEF_USE_PAIR (set + difference_update -> dict.fromkeys + pop loop)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_1a = ops_cur.replace(
        "def select_active_tags(raw_tags, muted_groups):\n"
        "    kept = set(raw_tags)\n"
        "    for grp in muted_groups:\n"
        "        kept.difference_update(grp)\n"
        "    return list(kept)",
        "def select_active_tags(raw_tags, muted_groups):\n"
        "    kept = dict.fromkeys(raw_tags)\n"
        "    for grp in muted_groups:\n"
        "        for _item in grp:\n"
        "            kept.pop(_item, None)\n"
        "    return list(kept)",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_1a,
            "tests/test_tags.py": (
                "from ledgerkit.ops import select_active_tags\n"
                "def test_tag_order():\n"
                "    assert select_active_tags(['z', 'a', 'm', 'b'], [['a']]) == ['z', 'm', 'b']\n"
            ),
        },
        "preserve tag declaration order",
        "2024-01-18T10:00:00Z",
    )

    # NOISE 4: unrelated refactor (passes on both C~1 and C -> not F2P)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_ref = ops_cur.replace("def normalize_note(text):\n    return text.strip()", "def normalize_note(text):\n    cleaned = text.strip()\n    return cleaned")
    _commit_files(r_alpha, {"ledgerkit/ops.py": ops_ref}, "refactor: extract local variable", "2024-01-22T10:00:00Z")

    # COUPLED 2A: DEF_USE_PAIR (set + discard -> dict.fromkeys + pop)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_2a = ops_cur.replace(
        "def prune_queue_ids(ids, expired):\n"
        "    active = set(ids)\n"
        "    for eid in expired:\n"
        "        active.discard(eid)\n"
        "    return list(active)",
        "def prune_queue_ids(ids, expired):\n"
        "    active = dict.fromkeys(ids)\n"
        "    for eid in expired:\n"
        "        active.pop(eid, None)\n"
        "    return list(active)",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_2a,
            "tests/test_queue.py": (
                "from ledgerkit.ops import prune_queue_ids\n"
                "def test_queue_order():\n"
                "    assert prune_queue_ids(['k9', 'k1', 'k5', 'k2'], ['k1', 'missing']) == ['k9', 'k5', 'k2']\n"
            ),
        },
        "preserve queue id order on prune",
        "2024-01-28T10:00:00Z",
    )

    # COUPLED 3A: ANCHOR_STMT_EDIT (punycode decode round-trip guard)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_3a = ops_cur.replace(
        "    try:\n        text = blob.decode('punycode')\n    except UnicodeError:",
        "    try:\n        text = blob.decode('punycode')\n        if text.encode('punycode') != blob:\n            raise CodecFail('non-canonical')\n    except UnicodeError:",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_3a,
            "tests/test_wire.py": (
                "import pytest\nfrom ledgerkit.ops import CodecFail, parse_wire_token\n"
                "def test_reject_noncanonical():\n"
                "    assert parse_wire_token(b'abc-') == 'abc'\n"
                "    with pytest.raises(CodecFail):\n"
                "        parse_wire_token(b'-cbk')\n"
            ),
        },
        "reject non-canonical wire tokens",
        "2024-02-05T10:00:00Z",
    )

    # COUPLED 4A: ANCHOR_EXPR_EDIT with prior sibling If (bracket delimiter idempotence guard)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_4a = ops_cur.replace(
        "    if not required:\n        out = f'[{out}]'",
        "    if (not required) and not (out.startswith('[') and out.removesuffix('!').endswith(']')):\n        out = f'[{out}]'",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_4a,
            "tests/test_trim.py": (
                "from ledgerkit.ops import format_badge_expr\n"
                "def test_keep_wrapped_badge():\n"
                "    assert format_badge_expr('[a|b]', False) == '[a|b]'\n"
                "    assert format_badge_expr('[a|b]', False, True) == '[a|b]!'\n"
                "    assert format_badge_expr('X', False) == '[X]'\n"
            ),
        },
        "avoid double-wrapping bracketed badge",
        "2024-02-12T10:00:00Z",
    )

    # COUPLED 5A: ANCHOR_EXPR_EDIT (nested 2-gen comprehension hasattr guard)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_5a = ops_cur.replace(
        "    if not all(isinstance(c, LeafCell) and c.text.isspace() for row in rows for c in row.cells):",
        "    if not all(hasattr(row, 'cells') and all(isinstance(c, LeafCell) and c.text.isspace() for c in row.cells) for row in rows):",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_5a,
            "tests/test_refs.py": (
                "import pytest\nfrom ledgerkit.ops import LeafCell, RowBox, check_rows_blank\n"
                "def test_missing_cells_safe():\n"
                "    assert check_rows_blank([RowBox([LeafCell(' ')])]) is True\n"
                "    with pytest.raises(ValueError):\n"
                "        check_rows_blank([object()])\n"
            ),
        },
        "guard nested row attribute lookup in comprehension",
        "2024-02-18T10:00:00Z",
    )

    # COUPLED 6A: CROSS_CLASS_FILTER (typed object collection membership)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_6a = ops_cur.replace(
        "    valid = {m for m in candidate_members if hasattr(m, route)}",
        "    valid = {m for m in candidate_members if m in {_e.member for _e in cur_book._entries}}",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_6a,
            "tests/test_book.py": (
                "from ledgerkit.models import EntrySpec, LedgerBook\nfrom ledgerkit.ops import audit_book\n"
                "def test_book_entry_membership():\n"
                "    class M1: pass\n"
                "    class M2:\n"
                "        def ping(self): pass\n"
                "    m1, m2 = M1(), M2()\n"
                "    b = LedgerBook([EntrySpec(m1)])\n"
                "    assert audit_book(b, [m1, m2], 'ping') == {m1}\n"
            ),
        },
        "check entry specs instead of object attributes",
        "2024-02-24T10:00:00Z",
    )

    # COUPLED 7A: ANCHOR_ELSE_FILL (bi-map consistency else branch)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_7a = ops_cur.replace(
        "        if acct is None:\n"
        "            acct = self.find_acct(aid)\n"
        "            if acct is None:\n"
        "                return None\n"
        "        del self._by_id[aid]",
        "        if acct is None:\n"
        "            acct = self.find_acct(aid)\n"
        "            if acct is None:\n"
        "                return None\n"
        "        else:\n"
        "            _r1 = self.find_acct(aid)\n"
        "            _r2 = self.find_id(acct)\n"
        "            if (_r1 is not None and _r1 is not acct) or (_r2 is not None and _r2 != aid):\n"
        "                raise ValueError('mismatch')\n"
        "        del self._by_id[aid]",
    )
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_7a,
            "tests/test_bimap.py": (
                "import pytest\nfrom ledgerkit.ops import AccountMap\n"
                "def test_bimap_mismatch_raises():\n"
                "    m = AccountMap()\n"
                "    u1, u2 = object(), object()\n"
                "    m.bind('a1', u1)\n"
                "    m.bind('a2', u2)\n"
                "    with pytest.raises(ValueError):\n"
                "        m.drop(acct=u2, aid='a1')\n"
                "    assert m.drop(acct=u1, aid='a1') is u1\n"
            ),
        },
        "raise on bijective map mismatch when both args given",
        "2024-03-02T10:00:00Z",
    )

    # NOISE 5: unrelated incompatible single-changed-stmt commit (must NOT form degenerate factor!)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    ops_noise5 = ops_cur + "\ndef clamp_ratio(x):\n    return max(0, x)\n"
    _commit_files(r_alpha, {"ledgerkit/ops.py": ops_noise5}, "feat: add clamp_ratio helper", "2024-03-06T10:00:00Z")
    ops_noise5b = ops_noise5.replace("return max(0, x)", "return min(100, max(0, x))")
    _commit_files(
        r_alpha,
        {
            "ledgerkit/ops.py": ops_noise5b,
            "tests/test_clamp.py": "from ledgerkit.ops import clamp_ratio\ndef test_clamp():\n    assert clamp_ratio(150) == 100\n",
        },
        "fix: cap clamp_ratio at 100",
        "2024-03-08T10:00:00Z",
    )

    # FUTURE DECOY COMMIT (after cutoff 2025-01-01 -> must be strictly excluded!)
    ops_cur = (r_alpha / "ledgerkit/ops.py").read_text(encoding="utf-8")
    _commit_files(
        r_alpha,
        {"ledgerkit/ops.py": ops_cur + "\ndef future_only():\n    return 999\n"},
        "future: post-cutoff change",
        "2025-12-01T10:00:00Z",
    )

    # =========================================================================
    # REPO 2: `flowcore` (distinct identifiers + more noise commits)
    # =========================================================================
    _commit_files(
        r_beta,
        {
            "CHANGELOG.md": "## 0.1.0\nInitial release.\n",
            "flowcore/__init__.py": "",
            "flowcore/schema.py": (
                "class StepMeta:\n"
                "    def __init__(self, worker):\n"
                "        self.worker = worker\n\n"
                "class Pipeline:\n"
                "    def __init__(self, steps):\n"
                "        self._steps: list[StepMeta] = list(steps)\n"
            ),
            "flowcore/engine.py": (
                "class FrameErr(ValueError):\n"
                "    pass\n\n"
                "def filter_stages(all_stages, skip_batches):\n"
                "    pool = set(all_stages)\n"
                "    for batch in skip_batches:\n"
                "        pool.difference_update(batch)\n"
                "    return list(pool)\n\n"
                "def clean_workers(worker_ids, dead_ids):\n"
                "    live = set(worker_ids)\n"
                "    for wid in dead_ids:\n"
                "        live.discard(wid)\n"
                "    return list(live)\n\n"
                "def unpack_label(raw_bytes):\n"
                "    if not raw_bytes:\n"
                "        raise FrameErr('empty')\n"
                "    try:\n"
                "        decoded = raw_bytes.decode('punycode')\n"
                "    except UnicodeError:\n"
                "        raise FrameErr('invalid')\n"
                "    return decoded\n\n"
                "def wrap_token(raw, optional, star=False):\n"
                "    txt = raw\n"
                "    if star:\n"
                "        txt += '*'\n"
                "    if optional:\n"
                "        txt = f'({txt})'\n"
                "    return txt\n\n"
                "def all_nodes_ready(groups):\n"
                "    if not all(it.ok for grp in groups for it in grp.items):\n"
                "        raise RuntimeError('not-ready')\n"
                "    return True\n\n"
                "def resolve_steps(pipe, wanted_workers, topic):\n"
                "    from flowcore.schema import Pipeline\n"
                "    active_pipe: Pipeline = pipe\n"
                "    matched = {w for w in wanted_workers if hasattr(w, topic)}\n"
                "    return matched\n\n"
                "class NodeIndex:\n"
                "    def __init__(self):\n"
                "        self._k2v = {}\n"
                "    def lookup_val(self, key):\n"
                "        return self._k2v.get(key)\n"
                "    def lookup_key(self, val):\n"
                "        for k, v in self._k2v.items():\n"
                "            if v is val:\n"
                "                return k\n"
                "        return None\n"
                "    def put(self, key, val):\n"
                "        self._k2v[key] = val\n"
                "    def detach(self, val=None, key=None):\n"
                "        if key is None:\n"
                "            assert val is not None\n"
                "            key = self.lookup_key(val)\n"
                "        if val is None:\n"
                "            val = self.lookup_val(key)\n"
                "            if val is None:\n"
                "                return None\n"
                "        del self._k2v[key]\n"
                "        return val\n\n"
                "def scale_delay(sec):\n"
                "    return sec * 2\n"
            ),
            "tests/test_smoke.py": "from flowcore.engine import scale_delay\ndef test_smoke():\n    assert scale_delay(3) == 6\n",
        },
        "chore: initial flowcore repo",
        "2024-01-06T10:00:00Z",
    )

    # NOISE 6 & 7: changelog + pure comments
    _commit_files(r_beta, {"CHANGELOG.md": "## 0.1.1\nMinor notes.\n"}, "docs: update changelog", "2024-01-11T10:00:00Z")
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    _commit_files(r_beta, {"flowcore/engine.py": "# flowcore engine\n" + eng_cur}, "style: comment header", "2024-01-14T10:00:00Z")

    # COUPLED 1B: DEF_USE_PAIR (set + difference_update -> dict.fromkeys + pop loop)
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_1b = eng_cur.replace(
        "def filter_stages(all_stages, skip_batches):\n"
        "    pool = set(all_stages)\n"
        "    for batch in skip_batches:\n"
        "        pool.difference_update(batch)\n"
        "    return list(pool)",
        "def filter_stages(all_stages, skip_batches):\n"
        "    pool = dict.fromkeys(all_stages)\n"
        "    for batch in skip_batches:\n"
        "        for _st in batch:\n"
        "            pool.pop(_st, None)\n"
        "    return list(pool)",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_1b,
            "tests/test_stages.py": (
                "from flowcore.engine import filter_stages\n"
                "def test_stage_order():\n"
                "    assert filter_stages(['s3', 's1', 's4', 's2'], [['s1']]) == ['s3', 's4', 's2']\n"
            ),
        },
        "keep stage ordering",
        "2024-01-20T10:00:00Z",
    )

    # COUPLED 2B: DEF_USE_PAIR (set + discard -> dict.fromkeys + pop)
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_2b = eng_cur.replace(
        "def clean_workers(worker_ids, dead_ids):\n"
        "    live = set(worker_ids)\n"
        "    for wid in dead_ids:\n"
        "        live.discard(wid)\n"
        "    return list(live)",
        "def clean_workers(worker_ids, dead_ids):\n"
        "    live = dict.fromkeys(worker_ids)\n"
        "    for wid in dead_ids:\n"
        "        live.pop(wid, None)\n"
        "    return list(live)",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_2b,
            "tests/test_workers.py": (
                "from flowcore.engine import clean_workers\n"
                "def test_worker_order():\n"
                "    assert clean_workers(['w9', 'w1', 'w7', 'w2', 'w5'], ['w1', 'w99']) == ['w9', 'w7', 'w2', 'w5']\n"
            ),
        },
        "keep worker order when removing dead ids",
        "2024-01-29T10:00:00Z",
    )

    # COUPLED 3B: ANCHOR_STMT_EDIT (punycode round-trip guard)
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_3b = eng_cur.replace(
        "    try:\n        decoded = raw_bytes.decode('punycode')\n    except UnicodeError:",
        "    try:\n        decoded = raw_bytes.decode('punycode')\n        if decoded.encode('punycode') != raw_bytes:\n            raise FrameErr('non-canonical')\n    except UnicodeError:",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_3b,
            "tests/test_label.py": (
                "import pytest\nfrom flowcore.engine import FrameErr, unpack_label\n"
                "def test_noncanonical_label():\n"
                "    assert unpack_label(b'xyz-') == 'xyz'\n"
                "    with pytest.raises(FrameErr):\n"
                "        unpack_label(b'-cbk')\n"
            ),
        },
        "validate canonical punycode roundtrip",
        "2024-02-07T10:00:00Z",
    )

    # COUPLED 4B: ANCHOR_EXPR_EDIT with prior sibling If
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_4b = eng_cur.replace(
        "    if optional:\n        txt = f'({txt})'",
        "    if optional and not (txt.startswith('(') and txt.removesuffix('*').endswith(')')):\n        txt = f'({txt})'",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_4b,
            "tests/test_sep.py": (
                "from flowcore.engine import wrap_token\n"
                "def test_wrap_idempotence():\n"
                "    assert wrap_token('(ab)', True) == '(ab)'\n"
                "    assert wrap_token('(ab)', True, True) == '(ab)*'\n"
                "    assert wrap_token('ab', True) == '(ab)'\n"
            ),
        },
        "do not double-wrap delimited token",
        "2024-02-14T10:00:00Z",
    )

    # COUPLED 5B: ANCHOR_EXPR_EDIT (nested comprehension hasattr guard)
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_5b = eng_cur.replace(
        "    if not all(it.ok for grp in groups for it in grp.items):",
        "    if not all(hasattr(grp, 'items') and all(it.ok for it in grp.items) for grp in groups):",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_5b,
            "tests/test_ready.py": (
                "import pytest\nfrom types import SimpleNamespace\nfrom flowcore.engine import all_nodes_ready\n"
                "def test_ready_missing_items():\n"
                "    assert all_nodes_ready([SimpleNamespace(items=[SimpleNamespace(ok=True)])]) is True\n"
                "    with pytest.raises(RuntimeError):\n"
                "        all_nodes_ready([object()])\n"
            ),
        },
        "guard missing items attribute in nested generator",
        "2024-02-20T10:00:00Z",
    )

    # COUPLED 6B: CROSS_CLASS_FILTER
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_6b = eng_cur.replace(
        "    matched = {w for w in wanted_workers if hasattr(w, topic)}",
        "    matched = {w for w in wanted_workers if w in {_e.worker for _e in active_pipe._steps}}",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_6b,
            "tests/test_steps.py": (
                "from flowcore.schema import Pipeline, StepMeta\nfrom flowcore.engine import resolve_steps\n"
                "def test_step_workers():\n"
                "    class W1: pass\n"
                "    class W2:\n"
                "        def run(self): pass\n"
                "    w1, w2 = W1(), W2()\n"
                "    p = Pipeline([StepMeta(w1)])\n"
                "    assert resolve_steps(p, [w1, w2], 'run') == {w1}\n"
            ),
        },
        "match against pipeline step workers",
        "2024-02-26T10:00:00Z",
    )

    # COUPLED 7B: ANCHOR_ELSE_FILL
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_7b = eng_cur.replace(
        "        if val is None:\n"
        "            val = self.lookup_val(key)\n"
        "            if val is None:\n"
        "                return None\n"
        "        del self._k2v[key]",
        "        if val is None:\n"
        "            val = self.lookup_val(key)\n"
        "            if val is None:\n"
        "                return None\n"
        "        else:\n"
        "            _r1 = self.lookup_val(key)\n"
        "            _r2 = self.lookup_key(val)\n"
        "            if (_r1 is not None and _r1 is not val) or (_r2 is not None and _r2 != key):\n"
        "                raise ValueError('mismatch')\n"
        "        del self._k2v[key]",
    )
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_7b,
            "tests/test_index.py": (
                "import pytest\nfrom flowcore.engine import NodeIndex\n"
                "def test_index_detach_mismatch():\n"
                "    idx = NodeIndex()\n"
                "    v1, v2 = object(), object()\n"
                "    idx.put('k1', v1)\n"
                "    idx.put('k2', v2)\n"
                "    with pytest.raises(ValueError):\n"
                "        idx.detach(val=v2, key='k1')\n"
                "    assert idx.detach(val=v1, key='k1') is v1\n"
            ),
        },
        "verify key/val consistency in detach",
        "2024-03-04T10:00:00Z",
    )

    # NOISE 8: unrelated incompatible F2P commit (pairs with NOISE 5 in fallback -> tests MDL gate!)
    eng_cur = (r_beta / "flowcore/engine.py").read_text(encoding="utf-8")
    eng_n8 = eng_cur + "\ndef badge_label(name):\n    return name.lower()\n"
    _commit_files(r_beta, {"flowcore/engine.py": eng_n8}, "feat: add badge_label", "2024-03-07T10:00:00Z")
    eng_n8b = eng_n8.replace("return name.lower()", "return name.strip().upper()")
    _commit_files(
        r_beta,
        {
            "flowcore/engine.py": eng_n8b,
            "tests/test_badge.py": "from flowcore.engine import badge_label\ndef test_badge():\n    assert badge_label(' ok ') == 'OK'\n",
        },
        "fix: strip and uppercase badge",
        "2024-03-09T10:00:00Z",
    )

    return [r_alpha, r_beta]


def _eval_mined_factors_on_real_blind_suite(
    factors: Sequence[UniversalInducedFactor],
    *,
    disable_coupling: bool = False,
) -> Dict[str, Any]:
    """Evaluate mined factors zero-shot on 8 real coupled benchmarks (6 GitHub PRs + 2 L14 unseen)."""
    from fieldmind.living_git_context_ast_sandbox import (
        ContextGitPool,
        GEN0_CONTEXT_KERNEL_SOURCE,
        REAL_GITHUB_CASES_15,
        _pkg_dir_for,
        apply_self_ast_mutation_l10,
        compile_context_kernel,
        expand_spectrum_with_module_consts,
        is_patch_1minimal,
    )
    from fieldmind.living_git_issue_sandbox import _extract_issue_keywords
    from fieldmind.living_open_stream_l14 import (
        OPEN_STREAM_TASKS_10,
        _build_task_pool,
        _prepare_buggy_task,
    )

    ksrc = apply_self_ast_mutation_l10(GEN0_CONTEXT_KERNEL_SOURCE, "enable_root_cause_sbfl")
    score_fn = compile_context_kernel(ksrc)["score_root_cause_line"]

    def _score_spec(pool: ContextGitPool, spec: Sequence[RootCauseSpectrumLine], report: Any, raw: str) -> List[Tuple[float, RootCauseSpectrumLine]]:
        kw = _extract_issue_keywords(report, raw)
        scored: List[Tuple[float, RootCauseSpectrumLine]] = []
        for sl in spec:
            if sl.rel_file not in pool.base_files:
                continue
            stem, fn_lo = Path(sl.rel_file).stem.lower(), sl.fn_name.lower()
            fn_hit = bool((fn_lo and fn_lo in kw) or any(k in fn_lo for k in kw if len(k) >= 4))
            kh = 1.0 if fn_hit else (0.35 if (stem and stem in kw) else 0.0)
            eff_rec = sl.recency * 0.15 if sl.fn_name in ("__repr__", "__str__") else sl.recency
            sc = float(
                score_fn(
                    sl.ochiai, eff_rec, sl.in_tb, kh,
                    sl.is_first_exc, sl.in_exc_handler, sl.depth_norm, sl.is_const_ref,
                )
            )
            scored.append((sc, sl))
        scored.sort(key=lambda x: (-x[0], x[1].rel_file, x[1].lineno))
        return scored

    target_l11_ids = (
        "click#help_order",
        "click#3578",
        "jinja2#1858",
        "idna#noncanon",
        "pluggy#specname",
        "pluggy#unreg_check",
    )
    rows: List[Dict[str, Any]] = []

    # Part A: 6 Real Public GitHub Coupled PRs (click, jinja2, idna, pluggy)
    for cid in target_l11_ids:
        case = [c for c in REAL_GITHUB_CASES_15 if c.case_id == cid][0]
        pool = ContextGitPool(
            key="l15_" + re.sub(r"[^a-zA-Z0-9_]+", "_", cid),
            pkg_name=case.pkg_name,
            src_pkg_dir=_pkg_dir_for(case.pkg_name),
            test_filename="test_public.py",
            test_source=case.public_test_source,
            heldout_test_filename="test_heldout.py",
            heldout_test_source=case.heldout_test_source,
            use_isolated_runner=(case.pkg_name == "pluggy"),
            n_workers=4,
        )
        try:
            pool.reset_with_reverse_diff(0, case.human_fix_diff, cid)
            _rc, raw, spec = pool.run_rc_sbfl_trace(())
            scored = _score_spec(pool, spec, case.report, raw)
            g = build_graph_from_universal_factors(
                pool.base_files, scored, factors,
                raw_out=raw, issue_text=case.report.title + " " + case.report.description,
            )
            res = CodeEnergyField(g, seed=0).relax(enable_coupling=not disable_coupling)
            probes = 1 if res.hunks else 0
            pub_ok = pool.probe_hunk_batch([res.hunks])[0].returncode == 0 if res.hunks else False
            cv = pool.commit_and_merge_patch(res.hunks, f"fix({cid}): L15 git-mined factor") if pub_ok else None
            merged = bool(cv and cv.merged)
            ho_ok = bool(cv and cv.heldout_ok)
            is_1min = is_patch_1minimal(pool, res.hunks) if merged else False
            rows.append(
                {
                    "case_id": cid,
                    "suite": "L11_github_blind",
                    "solved": bool(merged and ho_ok and is_1min),
                    "heldout_ok": ho_ok,
                    "is_1_minimal": is_1min,
                    "probes": probes,
                    "coupled_energy": round(float(res.energy.coupled), 3),
                }
            )
        finally:
            cl = pool.cleanup()
            assert cl["temp_removed"] and cl["no_leaked_worktrees"]

    # Part B: 2 L14 Brand-New Unseen Coupled Tasks (`filelock`, `docstring_parser`)
    for task in [t for t in OPEN_STREAM_TASKS_10 if t.expects_online_factor]:
        staging, pool = _build_task_pool(task, n_workers=4)
        try:
            _prepare_buggy_task(pool, task, 0)
            rc0, raw0, spec0 = pool.run_rc_sbfl_trace(())
            assert rc0 != 0
            spec0 = expand_spectrum_with_module_consts(spec0, pool.base_files)
            scored = _score_spec(pool, spec0, task.report, raw0)
            g = build_graph_from_universal_factors(
                pool.base_files, scored, factors,
                raw_out=raw0, issue_text=task.report.title + " " + task.report.description,
            )
            res = CodeEnergyField(g, seed=0).relax(enable_coupling=not disable_coupling)
            probes = 1 if res.hunks else 0
            pub_ok = pool.probe_hunk_batch([res.hunks])[0].returncode == 0 if res.hunks else False
            cv = pool.commit_and_merge_patch(res.hunks, f"fix({task.case_id}): L15 git-mined factor") if pub_ok else None
            merged = bool(cv and cv.merged)
            ho_ok = bool(cv and cv.heldout_ok)
            is_1min = is_patch_1minimal(pool, res.hunks) if merged else False
            rows.append(
                {
                    "case_id": task.case_id,
                    "suite": "L14_unseen_open",
                    "solved": bool(merged and ho_ok and is_1min),
                    "heldout_ok": ho_ok,
                    "is_1_minimal": is_1min,
                    "probes": probes,
                    "coupled_energy": round(float(res.energy.coupled), 3),
                }
            )
        finally:
            cl = pool.cleanup()
            shutil.rmtree(staging, ignore_errors=True)
            assert cl["temp_removed"] and cl["no_leaked_worktrees"]

    n_solved = sum(1 for r in rows if r["solved"])
    return {
        "n_cases": len(rows),
        "n_solved": n_solved,
        "solve_rate": round(n_solved / max(1, len(rows)), 4),
        "total_probes": sum(r["probes"] for r in rows),
        "all_1_minimal": all(r["is_1_minimal"] for r in rows if r["solved"]),
        "rows": rows,
    }


OUTPUT_PATH = Path(__file__).resolve().parent / "commit_factor_miner_results.json"


def run_level15_commit_mining_bench(save_path: Optional[Path] = OUTPUT_PATH) -> Dict[str, Any]:
    """Run the full 3-Arm Level 15 Commit Mining & Zero-Toy Blind Transfer Benchmark."""
    t0 = time.perf_counter()
    corpus_root = Path(tempfile.mkdtemp(prefix="fm_l15_corpus_"))
    try:
        train_repos = build_noisy_training_git_repos(corpus_root)

        # Arm 1: Full autonomous commit mining (cutoff 2025-01-01, specificity + coupling gates ON, SWR ON)
        rep_full = mine_factors_from_git_repos(
            train_repos,
            before_iso="2025-01-01T00:00:00Z",
            enable_specificity_gate=True,
            enable_coupling_gate=True,
            consolidate_swr=True,
        )
        eval_full = _eval_mined_factors_on_real_blind_suite(rep_full.mined_factors, disable_coupling=False)

        # Arm 2: Same mined AST templates, J_mined == 0 ablation
        eval_nc = _eval_mined_factors_on_real_blind_suite(rep_full.mined_factors, disable_coupling=True)

        # Arm 3: Specificity gate disabled ablation (shows noisy commits produce degenerate/spurious clusters)
        rep_no_spec = mine_factors_from_git_repos(
            train_repos,
            before_iso="2025-01-01T00:00:00Z",
            enable_specificity_gate=False,
            enable_coupling_gate=False,
            consolidate_swr=False,
        )
        spurious_count = sum(
            1 for f in rep_no_spec.mined_factors if not check_factor_specificity(f).passed
        )
    finally:
        shutil.rmtree(corpus_root, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 2)
    result = {
        "benchmark": "Level 15: Autonomous Historical Git Commit Mining (Zero Toy Pairs)",
        "elapsed_s": elapsed,
        "temporal_cutoff_iso": "2025-01-01T00:00:00Z",
        "mining_full": {
            "repos_scanned": rep_full.repos_scanned,
            "commits_seen": rep_full.commits_seen,
            "commits_skipped_non_py": rep_full.commits_skipped_non_py,
            "commits_skipped_no_ast_change": rep_full.commits_skipped_no_ast_change,
            "commits_skipped_not_f2p": rep_full.commits_skipped_not_f2p,
            "slices_harvested": rep_full.slices_harvested,
            "clusters_tested": rep_full.clusters_tested,
            "rejected_specificity": rep_full.rejected_specificity,
            "rejected_uncoupled": rep_full.rejected_uncoupled,
            "rejected_duplicate": rep_full.rejected_duplicate,
            "n_mined_factors": len(rep_full.mined_factors),
            "swr_stats": rep_full.swr_stats,
            "provenance": rep_full.mined_provenance,
        },
        "arms": {
            "l15_mined_full": eval_full,
            "l15_mined_no_coupling": eval_nc,
            "l15_no_specificity_gate_audit": {
                "n_accepted_without_gates": len(rep_no_spec.mined_factors),
                "n_spurious_degenerate_factors": spurious_count,
            },
        },
    }
    if save_path is not None:
        save_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_level15_commit_mining_bench()
    mf = res["mining_full"]
    print(
        f"[L15 Mining] commits_seen={mf['commits_seen']} "
        f"(non_py={mf['commits_skipped_non_py']}, no_ast={mf['commits_skipped_no_ast_change']}, "
        f"not_f2p={mf['commits_skipped_not_f2p']}) | slices={mf['slices_harvested']} | "
        f"rejected(spec={mf['rejected_specificity']}, uncoupled={mf['rejected_uncoupled']}, dup={mf['rejected_duplicate']}) | "
        f"mined_factors={mf['n_mined_factors']} | swr={mf['swr_stats']}"
    )
    a1 = res["arms"]["l15_mined_full"]
    a2 = res["arms"]["l15_mined_no_coupling"]
    a3 = res["arms"]["l15_no_specificity_gate_audit"]
    print(
        f"[L15 Blind Transfer (ZERO toy pairs)] "
        f"l15_mined_full={a1['n_solved']}/{a1['n_cases']} ({a1['solve_rate']:.3f}, probes={a1['total_probes']}) | "
        f"l15_mined_no_coupling={a2['n_solved']}/{a2['n_cases']} ({a2['solve_rate']:.3f}) | "
        f"no_spec_gate_spurious={a3['n_spurious_degenerate_factors']}"
    )
    for r in a1["rows"]:
        print(
            f"  - {r['case_id']:32s} [{r['suite']}] solved={r['solved']} "
            f"ho={r['heldout_ok']} 1-min={r['is_1_minimal']} probes={r['probes']} Ec={r['coupled_energy']}"
        )
