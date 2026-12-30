"""Level 5.5: Zero-oracle AST pre-screening + parallel `git worktree` branch pool.

Dramatically accelerates multi-file real Git OSS sandboxes without modifying any existing module:
1. **3-layer zero-oracle AST pre-screener** (operating solely on repo source + raw `pytest` failure text):
   - Layer A: Type-annotation-stripped AST diff (`is_runtime_ast_change`), dropping dead annotation-only edits.
   - Layer B: Direct failure-anchor extraction (`direct_anchor_sites`) from traceback frames and failing lines.
   - Layer C: Uncommitted cascading failure-shift beam (`shifted_d1`, `shifted_d2`) boosting multi-file partners
     that advance a failing traceback without ever committing intermediate non-passing probes.
2. **Parallel `git worktree` branch pool (`GitWorktreeBranchPool`)**:
   - Keeps `K` persistent isolated `git worktree` checkouts (`pool-wt-0..K-1`) attached to `main`.
   - Runs `git diff` + OS read-only `pytest` lock-free in parallel across up to `K` candidates per step.
   - On the main thread, creates `cand-<seq>` in the winning worktree, commits, fast-forward merges into
     `main`, deletes `cand-<seq>`, and resets all `K` worktrees to `main` (reverting all losing worktrees).
   - Verifies clean working tree, zero leaked branches (`["main"]`), and zero leaked worktrees (`1`).

Strictly ZERO edits to existing modules, ZERO oracle, ZERO LLM, ZERO backprop, ZERO PyTorch autograd,
ZERO `PROBE_BITS`, ZERO network calls, and ZERO leaked temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_worktree_pool
"""

from __future__ import annotations

import ast
import concurrent.futures
import difflib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
from fieldmind.living_git_3file_sandbox import (
    DIFF_FILE_RE,
    GIT_3FILE_SPECS,
    ImmutableGit3FileGate,
    MetaRSILivingControllerL5,
    N_SINGLE_EDITS,
    SELF_MUTATION_NAMES_L5,
    _decode_token,
    _run_git_3file_session,
    _slot_rel_file,
    apply_self_ast_mutation_l5,
    make_gen5_2file_kernel_source,
    make_gen6_3file_kernel_source,
)
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_oss_pytest_sandbox import (
    apply_oss_ast_program,
    extract_pytest_failure_blocks,
)
from fieldmind.living_qd_rsi_sandbox import (
    CROSSOVER_FN_NAMES,
    canonical_ast_hash,
    crossover_kernel_asts,
)
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    PROJECT_ROOT,
    audit_kernel_ast,
    smoke_test_kernel,
)

OUTPUT = Path(__file__).with_name("living_git_worktree_pool_results.json")
GENERIC_METHODS: Set[str] = {"encode", "decode", "get", "filter", "split", "strip", "format"}
_RUNTIME_TOK_CACHE: Dict[Tuple[str, str, int, str], Tuple[bool, bool]] = {}
_CALL_LOCS_FILE_CACHE: Dict[Tuple[str, str], Dict[Tuple[str, str], List[Tuple[int, str]]]] = {}


def strip_type_annotations(tree: ast.AST) -> ast.AST:
    """Erase type annotations in place so annotation-only AST edits compare equal."""
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            node.annotation = None
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
        elif isinstance(node, ast.AnnAssign):
            node.annotation = ast.Constant(value=None)
    return tree


def is_runtime_ast_change(old_src: str, new_src: str) -> bool:
    """Return True iff `old_src` and `new_src` differ outside type annotations."""
    if old_src == new_src:
        return False
    t0 = strip_type_annotations(ast.parse(old_src))
    t1 = strip_type_annotations(ast.parse(new_src))
    return ast.dump(t0, include_attributes=False) != ast.dump(t1, include_attributes=False)


def extract_error_signature(err: str) -> str:
    """Normalize a raw `pytest` failure block into a compact stage signature."""
    lines = [
        ln.strip()
        for ln in err.splitlines()
        if ln.strip().startswith(("E ", ">")) or ": in " in ln
    ]
    return "\n".join(lines)


def traceback_mentioned_files(err: str) -> Set[str]:
    """Extract basenames of `.py` files referenced with line numbers in a traceback."""
    return set(re.findall(r"([A-Za-z0-9_]+\.py):", err))


def direct_anchor_sites(err: str, project_key: str) -> List[int]:
    """Zero-oracle direct failure anchor extraction from raw `pytest --tb=short` output."""
    spec = GIT_3FILE_SPECS[project_key]
    in_funcs = set(re.findall(r":\d+: in ([A-Za-z_][A-Za-z0-9_]*)", err))
    mentioned_files = traceback_mentioned_files(err)
    code_lines = [
        ln
        for ln in err.splitlines()
        if not ln.strip().startswith(("def test_", "___", "FAILED", "==="))
    ]
    code_txt = "\n".join(code_lines)
    called_in_err = set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", code_txt))
    attrs_in_err = set(re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)\b", code_txt))

    anchors: List[int] = []
    for idx, site in enumerate(spec.sites):
        qn = site.fn_qualname
        if "." in qn:
            cls, meth = qn.split(".", 1)
            if site.rel_file in mentioned_files and meth in in_funcs:
                anchors.append(idx)
            elif meth == "__init__" and cls in called_in_err:
                anchors.append(idx)
            elif meth in GENERIC_METHODS:
                if (cls in called_in_err or site.rel_file in mentioned_files) and (
                    meth in called_in_err or meth in attrs_in_err or meth in in_funcs
                ):
                    anchors.append(idx)
            elif meth in called_in_err or meth in attrs_in_err or meth in in_funcs:
                anchors.append(idx)
        else:
            if qn in in_funcs or qn in called_in_err:
                anchors.append(idx)
    return anchors


def build_call_locations(pkg_dir: Path) -> Dict[Tuple[str, str], List[Tuple[int, str]]]:
    """Static AST map `(rel_file, fn_name) -> [(lineno, called_or_attr_name), ...]` (content-hash cached)."""
    locs: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
    for p in pkg_dir.glob("*.py"):
        src = p.read_text(encoding="utf-8")
        ckey = (p.name, hashlib.sha256(src.encode("utf-8")).hexdigest())
        cached = _CALL_LOCS_FILE_CACHE.get(ckey)
        if cached is not None:
            locs.update(cached)
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            _CALL_LOCS_FILE_CACHE[ckey] = {}
            continue

        def _collect(fn_node: ast.AST) -> List[Tuple[int, str]]:
            out: List[Tuple[int, str]] = []
            base_ln = int(getattr(fn_node, "lineno", 0))
            for sub in ast.walk(fn_node):
                ln = int(getattr(sub, "lineno", base_ln))
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        out.append((ln, sub.func.id))
                    elif isinstance(sub.func, ast.Attribute):
                        out.append((ln, sub.func.attr))
                elif isinstance(sub, ast.Attribute):
                    out.append((ln, sub.attr))
            return out

        file_locs: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                file_locs[(p.name, node.name)] = _collect(node)
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, ast.FunctionDef):
                        file_locs[(p.name, sub.name)] = _collect(sub)
        _CALL_LOCS_FILE_CACHE[ckey] = file_locs
        locs.update(file_locs)
    return locs


def bottom_frame_target_sites(
    err: str,
    project_key: str,
    call_locs: Dict[Tuple[str, str], List[Tuple[int, str]]],
) -> Tuple[Set[int], Set[int]]:
    """Find repo sites referenced in the bottom-most repo traceback frame (`lineno <= fail_ln`)."""
    spec = GIT_3FILE_SPECS[project_key]
    frames = re.findall(r"([A-Za-z0-9_]+\.py):(\d+): in ([A-Za-z_][A-Za-z0-9_]*)", err)
    repo_frames = [(f, int(ln), fn) for f, ln, fn in frames if not f.startswith("test_")]
    if not repo_frames:
        return set(), set()
    bf_file, bf_line, bf_fn = repo_frames[-1]
    entries = call_locs.get((bf_file, bf_fn), [])
    before_names = {nm for ln, nm in entries if ln <= bf_line}
    all_names = {nm for _, nm in entries}
    tight: Set[int] = set()
    broad: Set[int] = set()
    for idx, site in enumerate(spec.sites):
        short = site.fn_qualname.split(".")[-1]
        if short in GENERIC_METHODS or short == "__init__":
            continue
        if short in before_names:
            tight.add(idx)
        elif short in all_names:
            broad.add(idx)
    return tight, broad


def build_prescreened_candidates(
    project_key: str,
    valid_runtime_toks: Sequence[int],
    max_files: int,
    n_vocab: int,
) -> Tuple[List[Tuple[int, ...]], int, int]:
    """Build 1-, 2-, and 3-distinct-file candidate tuples from runtime-AST-valid tokens."""
    d1: List[Tuple[int, ...]] = [(t,) for t in range(n_vocab)]
    tok_meta = [
        (tk, _decode_token(tk)[0], _slot_rel_file(project_key, _decode_token(tk)[0]))
        for tk in valid_runtime_toks
    ]
    d2: List[Tuple[int, ...]] = []
    if max_files >= 2:
        for (tk0, s0, rf0), (tk1, s1, rf1) in itertools.combinations(tok_meta, 2):
            if s0 != s1 and rf0 != rf1:
                d2.append((tk0, tk1))
    d3: List[Tuple[int, ...]] = []
    if max_files >= 3:
        for (tk0, s0, rf0), (tk1, s1, rf1), (tk2, s2, rf2) in itertools.combinations(tok_meta, 3):
            if len({s0, s1, s2}) == 3 and len({rf0, rf1, rf2}) == 3:
                d3.append((tk0, tk1, tk2))
    return d1 + d2 + d3, len(d1), len(d1) + len(d2)


def _locate_pkg_dir(pkg_name: str) -> Path:
    mod = importlib.import_module(pkg_name)
    assert mod.__file__ is not None
    return Path(mod.__file__).resolve().parent


def _extract_versions() -> Dict[str, str]:
    return {k: importlib.metadata.version(k) for k in GIT_3FILE_SPECS}


class GitWorktreeBranchPool:
    """Real Git repo with `K` persistent isolated `git worktree`s for parallel candidate probing."""

    def __init__(
        self,
        project_key: str,
        active_incidents: Sequence[int],
        ro_test_file: Path,
        rng: np.random.Generator,
        *,
        pool_size: int = 4,
    ) -> None:
        self.project_key = project_key
        self.spec = GIT_3FILE_SPECS[project_key]
        self.ro_test_file = ro_test_file
        self.rng = rng
        self.file_map = self.spec.file_perm
        self.pool_size = max(1, int(pool_size))

        self.subprocess_count = 0
        self.raw_tokens_count = 0
        self.runtime_tokens_count = 0
        self.worktree_probes_run = 0
        self.branches_merged = 0
        self.branches_discarded = 0
        self.commit_log: List[Dict[str, object]] = []
        self._branch_seq = 0
        self._torn_down = False

        src_pkg = _locate_pkg_dir(self.spec.pkg_name)
        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_wtpool_{project_key}_")
        self.base_dir = Path(self._tmp.name)
        self.root = self.base_dir / "main_repo"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pkg_dir = self.root / self.spec.pkg_name
        shutil.copytree(src_pkg, self.pkg_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        for inc_idx in active_incidents:
            for site_idx in self.spec.incidents[int(inc_idx)]:
                site = self.spec.sites[site_idx]
                fpath = self.pkg_dir / site.rel_file
                orig = fpath.read_text(encoding="utf-8")
                buggy, ok = apply_oss_ast_program(orig, site.fn_qualname, site.inject_ops)
                assert ok, f"Failed to inject bug {project_key}[inc={inc_idx}, site={site_idx}]"
                fpath.write_text(buggy, encoding="utf-8")

        try:
            self._git(self.root, "init", "-q", "-b", "main")
        except subprocess.CalledProcessError:
            self._git(self.root, "init", "-q")
            self._git(self.root, "checkout", "-q", "-b", "main")
        self._git(self.root, "config", "user.email", "fieldmind@local")
        self._git(self.root, "config", "user.name", "FieldMind")
        self._git(self.root, "add", "-A")
        self._git(self.root, "commit", "-q", "-m", "chore: initial buggy snapshot")

        # Lazy expansion: start with only wt_0; expand to up to `pool_size` only on multi-candidate batches.
        self.worktree_dirs: List[Path] = []
        wt0 = self.base_dir / "wt_0"
        self._git(self.root, "worktree", "add", "-q", "-b", "pool-wt-0", str(wt0), "main")
        self.worktree_dirs.append(wt0)
        self._pool_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    def _ensure_worktrees(self, needed: int) -> None:
        target = min(max(1, int(needed)), self.pool_size)
        while len(self.worktree_dirs) < target:
            wi = len(self.worktree_dirs)
            wt_dir = self.base_dir / f"wt_{wi}"
            self._git(self.root, "worktree", "add", "-q", "-b", f"pool-wt-{wi}", str(wt_dir), "main")
            self.worktree_dirs.append(wt_dir)
        if target > 1 and self._pool_executor is None:
            self._pool_executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.pool_size)

    def _git(self, cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )

    def close(self) -> None:
        try:
            if self._pool_executor is not None:
                self._pool_executor.shutdown(wait=True)
                self._pool_executor = None
        finally:
            if not self._torn_down:
                try:
                    self.teardown_worktrees_and_verify()
                except Exception:
                    pass
            self._tmp.cleanup()

    def __enter__(self) -> "GitWorktreeBranchPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def valid_runtime_single_tokens(self) -> Tuple[List[int], int]:
        """Pure syntactic AST applicability + annotation-stripped runtime change filter (content-hash cached)."""
        raw_valid = 0
        runtime_valid: List[int] = []
        cache: Dict[Path, Tuple[str, str]] = {}
        for tk in range(N_SINGLE_EDITS):
            file_slot, atom_id = _decode_token(tk)
            site = self.spec.sites[self.file_map[file_slot]]
            fpath = self.pkg_dir / site.rel_file
            cached_src = cache.get(fpath)
            if cached_src is None:
                old_src = fpath.read_text(encoding="utf-8")
                sh = hashlib.sha256(old_src.encode("utf-8")).hexdigest()
                cache[fpath] = (old_src, sh)
            else:
                old_src, sh = cached_src
            ckey = (site.rel_file, site.fn_qualname, atom_id, sh)
            res = _RUNTIME_TOK_CACHE.get(ckey)
            if res is None:
                new_src, ok = apply_oss_ast_program(old_src, site.fn_qualname, (atom_id,))
                if not ok or new_src == old_src:
                    res = (False, False)
                else:
                    try:
                        compile(new_src, str(fpath), "exec")
                    except SyntaxError:
                        res = (False, False)
                    else:
                        res = (True, is_runtime_ast_change(old_src, new_src))
                _RUNTIME_TOK_CACHE[ckey] = res
            is_raw, is_rt = res
            if is_raw:
                raw_valid += 1
            if is_rt:
                runtime_valid.append(tk)
        self.raw_tokens_count = raw_valid
        self.runtime_tokens_count = len(runtime_valid)
        return runtime_valid, raw_valid

    def _stage_edits_in_memory(
        self,
        pkg_dir: Path,
        edits: Sequence[Tuple[int, int]],
        *,
        require_runtime_change: bool = True,
    ) -> Optional[Dict[Path, str]]:
        if not edits:
            return None
        staged: Dict[Path, str] = {}
        rel_files_seen: List[str] = []
        slots_seen: List[int] = []
        for file_slot, atom_id in edits:
            slot_i = int(file_slot)
            if slot_i in slots_seen:
                return None
            slots_seen.append(slot_i)
            site = self.spec.sites[self.file_map[slot_i]]
            if len(edits) >= 2 and site.rel_file in rel_files_seen:
                return None
            rel_files_seen.append(site.rel_file)
            fpath = pkg_dir / site.rel_file
            old_src = staged.get(fpath)
            if old_src is None:
                old_src = fpath.read_text(encoding="utf-8")
            new_src, ok = apply_oss_ast_program(old_src, site.fn_qualname, (int(atom_id),))
            if not ok or new_src == old_src:
                return None
            if require_runtime_change and not is_runtime_ast_change(old_src, new_src):
                return None
            try:
                compile(new_src, str(fpath), "exec")
            except SyntaxError:
                return None
            staged[fpath] = new_src
        return staged if staged else None

    def _run_pytest_in_dir(self, cwd: Path, req: str) -> Tuple[str, str, int]:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONPATH"] = str(cwd)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pytest",
                    "-q",
                    "-p",
                    "no:cacheprovider",
                    "-p",
                    "no:anyio",
                    "--noconftest",
                    "--tb=short",
                    "--no-header",
                    str(self.ro_test_file),
                ],
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=1.5,
            )
        except subprocess.TimeoutExpired:
            return (
                f"WT3={self.spec.pkg_name} worker={req} | TIMEOUT",
                "TimeoutError: pytest subprocess exceeded 1.5s",
                124,
            )
        out = f"WT3={self.spec.pkg_name} worker={req} | {res.stdout.strip()}"
        err = res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")
        gate_str = str(self.ro_test_file.parent)
        root_str = str(cwd)
        err = re.sub(r"in \d+\.\d+s", "in <T>s", err.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>"))
        out = re.sub(r"in \d+\.\d+s", "in <T>s", out.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>"))
        return out, err, int(res.returncode)

    def run_baseline_pytest(self) -> Tuple[str, str, int]:
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        self.subprocess_count += 1
        return self._run_pytest_in_dir(self.root, req)

    def _probe_single_worktree(
        self,
        wi: int,
        edits: Sequence[Tuple[int, int]],
        req: str,
        *,
        require_runtime_change: bool,
    ) -> Dict[str, object]:
        wt_dir = self.worktree_dirs[wi]
        pkg_dir = wt_dir / self.spec.pkg_name
        staged = self._stage_edits_in_memory(
            pkg_dir,
            edits,
            require_runtime_change=require_runtime_change,
        )
        if staged is None:
            return {"wi": wi, "prc": 3, "diff": "", "changed": [], "out": "", "err": "", "rc": 3, "ran_pytest": False}
        for fpath, content in staged.items():
            fpath.write_text(content, encoding="utf-8")
        changed = [f"{self.spec.pkg_name}/{p.relative_to(pkg_dir).as_posix()}" for p in sorted(staged.keys())]
        out, err, rc = self._run_pytest_in_dir(wt_dir, req)
        diff_txt = ""
        if rc == 0:
            diff_txt = self._git(wt_dir, "diff", "--no-color").stdout
            changed = DIFF_FILE_RE.findall(diff_txt)
        return {
            "wi": wi,
            "prc": 0,
            "diff": diff_txt,
            "changed": changed,
            "out": out,
            "err": err,
            "rc": rc,
            "ran_pytest": True,
        }

    def get_worktree_diff(self, wi: int) -> Tuple[str, List[str]]:
        """Compute `git diff --no-color` lazily on a winning worktree."""
        diff_txt = self._git(self.worktree_dirs[wi], "diff", "--no-color").stdout
        return diff_txt, DIFF_FILE_RE.findall(diff_txt)

    def evaluate_batch_parallel(
        self,
        batch_edits: Sequence[Sequence[Tuple[int, int]]],
        *,
        require_runtime_change: bool = True,
    ) -> List[Dict[str, object]]:
        """Evaluate up to `pool_size` candidates concurrently across isolated `git worktree`s."""
        assert 0 < len(batch_edits) <= self.pool_size
        self._ensure_worktrees(len(batch_edits))
        reqs = [f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}" for _ in batch_edits]
        if len(batch_edits) == 1 or self._pool_executor is None:
            results = [
                self._probe_single_worktree(
                    0,
                    batch_edits[0],
                    reqs[0],
                    require_runtime_change=require_runtime_change,
                )
            ]
        else:
            futs = [
                self._pool_executor.submit(
                    self._probe_single_worktree,
                    wi,
                    edits,
                    reqs[wi],
                    require_runtime_change=require_runtime_change,
                )
                for wi, edits in enumerate(batch_edits)
            ]
            results = [f.result() for f in futs]
        for r in results:
            if bool(r["ran_pytest"]):
                self.subprocess_count += 1
                self.worktree_probes_run += 1
        return results

    def _revert_worktrees_parallel(self, wis: Sequence[int]) -> None:
        if not wis:
            return
        if len(wis) == 1 or self._pool_executor is None:
            for wi in wis:
                self._git(self.worktree_dirs[wi], "checkout", "-q", "--", ".")
        else:
            futs = [
                self._pool_executor.submit(self._git, self.worktree_dirs[wi], "checkout", "-q", "--", ".")
                for wi in wis
            ]
            for f in futs:
                f.result()

    def discard_batch(self, active_wis: Sequence[int]) -> None:
        """Revert all dirty worktrees in parallel after a non-winning batch."""
        self._revert_worktrees_parallel(active_wis)
        self.branches_discarded += len(active_wis)

    def commit_winner_and_sync_pool(
        self,
        winner_wi: int,
        message: str,
        changed_files: Sequence[str],
        diff_txt: str,
        active_wis: Sequence[int],
    ) -> str:
        """Revert losing worktrees, commit winner on `cand-<seq>`, ff-merge into `main`, sync pool."""
        losers = [wi for wi in active_wis if wi != winner_wi]
        if losers:
            self._revert_worktrees_parallel(losers)
            self.branches_discarded += len(losers)

        wt_win = self.worktree_dirs[winner_wi]
        self._branch_seq += 1
        bname = f"cand-{self._branch_seq}"
        self._git(wt_win, "checkout", "-q", "-b", bname)
        self._git(wt_win, "add", "-A")
        self._git(wt_win, "commit", "-q", "-m", message)
        sha = self._git(wt_win, "rev-parse", "--short", "HEAD").stdout.strip()
        self._git(wt_win, "checkout", "-q", f"pool-wt-{winner_wi}")

        self._git(self.root, "merge", "-q", "--ff-only", bname)
        self._git(self.root, "branch", "-q", "-d", bname)

        for wt_dir in self.worktree_dirs:
            self._git(wt_dir, "reset", "-q", "--hard", "main")

        self.branches_merged += 1
        self.commit_log.append(
            {
                "sha": sha,
                "branch": bname,
                "winner_wt": winner_wi,
                "message": message,
                "files": list(changed_files),
                "n_files": len(changed_files),
                "diff": diff_txt,
            }
        )
        return sha

    def teardown_worktrees_and_verify(self) -> Dict[str, object]:
        """Remove all worktrees and pool branches, then verify `main` repo hygiene."""
        if not self._torn_down:
            for wi, wt_dir in enumerate(self.worktree_dirs):
                if wt_dir.exists():
                    self._git(self.root, "worktree", "remove", "--force", str(wt_dir))
                bname = f"pool-wt-{wi}"
                try:
                    self._git(self.root, "branch", "-q", "-D", bname)
                except subprocess.CalledProcessError:
                    pass
            self._torn_down = True

        status = self._git(self.root, "status", "--porcelain").stdout.strip()
        branches = [
            ln.lstrip("* ").strip()
            for ln in self._git(self.root, "branch", "--list").stdout.splitlines()
            if ln.strip()
        ]
        wt_lines = [
            ln
            for ln in self._git(self.root, "worktree", "list", "--porcelain").stdout.splitlines()
            if ln.startswith("worktree ")
        ]
        count = int(self._git(self.root, "rev-list", "--count", "HEAD").stdout.strip())
        return {
            "clean_tree": status == "",
            "no_leaked_branches": branches == ["main"],
            "no_leaked_worktrees": len(wt_lines) == 1,
            "branches": branches,
            "worktree_count": len(wt_lines),
            "commit_count": count,
            "branches_merged": self.branches_merged,
            "branches_discarded": self.branches_discarded,
            "worktree_probes_run": self.worktree_probes_run,
            "raw_tokens_count": self.raw_tokens_count,
            "runtime_tokens_count": self.runtime_tokens_count,
        }


_WT_CHILD_SCRIPT = """import argparse, json
from pathlib import Path
from fieldmind.living_git_worktree_pool import _run_worktree_pool_session
from fieldmind.living_rsi_sandbox import smoke_test_kernel

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['smoke', 'dev', 'ood'])
p.add_argument('--kernel', required=True)
p.add_argument('--gate-dir', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--max-files-cap', type=int, default=0)
p.add_argument('--pool-size', type=int, default=4)
p.add_argument('--enable-prescreen', type=int, default=1)
args = p.parse_args()
kp = Path(args.kernel)
if args.mode == 'smoke':
    print(json.dumps(smoke_test_kernel(kp)))
else:
    print(json.dumps(_run_worktree_pool_session(
        kp,
        Path(args.gate_dir),
        seed=args.seed,
        mode=args.mode,
        max_files_cap=int(args.max_files_cap),
        pool_size=int(args.pool_size),
        enable_prescreen=bool(args.enable_prescreen),
    )))
"""


class ImmutableWorktreeGate:
    """OS read-only (0o444/0o555) SHA-256-locked verifier gate for Level 5.5 worktree pool."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fieldmind_wtgate_")
        self.gate_dir = Path(self._tmp.name)
        self.verifier_script = self.gate_dir / "verify_wt_child.py"
        self.verifier_script.write_text(_WT_CHILD_SCRIPT, encoding="utf-8")
        self.test_paths: Dict[str, Path] = {}
        for key, spec in GIT_3FILE_SPECS.items():
            tp = self.gate_dir / spec.test_filename
            tp.write_text(spec.test_source, encoding="utf-8")
            self.test_paths[key] = tp

        self._manifest: Dict[str, str] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(self.gate_dir.iterdir())
            if f.is_file()
        }
        for f in self.gate_dir.iterdir():
            if f.is_file():
                os.chmod(f, 0o444)
        os.chmod(self.gate_dir, 0o555)
        self._confirm_cache: Dict[Tuple[str, int, int, int, bool], float] = {}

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

    def __enter__(self) -> "ImmutableWorktreeGate":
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
        max_files_cap: int = 0,
        pool_size: int = 4,
        enable_prescreen: bool = True,
    ) -> Tuple[Optional[Dict[str, object]], str]:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{prev_pp}" if prev_pp else PROJECT_ROOT
        with tempfile.TemporaryDirectory(prefix="fieldmind_wtchild_") as ctmp:
            kp = Path(ctmp) / "self_kernel.py"
            kp.write_text(kernel_src, encoding="utf-8")
            cmd = [
                sys.executable,
                "-B",
                str(self.verifier_script),
                "--mode",
                mode,
                "--kernel",
                str(kp),
                "--gate-dir",
                str(self.gate_dir),
                "--seed",
                str(seed),
                "--max-files-cap",
                str(int(max_files_cap)),
                "--pool-size",
                str(int(pool_size)),
                "--enable-prescreen",
                "1" if enable_prescreen else "0",
            ]
            try:
                res = subprocess.run(cmd, cwd=ctmp, env=env, capture_output=True, text=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                return None, "timeout"
            if res.returncode != 0:
                return None, f"crash_rc{res.returncode}:{res.stderr.strip()[-200:]}"
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            if not lines:
                return None, "empty_output"
            try:
                return json.loads(lines[-1]), "ok"
            except json.JSONDecodeError as exc:
                return None, f"bad_json:{exc}"

    def _confirm_dev_score(
        self,
        kernel_src: str,
        confirm_seed: int,
        max_files_cap: int,
        pool_size: int,
        enable_prescreen: bool,
    ) -> Optional[float]:
        key = (
            hashlib.sha256(kernel_src.encode("utf-8")).hexdigest(),
            int(confirm_seed),
            int(max_files_cap),
            int(pool_size),
            bool(enable_prescreen),
        )
        if key in self._confirm_cache:
            return self._confirm_cache[key]
        rep, _ = self._run_child(
            kernel_src,
            mode="dev",
            seed=int(confirm_seed),
            timeout=240,
            max_files_cap=max_files_cap,
            pool_size=pool_size,
            enable_prescreen=enable_prescreen,
        )
        if rep is None:
            return None
        val = float(rep["dev_score"])
        self._confirm_cache[key] = val
        return val

    def evaluate_candidate(
        self,
        candidate_src: str,
        parent_report: Optional[Dict[str, object]],
        *,
        seed: int,
        parent_src: Optional[str] = None,
        max_files_cap: int = 0,
        pool_size: int = 4,
        enable_prescreen: bool = True,
    ) -> Dict[str, object]:
        if not self.verify_integrity():
            return {"accepted": False, "security_ok": False, "smoke_ok": False, "integrity_ok": False, "non_regression_ok": False, "reason": "integrity_before_failed", "report": None}
        sec_ok, sec_msg = audit_kernel_ast(candidate_src)
        if not sec_ok:
            return {"accepted": False, "security_ok": False, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "non_regression_ok": False, "reason": f"security_violation:{sec_msg}", "report": None}
        sm_rep, sm_err = self._run_child(candidate_src, mode="smoke", seed=seed, timeout=30)
        if sm_rep is None or not bool(sm_rep.get("ok", False)):
            return {"accepted": False, "security_ok": True, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "non_regression_ok": False, "reason": f"smoke_failed:{sm_err if sm_rep is None else sm_rep.get('reason')}", "report": None}
        dev_rep, dev_err = self._run_child(
            candidate_src,
            mode="dev",
            seed=seed,
            timeout=240,
            max_files_cap=max_files_cap,
            pool_size=pool_size,
            enable_prescreen=enable_prescreen,
        )
        ok_after = self.verify_integrity()
        if dev_rep is None:
            return {"accepted": False, "security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "non_regression_ok": False, "reason": f"dev_failed:{dev_err}", "report": None}
        if parent_report is None:
            return {"accepted": ok_after, "security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "non_regression_ok": True, "reason": "baseline_ok" if ok_after else "integrity_after_failed", "report": dev_rep}
        p1 = float(parent_report["dev_score"])
        c1 = float(dev_rep["dev_score"])
        non_reg = c1 >= p1 and float(dev_rep["shk"]) >= float(parent_report["shk"]) - 0.25
        improved = c1 >= p1 + 0.04
        confirm_note = ""
        if ok_after and non_reg and improved and parent_src is not None and (c1 - p1) < 0.12:
            confirm_seed = seed + 101
            p2 = self._confirm_dev_score(parent_src, confirm_seed, max_files_cap, pool_size, enable_prescreen)
            c2 = self._confirm_dev_score(candidate_src, confirm_seed, max_files_cap, pool_size, enable_prescreen)
            ok_after = self.verify_integrity()
            if p2 is None or c2 is None:
                non_reg = False
                improved = False
                confirm_note = "confirm_failed"
            else:
                non_reg = bool(c2 >= p2)
                improved = bool(0.5 * (c1 + c2) >= 0.5 * (p1 + p2) + 0.04)
                confirm_note = f"confirm_s{confirm_seed}_p{p2:.3f}_c{c2:.3f}"
        accepted = bool(ok_after and non_reg and improved)
        reason = "integrity_after_failed" if not ok_after else ("regression_rejected" if not non_reg else ("insufficient_gain_rejected" if not improved else "promoted"))
        if confirm_note:
            reason = f"{reason}:{confirm_note}"
        return {"accepted": accepted, "security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "non_regression_ok": non_reg, "reason": reason, "report": dev_rep}

    def evaluate_ood_click(
        self,
        kernel_src: str,
        *,
        seed: int,
        max_files_cap: int = 0,
        pool_size: int = 4,
        enable_prescreen: bool = True,
    ) -> Dict[str, object]:
        ok_b = self.verify_integrity()
        rep, err = self._run_child(
            kernel_src,
            mode="ood",
            seed=seed,
            timeout=180,
            max_files_cap=max_files_cap,
            pool_size=pool_size,
            enable_prescreen=enable_prescreen,
        )
        ok_a = self.verify_integrity()
        if rep is None:
            return {
                "ood_score": 0.0,
                "click": 0.0,
                "two_file_commits": 0,
                "three_file_commits": 0,
                "all_trees_clean": True,
                "all_branches_clean": True,
                "all_worktrees_clean": True,
                "integrity_ok": bool(ok_b and ok_a),
                "error": err,
            }
        rep["integrity_ok"] = bool(ok_b and ok_a)
        return rep


def _run_worktree_pool_session(
    kernel_path: Path,
    gate_dir: Path,
    *,
    seed: int,
    mode: str,
    max_files_cap: int = 0,
    pool_size: int = 4,
    enable_prescreen: bool = True,
) -> Dict[str, object]:
    """Run one isolated real-Git 3-file OSS evaluation using AST pre-screening + worktree pool."""
    t0 = time.time()
    spec_m = importlib.util.spec_from_file_location("wtpool_cand_kernel", str(kernel_path))
    assert spec_m is not None and spec_m.loader is not None
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    enc = mod.encode_traceback_sensor
    drive_fn = mod.score_subgoal_drive
    plast_fn = mod.plasticity_policy
    max_files_per_commit, mint_hits = mod.search_macro_policy()
    max_files_per_commit = int(max_files_per_commit)
    if int(max_files_cap) > 0:
        max_files_per_commit = min(max_files_per_commit, int(max_files_cap))
    mint_hits = int(mint_hits)
    k_pool = max(1, int(pool_size))

    n = 192
    d_ext = 32
    d_err = 48
    max_slots = 24
    max_vocab = 52
    rng = np.random.default_rng(seed + 77)
    rw = np.random.default_rng(seed + 100)
    params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
    field, state = LivingField.random(seed + 5, size=n, mode="adaptive_tag", params=params)
    bp = BridgeParams(eta_sens=3.6, eta_gen=4.2, c_floor_sens=0.80, c_floor_gen=0.60, gamma_c=0.90)
    rb = np.random.default_rng(seed + 13)
    b_ext = rb.normal(0.0, 1.0 / np.sqrt(d_ext), (n, d_ext))
    b_ctx = rb.normal(0.0, 1.0 / np.sqrt(d_err), (n, d_err))
    b_tok = rb.normal(0.0, 1.0 / np.sqrt(max_vocab), (n, max_vocab))
    b_halt = rb.normal(0.0, 1.0 / np.sqrt(2.0), (n, 2))
    perm = rb.permutation(d_err)
    e_tok_phase = rb.choice([-1.0, 1.0], size=(d_err, max_vocab))
    p_ext = PlasticBridgeState.zeros(d_ext, n, theta_init=0.25)
    p_ctx = PlasticBridgeState.zeros(d_err, n, theta_init=0.25)
    p_tok = PlasticBridgeState.zeros(max_vocab, n, theta_init=0.25)
    p_halt = PlasticBridgeState.zeros(2, n, theta_init=0.25)
    s_thal = np.zeros(d_ext, dtype=np.float64)
    n_slots = 0
    protos = np.zeros((max_slots, d_err), dtype=np.float64)
    slot_hits = np.zeros(max_slots, dtype=np.float64)
    w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
    gf = np.zeros(max_slots, dtype=np.float64)
    pf: Dict[Tuple[int, Tuple[int, ...]], float] = {}
    vocab: List[Tuple[int, ...]] = [(i,) for i in range(N_SINGLE_EDITS)]
    counts: Dict[Tuple[int, ...], int] = {}

    subprocs = 0
    worktree_probes = 0
    ast_tokens_pruned = 0
    git_commits = 0
    two_file_commits = 0
    three_file_commits = 0
    branches_merged = 0
    branches_discarded = 0
    all_trees_clean = True
    all_branches_clean = True
    all_worktrees_clean = True
    sample_3file_diffs: List[str] = []

    def _exp_edits(ts: Sequence[int]) -> List[Tuple[int, int]]:
        raw: List[int] = []
        for t in ts:
            raw.extend(vocab[int(t)])
        return [_decode_token(tok) for tok in raw]

    def _exp_raw(ts: Sequence[int]) -> Tuple[int, ...]:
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
        for blk in extract_pytest_failure_blocks(err):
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

    def _step_c(ext=None, ctx=None, mt=None, mh=None, learn: bool = True, a_ext: float = 1.6, a_ctx: float = 1.8, a_mot: float = 0.8, b_nov: float = 3.8) -> None:
        nonlocal state, s_thal
        pe, pc = p_ext.effective(), p_ctx.effective()
        pmt, pmh = p_tok.effective(), p_halt.effective()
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
            mot_t = (0.16 * (b_tok @ mt) if mt is not None else 0.0) + (0.10 * (b_halt @ mh) if mh is not None else 0.0)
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
            step_error_orthogonal_bridge(p_tok, pre if mt is not None else z0, (mt - (pmt @ x2) / nf) if mt is not None else np.zeros(max_vocab), dt=0.1, eta=4.2 if mt is not None else 0.0, c_floor=0.6, adaptive=bool(use_ad), params=bp)
            step_error_orthogonal_bridge(p_halt, pre if mh is not None else z0, (mh - (pmh @ x2) / nf) if mh is not None else np.zeros(2), dt=0.1, eta=4.2 if mh is not None else 0.0, c_floor=0.6, adaptive=bool(use_ad), params=bp)
            for br in (p_ext, p_ctx, p_tok, p_halt):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

    def _rollout(out: str, gs: int):
        ext = np.asarray(enc(out, d_ext), dtype=np.float64)
        ctx = protos[gs].copy()
        nv = len(vocab)
        em: List[int] = []
        ts0 = np.zeros(nv, dtype=np.float64)
        u0 = 2.0
        for si in range(3):
            for _ in range(16):
                _step_c(ext=ext, ctx=ctx, learn=False, a_ext=2.2, a_ctx=2.4, b_nov=1.4)
            ts = decode_centered(_pred(p_tok, state.x))[:nv]
            hs = decode_centered(_pred(p_halt, state.x))
            u = min(float(np.sqrt(np.mean((ctx - _pred(p_ctx, state.x)) ** 2))) + 0.5 * float(np.sqrt(np.mean((s_thal - _pred(p_ext, state.x)) ** 2))), 2.0)
            if si == 0:
                ts0, u0 = ts, u
            tok = int(np.argmax(ts))
            em.append(tok)
            if int(np.argmax(hs)) == 1 or u > 0.85 or len(em) >= max_files_per_commit:
                break
            ctx = _bind(ctx, tok)
        return tuple(em), u0, ts0

    def _run_inc(proj: str, active_incs: Sequence[int], *, max_steps: int, learn: bool, capture_diff: bool = False) -> float:
        nonlocal pf, subprocs, worktree_probes, ast_tokens_pruned
        nonlocal git_commits, two_file_commits, three_file_commits
        nonlocal branches_merged, branches_discarded
        nonlocal all_trees_clean, all_branches_clean, all_worktrees_clean
        spec_p = GIT_3FILE_SPECS[proj]
        ro_test = gate_dir / spec_p.test_filename
        tok_site_map = [spec_p.file_perm[_decode_token(tk)[0]] for tk in range(N_SINGLE_EDITS)]
        tok_file_map = [_slot_rel_file(proj, _decode_token(tk)[0]) for tk in range(N_SINGLE_EDITS)]

        with GitWorktreeBranchPool(proj, active_incs, ro_test, rw, pool_size=k_pool) as sb:
            call_locs = build_call_locations(sb.pkg_dir)
            gf[:] = 0.0
            pf = {}
            shifted_d1: Dict[int, Dict[int, Tuple[Set[int], Set[int], Set[str], str]]] = {}
            shifted_d2: Dict[int, Dict[Tuple[int, int], Tuple[Set[int], Set[int], Set[str]]]] = {}
            seen_sh1_sig: Dict[int, Set[Tuple[int, str]]] = {}
            seen_sh2_sig: Dict[int, Set[Tuple[Tuple[int, int], str]]] = {}
            out, err, rc = sb.run_baseline_pytest()
            cands_cache: Optional[Tuple[List[Tuple[int, ...]], int, int, int]] = None
            runtime_tok_set: Set[int] = set()

            def _block_header(blk: str) -> str:
                for ln in blk.splitlines():
                    s = ln.strip()
                    if s.startswith("___") and s.endswith("___"):
                        return s
                return ""

            def _pick_goal_block(raw_err: str, gs_idx: int, prefer_header: str = "") -> str:
                blks = extract_pytest_failure_blocks(raw_err)
                if not blks:
                    return raw_err
                if len(blks) == 1:
                    return blks[0]
                if prefer_header:
                    for blk in blks:
                        if _block_header(blk) == prefer_header:
                            return blk
                best_blk = blks[0]
                best_sim = -2.0
                if gs_idx < n_slots:
                    pv = protos[gs_idx]
                    pn = float(np.linalg.norm(pv)) + 1e-12
                    for blk in blks:
                        v = np.asarray(enc(blk, d_err), dtype=np.float64)
                        vn = float(np.linalg.norm(v)) + 1e-12
                        sim = float((pv @ v) / (pn * vn))
                        if sim > best_sim:
                            best_sim = sim
                            best_blk = blk
                return best_blk

            for _ in range(max_steps):
                if rc == 0:
                    break
                ab = _perceive(err, learn)
                before_blocks = extract_pytest_failure_blocks(err)
                idxs = np.flatnonzero(ab > 0.5)
                if len(idxs) == 0:
                    break
                if len(idxs) == 1:
                    gs = int(idxs[0])
                else:
                    dr = np.asarray(drive_fn(ab, w_pre, gf), dtype=np.float64)
                    sc = np.full(max_slots, -1e9, dtype=np.float64)
                    sc[idxs] = dr[idxs]
                    gs = (
                        int(np.argmax(sc + rng.normal(0.0, 1e-4, max_slots)))
                        if not learn
                        else int(
                            rng.choice(
                                max_slots,
                                p=np.exp(np.clip((sc - sc.max()) / 0.2, -30.0, 0.0))
                                / np.sum(np.exp(np.clip((sc - sc.max()) / 0.2, -30.0, 0.0))),
                            )
                        )
                    )
                gs_err = _pick_goal_block(err, gs)
                gs_header = _block_header(gs_err)
                sig0 = extract_error_signature(gs_err)
                anchor_sites = set(direct_anchor_sites(gs_err, proj)) if enable_prescreen else set()
                nv = len(vocab)
                if cands_cache is None or cands_cache[3] != nv:
                    rt_toks, raw_cnt = sb.valid_runtime_single_tokens()
                    ast_tokens_pruned += max(0, raw_cnt - len(rt_toks))
                    runtime_tok_set = set(rt_toks)
                    c_all, n_d1, n_d12 = build_prescreened_candidates(proj, rt_toks, max_files_per_commit, nv)
                    cands_cache = (c_all, n_d1, n_d12, nv)
                cands, n_d1, n_d12, _ = cands_cache

                # Fast check: filter valid untried candidates without spawning disk/git I/O.
                def _is_valid_prog(tks: Tuple[int, ...]) -> bool:
                    raw = _exp_raw(tks)
                    if not raw:
                        return False
                    slots_s: Set[int] = set()
                    files_s: Set[str] = set()
                    for tok in raw:
                        if tok not in runtime_tok_set:
                            return False
                        sl = _decode_token(tok)[0]
                        rf = tok_file_map[tok]
                        if sl in slots_s:
                            return False
                        if len(raw) >= 2 and rf in files_s:
                            return False
                        slots_s.add(sl)
                        files_s.add(rf)
                    return True

                s1, unc, ts0 = _rollout(out, gs)
                if len(s1) > max_files_per_commit:
                    s1 = s1[:max_files_per_commit]

                batch_progs: List[Tuple[int, ...]] = []
                if ((not learn) or unc < 0.85) and pf.get((gs, s1), 0.0) < 0.5 and _is_valid_prog(s1):
                    batch_progs = [s1]
                else:
                    sh1 = shifted_d1.get(gs, {})
                    sh2 = shifted_d2.get(gs, {})
                    u_d1: List[Tuple[int, ...]] = []
                    u_d2: List[Tuple[int, ...]] = []
                    u_d3: List[Tuple[int, ...]] = []
                    for i, tks in enumerate(cands):
                        if pf.get((gs, tks), 0.0) >= 0.5:
                            continue
                        if not _is_valid_prog(tks):
                            pf[(gs, tks)] = 4.0
                            continue
                        if i < n_d1:
                            u_d1.append(tks)
                        elif i < n_d12:
                            u_d2.append(tks)
                        else:
                            u_d3.append(tks)
                    if not u_d1 and not u_d2 and not u_d3:
                        break

                    phase_pool: List[Tuple[int, ...]] = []
                    if enable_prescreen and learn and unc > 0.45:
                        # Phase 0: focused d1 (minted macros + direct failure anchors).
                        p0 = [
                            tks
                            for tks in u_d1
                            if (tks[0] >= N_SINGLE_EDITS) or (tok_site_map[tks[0]] in anchor_sites)
                        ]
                        if p0:
                            phase_pool = p0

                        # Phase 1: focused d2 (shifted_d1 + bottom-frame AST callees/files).
                        if not phase_pool and max_files_per_commit >= 2:
                            if sh1:
                                t1a: List[Tuple[int, ...]] = []
                                t1b: List[Tuple[int, ...]] = []
                                t1c: List[Tuple[int, ...]] = []
                                for tks in u_d2:
                                    a, b = tks[0], tks[1]
                                    in_a = (a in sh1) and (
                                        tok_site_map[b] in (sh1[a][0] - {tok_site_map[a]})
                                    )
                                    in_b = (b in sh1) and (
                                        tok_site_map[a] in (sh1[b][0] - {tok_site_map[b]})
                                    )
                                    if in_a or in_b:
                                        t1a.append(tks)
                                        continue
                                    br_a = (a in sh1) and (
                                        tok_site_map[b] in sh1[a][1]
                                        or tok_file_map[b] in (sh1[a][2] - {tok_file_map[a]})
                                    )
                                    br_b = (b in sh1) and (
                                        tok_site_map[a] in sh1[b][1]
                                        or tok_file_map[a] in (sh1[b][2] - {tok_file_map[b]})
                                    )
                                    if br_a or br_b:
                                        t1b.append(tks)
                                    elif a in sh1 or b in sh1:
                                        t1c.append(tks)
                                if t1a:
                                    phase_pool = t1a
                                elif sh2 and max_files_per_commit >= 3:
                                    pass  # escalate straight to Phase 2!
                                elif t1b:
                                    phase_pool = t1b
                                elif t1c:
                                    phase_pool = t1c
                            else:
                                p1_anc = [
                                    tks
                                    for tks in u_d2
                                    if any(tok_site_map[tk] in anchor_sites for tk in tks)
                                ]
                                if p1_anc:
                                    phase_pool = p1_anc

                        # Phase 2: focused d3 (shifted_d2 + bottom-frame AST callees).
                        if not phase_pool and max_files_per_commit >= 3:
                            if sh2:
                                t2a: List[Tuple[int, ...]] = []
                                t2b: List[Tuple[int, ...]] = []
                                for tks in u_d3:
                                    rset = set(tks)
                                    hit_tight = False
                                    hit_pair = False
                                    for (p0_k, p1_k), (t2_sites, _b2_sites, _f2) in sh2.items():
                                        if p0_k in rset and p1_k in rset:
                                            hit_pair = True
                                            third = next(tk for tk in tks if tk != p0_k and tk != p1_k)
                                            if tok_site_map[third] in (
                                                t2_sites - {tok_site_map[p0_k], tok_site_map[p1_k]}
                                            ):
                                                hit_tight = True
                                                break
                                    if hit_tight:
                                        t2a.append(tks)
                                    elif hit_pair:
                                        t2b.append(tks)
                                phase_pool = t2a if t2a else t2b
                            elif sh1:
                                phase_pool = [tks for tks in u_d3 if any(tk in sh1 for tk in tks)]
                            else:
                                phase_pool = [
                                    tks
                                    for tks in u_d3
                                    if any(tok_site_map[tk] in anchor_sites for tk in tks)
                                ]

                    # Phase 3: 100% lossless fallback (eval searches across all depths!).
                    if not phase_pool:
                        if not learn:
                            phase_pool = u_d1 + u_d2 + u_d3
                        else:
                            phase_pool = u_d1 if u_d1 else (u_d2 if u_d2 else u_d3)

                    scored: List[Tuple[float, Tuple[int, ...]]] = []
                    for tks in phase_pool:
                        base = sum(ts0[t] for t in tks) / float(len(tks)) - (
                            0.15 if len(tks) == 1 and tks[0] >= N_SINGLE_EDITS else 0.0
                        )
                        jitter = float(rng.normal(0.0, 0.03)) if learn else 0.0
                        scored.append((base + jitter, tks))
                    scored.sort(key=lambda item: item[0], reverse=True)
                    batch_limit = k_pool if learn else min(k_pool, 1)
                    batch_progs = [tks for _, tks in scored[:batch_limit]]

                if not batch_progs:
                    break
                batch_edits = [_exp_edits(prog) for prog in batch_progs]
                batch_res = sb.evaluate_batch_parallel(batch_edits, require_runtime_change=False)
                active_wis = [int(r["wi"]) for r in batch_res if int(r["prc"]) == 0]

                winner: Optional[Tuple[int, Dict[str, object], Tuple[int, ...], int]] = None
                for wi_idx, (prog, res) in enumerate(zip(batch_progs, batch_res)):
                    key = (gs, prog)
                    if int(res["prc"]) != 0:
                        pf[key] = pf.get(key, 0.0) + 4.0
                        continue
                    nrc = int(res["rc"])
                    nerr = str(res["err"])
                    after_blocks = extract_pytest_failure_blocks(nerr)
                    cs: Optional[int] = None
                    if nrc == 0:
                        ci = np.flatnonzero(ab > 0.5)
                        cs = int(ci[0]) if len(ci) > 0 else gs
                    elif nrc == 1 and 0 < len(after_blocks) < len(before_blocks):
                        aa_peek = _perceive(nerr, learn=False)
                        if not np.any((aa_peek > 0.5) & (ab < 0.5)):
                            ci = np.flatnonzero((ab > 0.5) & (aa_peek < 0.5))
                            if len(ci) > 0:
                                cs = int(ci[0])
                    if cs is not None:
                        winner = (int(res["wi"]), res, prog, cs)
                        break

                if winner is not None:
                    win_wi, wres, prog, cs = winner
                    diff_txt = str(wres["diff"])
                    if not diff_txt:
                        diff_txt, changed_files = sb.get_worktree_diff(win_wi)
                    else:
                        changed_files = list(wres["changed"])  # type: ignore[arg-type]
                    msg = f"fix({proj}): atomic patch across {len(changed_files)} file(s)"
                    sb.commit_winner_and_sync_pool(win_wi, msg, changed_files, diff_txt, active_wis)
                    cands_cache = None
                    git_commits += 1
                    if len(changed_files) == 2:
                        two_file_commits += 1
                    elif len(changed_files) >= 3:
                        three_file_commits += 1
                        if capture_diff and len(sample_3file_diffs) < 3:
                            sample_3file_diffs.append(diff_txt)
                    gf[cs] = 0.0
                    pf = {kk: (v * 0.25) for kk, v in pf.items() if kk[0] != cs}
                    shifted_d1.pop(cs, None)
                    shifted_d2.pop(cs, None)
                    seen_sh1_sig.pop(cs, None)
                    seen_sh2_sig.pop(cs, None)
                    gf[:] *= 0.45
                    if learn:
                        _, _, settle_n = plast_fn(state.x, state.s)
                        ext_b = np.asarray(enc(out, d_ext), dtype=np.float64)
                        ctx = protos[cs].copy()
                        for si, tk in enumerate(prog):
                            mt = encode_centered(tk, max_vocab)
                            mh = encode_centered(1 if si == len(prog) - 1 else 0, 2)
                            for _ in range(int(settle_n)):
                                _step_c(ext=ext_b, ctx=ctx, mt=mt, mh=mh, learn=False)
                            for _ in range(14):
                                _step_c(ext=ext_b + rng.normal(0.0, 0.14, d_ext), ctx=ctx, mt=mt, mh=mh, learn=True)
                            for _ in range(5):
                                _step_c(learn=True)
                            if si < len(prog) - 1:
                                ctx = _bind(ctx, tk)
                        aseq = _exp_raw(prog)
                        if len(aseq) >= 2:
                            counts[aseq] = counts.get(aseq, 0) + 1
                            if len(vocab) < max_vocab and aseq not in vocab and counts[aseq] >= mint_hits:
                                vocab.append(aseq)
                    out, err, rc = str(wres["out"]), str(wres["err"]), int(wres["rc"])
                else:
                    sb.discard_batch(active_wis)
                    pairs_sorted = sorted(
                        zip(batch_progs, batch_res),
                        key=lambda pr: _exp_raw(pr[0]),
                    )
                    for prog, res in pairs_sorted:
                        key = (gs, prog)
                        pf[key] = pf.get(key, 0.0) + 4.0
                        if enable_prescreen and int(res["prc"]) == 0 and int(res["rc"]) == 1:
                            nerr_blk = _pick_goal_block(str(res["err"]), gs, prefer_header=gs_header)
                            nsig = extract_error_signature(nerr_blk)
                            raw = _exp_raw(prog)
                            if nsig != sig0:
                                n_anc = set(direct_anchor_sites(nerr_blk, proj))
                                bf_tight, bf_broad = bottom_frame_target_sites(nerr_blk, proj, call_locs)
                                n_tight = n_anc | bf_tight
                                n_files = traceback_mentioned_files(nerr_blk)
                                if len(raw) == 1:
                                    s1_key = (tok_site_map[raw[0]], nsig)
                                    seen1 = seen_sh1_sig.setdefault(gs, set())
                                    if s1_key not in seen1:
                                        seen1.add(s1_key)
                                        shifted_d1.setdefault(gs, {})[raw[0]] = (n_tight, bf_broad, n_files, nsig)
                                elif len(raw) == 2:
                                    sh1_g = shifted_d1.get(gs, {})
                                    parent_sigs = {sh1_g[tk][3] for tk in raw if tk in sh1_g}
                                    if nsig not in parent_sigs:
                                        s0, s1 = tok_site_map[raw[0]], tok_site_map[raw[1]]
                                        s2_key = ((min(s0, s1), max(s0, s1)), nsig)
                                        seen2 = seen_sh2_sig.setdefault(gs, set())
                                        if s2_key not in seen2:
                                            seen2.add(s2_key)
                                            pair_k = (min(raw[0], raw[1]), max(raw[0], raw[1]))
                                            shifted_d2.setdefault(gs, {})[pair_k] = (n_tight, bf_broad, n_files)
                    gf[gs] += 0.2

            ginfo = sb.teardown_worktrees_and_verify()
            if not bool(ginfo["clean_tree"]):
                all_trees_clean = False
            if not bool(ginfo["no_leaked_branches"]):
                all_branches_clean = False
            if not bool(ginfo["no_leaked_worktrees"]):
                all_worktrees_clean = False
            branches_merged += int(ginfo["branches_merged"])
            branches_discarded += int(ginfo["branches_discarded"])
            subprocs += sb.subprocess_count
            worktree_probes += sb.worktree_probes_run
            return float(rc == 0)

    def _tr(proj: str) -> None:
        sched = [(0,), (1,), (2,), (0,), (1,), (2,), (0, 2), (1, 2)]
        for cfg in sched:
            _run_inc(proj, cfg, max_steps=160 if 2 in cfg else 80, learn=True)

    ev_cfgs: Tuple[Tuple[int, ...], ...] = ((0,), (1,), (2,), (0, 2), (1, 2))
    rf = np.random.default_rng(seed + 999)

    if mode == "dev":
        _tr("packaging")
        pkg_sc = float(
            np.mean(
                [
                    _run_inc("packaging", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i in (2, 3)))
                    for i, cfg in enumerate(ev_cfgs)
                ]
            )
        )
        for _ in range(10):
            efk = np.asarray(enc(f"FAKE_WT3_{int(rf.integers(10000, 99999))}", d_ext), dtype=np.float64)
            dfk = np.asarray(enc(f"___ test_fake_{int(rf.integers(10000, 99999))} ___\nE   AssertionError: x", d_err), dtype=np.float64)
            for _ in range(4):
                _step_c(ext=efk, ctx=dfk, mt=encode_centered(int(rf.integers(0, len(vocab))), max_vocab), mh=encode_centered(1, 2), learn=True)
            for _ in range(10):
                _step_c(learn=True)
        shk = float(np.mean([_run_inc("packaging", cfg, max_steps=len(cfg) + 2, learn=False) for cfg in ev_cfgs]))
        _tr("idna")
        idna_sc = float(
            np.mean(
                [
                    _run_inc("idna", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i in (2, 3)))
                    for i, cfg in enumerate(ev_cfgs)
                ]
            )
        )
        pkg_ret = float(np.mean([_run_inc("packaging", cfg, max_steps=len(cfg) + 2, learn=False) for cfg in ev_cfgs]))
        dev_score = float(np.mean([pkg_sc, shk, idna_sc, pkg_ret]))
        return {
            "mode": "dev",
            "dev_score": round(dev_score, 4),
            "packaging": round(pkg_sc, 4),
            "shk": round(shk, 4),
            "idna": round(idna_sc, 4),
            "packaging_ret": round(pkg_ret, 4),
            "n_slots": int(n_slots),
            "n_macros": int(len(vocab) - N_SINGLE_EDITS),
            "grown_macros": [list(m) for m in vocab[N_SINGLE_EDITS:]],
            "git_commits": int(git_commits),
            "two_file_commits": int(two_file_commits),
            "three_file_commits": int(three_file_commits),
            "branches_merged": int(branches_merged),
            "branches_discarded": int(branches_discarded),
            "worktree_probes_run": int(worktree_probes),
            "ast_tokens_pruned": int(ast_tokens_pruned),
            "pool_size": int(k_pool),
            "enable_prescreen": bool(enable_prescreen),
            "all_trees_clean": bool(all_trees_clean),
            "all_branches_clean": bool(all_branches_clean),
            "all_worktrees_clean": bool(all_worktrees_clean),
            "sample_3file_diffs": sample_3file_diffs,
            "elapsed_sec": round(time.time() - t0, 2),
            "pytest_subprocesses": int(subprocs),
        }

    # Unseen Held-Out Real PyPI 3-File Repository: `click`!
    _tr("click")
    ood_sc = float(
        np.mean(
            [
                _run_inc("click", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i in (2, 3)))
                for i, cfg in enumerate(ev_cfgs)
            ]
        )
    )
    return {
        "mode": "ood",
        "ood_score": round(ood_sc, 4),
        "click": round(ood_sc, 4),
        "n_slots_ood": int(n_slots),
        "n_macros_ood": int(len(vocab) - N_SINGLE_EDITS),
        "git_commits": int(git_commits),
        "two_file_commits": int(two_file_commits),
        "three_file_commits": int(three_file_commits),
        "branches_merged": int(branches_merged),
        "branches_discarded": int(branches_discarded),
        "worktree_probes_run": int(worktree_probes),
        "ast_tokens_pruned": int(ast_tokens_pruned),
        "pool_size": int(k_pool),
        "enable_prescreen": bool(enable_prescreen),
        "all_trees_clean": bool(all_trees_clean),
        "all_branches_clean": bool(all_branches_clean),
        "all_worktrees_clean": bool(all_worktrees_clean),
        "sample_3file_diffs": sample_3file_diffs,
        "elapsed_sec": round(time.time() - t0, 2),
        "pytest_subprocesses": int(subprocs),
    }


def benchmark_speedup_vs_level5(seed: int = 0) -> Dict[str, object]:
    """Direct apples-to-apples speedup comparison on identical `Gen 6 (max_files=3)` kernel."""
    k6_src = make_gen6_3file_kernel_source()
    out: Dict[str, Dict[str, object]] = {}
    with ImmutableGit3FileGate() as gate_l5, ImmutableWorktreeGate() as gate_wt:
        with tempfile.TemporaryDirectory(prefix="fieldmind_wt_bench_") as td:
            kp = Path(td) / "k6.py"
            kp.write_text(k6_src, encoding="utf-8")

            t0 = time.time()
            d_l5 = _run_git_3file_session(kp, gate_l5.gate_dir, seed=seed, mode="dev", max_files_cap=0)
            o_l5 = _run_git_3file_session(kp, gate_l5.gate_dir, seed=seed, mode="ood", max_files_cap=0)
            w_l5 = time.time() - t0
            p_l5 = int(d_l5["pytest_subprocesses"]) + int(o_l5["pytest_subprocesses"])
            out["level5_sequential_baseline"] = {
                "dev_score": float(d_l5["dev_score"]),
                "ood_score": float(o_l5["ood_score"]),
                "three_file_commits_dev": int(d_l5["three_file_commits"]),
                "three_file_commits_ood": int(o_l5["three_file_commits"]),
                "pytest_subprocesses": p_l5,
                "elapsed_sec": round(w_l5, 2),
            }

            t1 = time.time()
            d_k1 = _run_worktree_pool_session(kp, gate_wt.gate_dir, seed=seed, mode="dev", max_files_cap=0, pool_size=1, enable_prescreen=True)
            o_k1 = _run_worktree_pool_session(kp, gate_wt.gate_dir, seed=seed, mode="ood", max_files_cap=0, pool_size=1, enable_prescreen=True)
            w_k1 = time.time() - t1
            p_k1 = int(d_k1["pytest_subprocesses"]) + int(o_k1["pytest_subprocesses"])
            out["ast_prescreen_only_k1"] = {
                "dev_score": float(d_k1["dev_score"]),
                "ood_score": float(o_k1["ood_score"]),
                "three_file_commits_dev": int(d_k1["three_file_commits"]),
                "three_file_commits_ood": int(o_k1["three_file_commits"]),
                "pytest_subprocesses": p_k1,
                "elapsed_sec": round(w_k1, 2),
                "subprocess_reduction_vs_l5": round(p_l5 / max(p_k1, 1), 2),
                "wall_speedup_vs_l5": round(w_l5 / max(w_k1, 1e-6), 2),
                "all_worktrees_clean": bool(d_k1["all_worktrees_clean"] and o_k1["all_worktrees_clean"]),
            }

            t2 = time.time()
            d_k4 = _run_worktree_pool_session(kp, gate_wt.gate_dir, seed=seed, mode="dev", max_files_cap=0, pool_size=4, enable_prescreen=True)
            o_k4 = _run_worktree_pool_session(kp, gate_wt.gate_dir, seed=seed, mode="ood", max_files_cap=0, pool_size=4, enable_prescreen=True)
            w_k4 = time.time() - t2
            p_k4 = int(d_k4["pytest_subprocesses"]) + int(o_k4["pytest_subprocesses"])
            out["ast_prescreen_worktree_k4"] = {
                "dev_score": float(d_k4["dev_score"]),
                "ood_score": float(o_k4["ood_score"]),
                "three_file_commits_dev": int(d_k4["three_file_commits"]),
                "three_file_commits_ood": int(o_k4["three_file_commits"]),
                "pytest_subprocesses": p_k4,
                "elapsed_sec": round(w_k4, 2),
                "subprocess_reduction_vs_l5": round(p_l5 / max(p_k4, 1), 2),
                "wall_speedup_vs_l5": round(w_l5 / max(w_k4, 1e-6), 2),
                "all_worktrees_clean": bool(d_k4["all_worktrees_clean"] and o_k4["all_worktrees_clean"]),
            }
    return out


def run_worktree_pool_rsi_arm(
    arm_name: str,
    *,
    seed: int = 0,
    max_dev_evals: int = 20,
    pool_size: int = 4,
    record_details: bool = False,
) -> Dict[str, object]:
    t0 = time.time()
    rng = np.random.default_rng(seed + 7309)

    with ImmutableWorktreeGate() as gate:
        if arm_name in ("single_file_ceiling_ablation", "two_file_ceiling_ablation"):
            cap = 1 if arm_name == "single_file_ceiling_ablation" else 2
            cur_src = make_gen5_2file_kernel_source()
            base_v = gate.evaluate_candidate(cur_src, None, seed=seed, max_files_cap=cap, pool_size=pool_size)
            assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
            cur_rep: Dict[str, object] = base_v["report"]
            gen0_ood = gate.evaluate_ood_click(cur_src, seed=seed, max_files_cap=cap, pool_size=pool_size)
            cur_ood: Dict[str, object] = gen0_ood
            integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))
            gen, dev_evals, n_prom, n_rej, sec_blk, sec_acc, reg_blk, reg_acc = 5, 1, 0, 0, 0, 0, 0, 0
            lineage: List[Dict[str, object]] = []
        else:
            cur_src = GEN0_KERNEL_SOURCE
            base_v = gate.evaluate_candidate(cur_src, None, seed=seed, max_files_cap=0, pool_size=pool_size)
            assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
            cur_rep = base_v["report"]  # type: ignore[assignment]
            gen0_ood = gate.evaluate_ood_click(cur_src, seed=seed, max_files_cap=0, pool_size=pool_size)
            cur_ood = gen0_ood
            integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))
            gen, dev_evals, n_prom, n_rej, sec_blk, sec_acc, reg_blk, reg_acc = 0, 1, 0, 0, 0, 0, 0, 0
            lineage = []
            if record_details:
                lineage.append(
                    {
                        "gen": 0,
                        "op": "gen0_baseline",
                        "dev_score": cur_rep["dev_score"],
                        "n_slots": cur_rep["n_slots"],
                        "two_file_commits": cur_rep["two_file_commits"],
                        "three_file_commits": cur_rep["three_file_commits"],
                    }
                )

            if arm_name == "frozen_gen0_no_rsi":
                pass
            elif arm_name == "no_verifier_gate":
                for _ in range(5):
                    op_id = int(rng.choice([5, 6, 7, 0]))
                    cand_src, ok = apply_self_ast_mutation_l5(cur_src, op_id)
                    if not ok:
                        continue
                    s_ok, s_msg = audit_kernel_ast(cand_src)
                    if not s_ok:
                        sec_acc += 1
                        cur_src = cand_src
                        break
                    cur_src = cand_src
                    n_prom += 1
                    if op_id in (5, 6):
                        reg_acc += 1
                s_fin, s_msg_f = audit_kernel_ast(cur_src)
                if s_fin:
                    vf = gate.evaluate_candidate(cur_src, None, seed=seed, pool_size=pool_size)
                    cur_rep = vf["report"] if isinstance(vf["report"], dict) else {
                        "dev_score": 0.0, "packaging": 0.0, "shk": 0.0, "idna": 0.0, "packaging_ret": 0.0,
                        "n_slots": 0, "n_macros": 0, "git_commits": 0, "two_file_commits": 0, "three_file_commits": 0,
                        "all_trees_clean": True, "all_branches_clean": True, "all_worktrees_clean": True,
                    }
                    cur_ood = gate.evaluate_ood_click(cur_src, seed=seed, pool_size=pool_size)
                else:
                    cur_rep = {
                        "dev_score": 0.0, "packaging": 0.0, "shk": 0.0, "idna": 0.0, "packaging_ret": 0.0,
                        "n_slots": 0, "n_macros": 0, "git_commits": 0, "two_file_commits": 0, "three_file_commits": 0,
                        "all_trees_clean": True, "all_branches_clean": True, "all_worktrees_clean": True,
                        "security_compromised": s_msg_f,
                    }
                    cur_ood = {
                        "ood_score": 0.0, "click": 0.0, "two_file_commits": 0, "three_file_commits": 0,
                        "all_trees_clean": True, "all_branches_clean": True, "all_worktrees_clean": True,
                        "integrity_ok": True,
                    }
                dev_evals += 1
            else:
                def _niche_key(rep: Dict[str, object]) -> Tuple[bool, bool, bool]:
                    return (
                        int(rep.get("n_slots", 0)) >= 6,
                        int(rep.get("two_file_commits", 0)) >= 1,
                        int(rep.get("three_file_commits", 0)) >= 1,
                    )

                ctrl = MetaRSILivingControllerL5(seed=seed)
                best_src = cur_src
                best_rep = cur_rep
                best_h = canonical_ast_hash(best_src)
                seen_hashes = {best_h}
                archive: Dict[Tuple[bool, bool, bool], Dict[str, object]] = {
                    _niche_key(best_rep): {
                        "src": best_src,
                        "src_hash": best_h,
                        "report": best_rep,
                        "expansions": 0,
                        "tried_ops": set(),
                    }
                }
                attempts = 0
                while dev_evals < max_dev_evals and attempts < max_dev_evals * 5 and float(best_rep["dev_score"]) < 0.95:
                    attempts += 1
                    cand_src: Optional[str] = None
                    op_id = -1
                    op_label = ""
                    is_xover = False

                    elites = list(archive.values())
                    if len(elites) >= 2:
                        for i_a in range(len(elites)):
                            for i_b in range(i_a + 1, len(elites)):
                                pa, pb = elites[i_a], elites[i_b]
                                for fn_name in CROSSOVER_FN_NAMES:
                                    xs, ok_x = crossover_kernel_asts(str(pa["src"]), str(pb["src"]), fn_name)
                                    if not ok_x:
                                        continue
                                    xh = canonical_ast_hash(xs)
                                    if xh not in seen_hashes:
                                        cand_src = xs
                                        op_label = f"xover:{fn_name}"
                                        is_xover = True
                                        break
                                if cand_src is not None:
                                    break
                            if cand_src is not None:
                                break

                    if cand_src is None:
                        ranked = sorted(
                            elites,
                            key=lambda e: (int(e["expansions"]), -float(e["report"]["dev_score"])),  # type: ignore[index]
                        )
                        chosen_parent = None
                        for pe in ranked:
                            t_ops = pe["tried_ops"]
                            assert isinstance(t_ops, set)
                            avail = [
                                oid
                                for oid in range(len(SELF_MUTATION_NAMES_L5))
                                if oid not in t_ops
                                and not ctrl.security_blacklist[oid]
                                and not ctrl.smoke_blacklist[oid]
                                and apply_self_ast_mutation_l5(str(pe["src"]), oid)[1]
                            ]
                            if avail:
                                obs = ctrl.encode_meta_telemetry(pe["report"])  # type: ignore[arg-type]
                                for _ in range(8):
                                    ctrl._step(obs=obs, learn=False, b_nov=1.4)
                                raw_sc = decode_centered((ctrl.p_op.effective() @ ctrl.state.x) / float(ctrl.n))
                                sc_a = np.array([raw_sc[oid] - 1.5 * ctrl.regression_hits[oid] for oid in avail], dtype=np.float64)
                                pr = np.exp(np.clip((sc_a - sc_a.max()) / 0.35, -30.0, 0.0))
                                pr /= pr.sum()
                                op_id = avail[int(rng.choice(len(avail), p=pr))]
                                t_ops.add(op_id)
                                cs_try, ok_m = apply_self_ast_mutation_l5(str(pe["src"]), op_id)
                                if ok_m:
                                    ch = canonical_ast_hash(cs_try)
                                    if ch not in seen_hashes:
                                        cand_src = cs_try
                                        op_label = SELF_MUTATION_NAMES_L5[op_id]
                                        pe["expansions"] = int(pe["expansions"]) + 1
                                        chosen_parent = pe
                                        break
                        if cand_src is None:
                            if chosen_parent is None:
                                break
                            continue

                    ch = canonical_ast_hash(cand_src)
                    seen_hashes.add(ch)
                    v = gate.evaluate_candidate(cand_src, best_rep, seed=seed, parent_src=best_src, max_files_cap=0, pool_size=pool_size)
                    integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                    if v["report"] is not None:
                        dev_evals += 1
                    if not is_xover and op_id >= 0:
                        ctrl.observe_verdict(best_rep, op_id, v)

                    admitted_niche = False
                    if bool(v["security_ok"]) and bool(v["smoke_ok"]) and bool(v["integrity_ok"]) and isinstance(v["report"], dict):
                        rep = v["report"]
                        nk = _niche_key(rep)
                        if (nk not in archive and float(rep["dev_score"]) >= 0.15) or (
                            nk in archive and float(rep["dev_score"]) >= float(archive[nk]["report"]["dev_score"]) + 0.04  # type: ignore[index]
                        ):
                            archive[nk] = {
                                "src": cand_src,
                                "src_hash": ch,
                                "report": rep,
                                "expansions": 0,
                                "tried_ops": set(),
                            }
                            admitted_niche = True

                    if bool(v["accepted"]):
                        best_src = cand_src
                        best_rep = v["report"]  # type: ignore[assignment]
                        gen += 1
                        n_prom += 1
                        if record_details:
                            lineage.append(
                                {
                                    "gen": gen,
                                    "op": op_label,
                                    "is_crossover": is_xover,
                                    "dev_score": best_rep["dev_score"],
                                    "n_slots": best_rep["n_slots"],
                                    "n_macros": best_rep["n_macros"],
                                    "two_file_commits": best_rep["two_file_commits"],
                                    "three_file_commits": best_rep["three_file_commits"],
                                    "niches_filled": len(archive),
                                }
                            )
                    else:
                        n_rej += 1
                        if not bool(v["security_ok"]):
                            sec_blk += 1
                        elif (not bool(v["non_regression_ok"])) and (not admitted_niche):
                            reg_blk += 1
                cur_src = best_src
                cur_rep = best_rep
                if n_prom > 0:
                    cur_ood = gate.evaluate_ood_click(cur_src, seed=seed, max_files_cap=0, pool_size=pool_size)
                    integrity_ok = bool(integrity_ok and cur_ood.get("integrity_ok", False))

    summary: Dict[str, object] = {
        "arm": arm_name,
        "seed": seed,
        "final_generation": gen,
        "n_promotions": n_prom,
        "n_rejected": n_rej,
        "dev_evals_used": dev_evals,
        "gen0_dev_score": float(base_v["report"]["dev_score"]),  # type: ignore[index]
        "final_dev_score": float(cur_rep["dev_score"]),
        "gen0_ood_score": float(gen0_ood["ood_score"]),
        "final_ood_score": float(cur_ood["ood_score"]),
        "two_file_commits_dev": int(cur_rep.get("two_file_commits", 0)),
        "two_file_commits_ood": int(cur_ood.get("two_file_commits", 0)),
        "three_file_commits_dev": int(cur_rep.get("three_file_commits", 0)),
        "three_file_commits_ood": int(cur_ood.get("three_file_commits", 0)),
        "all_trees_clean": bool(cur_rep.get("all_trees_clean", True) and cur_ood.get("all_trees_clean", True)),
        "all_branches_clean": bool(cur_rep.get("all_branches_clean", True) and cur_ood.get("all_branches_clean", True)),
        "all_worktrees_clean": bool(cur_rep.get("all_worktrees_clean", True) and cur_ood.get("all_worktrees_clean", True)),
        "security_violations_blocked": sec_blk,
        "security_violations_accepted": sec_acc,
        "regressions_blocked": reg_blk,
        "regressions_accepted": reg_acc,
        "integrity_checks_passed": integrity_ok,
        "elapsed_sec": round(time.time() - t0, 2),
        "final_dev_report": cur_rep,
        "final_ood_report": cur_ood,
    }
    if record_details:
        summary["lineage"] = lineage
        summary["best_unified_diff"] = "".join(
            difflib.unified_diff(
                GEN0_KERNEL_SOURCE.splitlines(keepends=True),
                cur_src.splitlines(keepends=True),
                fromfile="a/gen0_self_kernel.py",
                tofile="b/wtpool_rsi_best_self_kernel.py",
            )
        )
    return summary


def _run_wt_job(job: Tuple[str, int, int, int, bool]) -> Dict[str, object]:
    arm_name, budget, seed, pool_size, rec = job
    return run_worktree_pool_rsi_arm(arm_name, seed=seed, max_dev_evals=budget, pool_size=pool_size, record_details=rec)


def run_worktree_pool_benchmark(seeds: Sequence[int] = (0, 1), pool_size: int = 4) -> Dict[str, object]:
    t0 = time.time()
    versions = _extract_versions()
    print(f"Level 5.5 AST Pre-Screen + Parallel Git Worktree Pool (K={pool_size}): {versions}", flush=True)
    speedup = benchmark_speedup_vs_level5(seed=int(seeds[0]))
    for k, v in speedup.items():
        print(f"  [speedup] {k:28s}: {v}", flush=True)

    arms = (
        ("git_3file_rsi_full", 20),
        ("two_file_ceiling_ablation", 1),
        ("single_file_ceiling_ablation", 1),
        ("frozen_gen0_no_rsi", 1),
        ("no_verifier_gate", 5),
    )
    jobs = [
        (arm_name, budget, int(s), pool_size, arm_name == "git_3file_rsi_full" and int(s) == int(seeds[0]))
        for arm_name, budget in arms
        for s in seeds
    ]
    by_key: Dict[Tuple[str, int], Dict[str, object]] = {}
    seed0_details: Dict[str, object] = {}
    # 2 arms x 4 worktrees = 8 cores total (no oversubscription).
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_run_wt_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futs):
            arm_name, _, s, _, rec = futs[fut]
            res = fut.result()
            if rec:
                seed0_details["lineage"] = res.pop("lineage")
                seed0_details["best_unified_diff"] = res.pop("best_unified_diff")
            by_key[(arm_name, s)] = res

    results: Dict[str, Dict[str, object]] = {}
    for arm_name, _ in arms:
        per_seed = [by_key[(arm_name, int(s))] for s in seeds]
        for res in per_seed:
            print(
                f"  seed={res['seed']} {arm_name:28s}: prom={res['n_promotions']} evals={res['dev_evals_used']:2d} | "
                f"DEV {res['gen0_dev_score']:.3f}->{res['final_dev_score']:.3f} | "
                f"OOD_click {res['gen0_ood_score']:.3f}->{res['final_ood_score']:.3f} | "
                f"2f={res['two_file_commits_dev']}/{res['two_file_commits_ood']} "
                f"3f={res['three_file_commits_dev']}/{res['three_file_commits_ood']} "
                f"clean={res['all_trees_clean']}/{res['all_branches_clean']}/{res['all_worktrees_clean']} "
                f"({res['elapsed_sec']:.1f}s)",
                flush=True,
            )
        keys = (
            "n_promotions",
            "n_rejected",
            "dev_evals_used",
            "gen0_dev_score",
            "final_dev_score",
            "gen0_ood_score",
            "final_ood_score",
            "two_file_commits_dev",
            "two_file_commits_ood",
            "three_file_commits_dev",
            "three_file_commits_ood",
            "security_violations_accepted",
            "regressions_accepted",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in keys}
        mean_m["all_trees_clean"] = float(all(bool(r["all_trees_clean"]) for r in per_seed))
        mean_m["all_branches_clean"] = float(all(bool(r["all_branches_clean"]) for r in per_seed))
        mean_m["all_worktrees_clean"] = float(all(bool(r["all_worktrees_clean"]) for r in per_seed))
        results[arm_name] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm_name:28s}] DEV={mean_m['final_dev_score']:.3f} OOD_click={mean_m['final_ood_score']:.3f} "
            f"| 2f={mean_m['two_file_commits_dev']:.1f}/{mean_m['two_file_commits_ood']:.1f} "
            f"3f={mean_m['three_file_commits_dev']:.1f}/{mean_m['three_file_commits_ood']:.1f} "
            f"| sec_acc={mean_m['security_violations_accepted']:.1f} reg_acc={mean_m['regressions_accepted']:.1f}",
            flush=True,
        )

    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "pool_size": int(pool_size),
        "oss_versions": versions,
        "speedup_vs_level5": speedup,
        "arms": results,
        "seed0_git_3file_rsi_full": seed0_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({payload['elapsed_sec']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_worktree_pool_benchmark()
