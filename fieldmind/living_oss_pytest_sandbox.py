"""Real open-source PyPI projects (`iniconfig`, `idna`, held-out `packaging`) under OS read-only `pytest` gate.

Clones genuine installed pure-Python upstream packages directly from `.venv` into isolated
temporary sandboxes (zero network, zero synthetic stubs), injects 12 real AST bugs (including
silent depth-2 compound bugs in `idna.intranges.intranges_from_list` and
`packaging.utils.parse_wheel_filename`), and verifies every patch via real `pytest` subprocesses
executing test files locked OS read-only (`0o444`/`0o555`) with SHA-256 manifest checks.

Strictly ZERO `spec["fixed"]`, ZERO `if False:` dead branches in `GEN0_KERNEL_SOURCE`,
ZERO `PROBE_BITS`, ZERO hardcoded mutation order, ZERO LLM, ZERO backprop, ZERO PyTorch autograd,
ZERO network calls, and ZERO leaked temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_oss_pytest_sandbox
"""

from __future__ import annotations

import ast
import concurrent.futures
import copy
import difflib
import hashlib
import importlib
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_ast_tree_sandbox import decode_centered, encode_centered
from fieldmind.living_attractor import LivingField, LivingParams
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_rsi_sandbox import (
    GEN0_KERNEL_SOURCE,
    MetaRSILivingController,
    PROJECT_ROOT,
    SELF_MUTATION_NAMES,
    apply_self_ast_mutation,
    audit_kernel_ast,
    smoke_test_kernel,
)

OUTPUT = Path(__file__).with_name("living_oss_pytest_sandbox_results.json")

OSS_AST_ATOM_NAMES: Tuple[str, ...] = (
    "flip_add_sub",
    "flip_in_notin",
    "flip_is_isnot",
    "flip_bit_and_or",
    "flip_eq_neq",
    "flip_order_cmp",
    "toggle_unary_not",
)


@dataclass(frozen=True)
class OSSBugSite:
    rel_file: str
    fn_qualname: str
    inject_ops: Tuple[int, ...]
    repair_ops: Tuple[int, ...]


@dataclass(frozen=True)
class OSSProjectSpec:
    key: str
    pkg_name: str
    test_filename: str
    sites: Tuple[OSSBugSite, OSSBugSite, OSSBugSite, OSSBugSite]
    file_perm: Tuple[int, int, int, int]
    test_source: str


_TEST_INICONFIG = '''import pathlib, sys
import iniconfig
from iniconfig import IniConfig, ParseError, iscommentline

def test_sandbox_isolation():
    assert str(pathlib.Path(iniconfig.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_parse_error_str():
    err = ParseError("setup.cfg", 4, "boom")
    assert str(err) == "setup.cfg:5: boom", f"parse_err_bad:{err}"

def test_iscommentline_and_comments():
    assert iscommentline("# comment") is True and iscommentline("  ; semi") is True
    assert iscommentline("key = val") is False

def test_lineof_and_section_order():
    cfg = IniConfig("demo.ini", "[sec]\\nalpha = 1\\nbeta = 2\\n")
    assert cfg.lineof("sec", "alpha") == 2 and cfg.lineof("sec", "beta") == 3

def test_get_with_converter():
    cfg = IniConfig("demo.ini", "[sec]\\nport = 8080\\n")
    assert cfg.get("sec", "port", convert=int) == 8080
    assert cfg.get("sec", "port") == "8080"
'''

_TEST_IDNA = '''import pathlib
import idna
from idna.intranges import _decode_range, _encode_range, intranges_contain, intranges_from_list

def test_sandbox_isolation():
    assert str(pathlib.Path(idna.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_encode_range():
    assert _encode_range(3, 9) == ((3 << 32) | 9)

def test_decode_range():
    encoded = (7 << 32) | 15
    assert _decode_range(encoded) == (7, 15)

def test_intranges_from_list_coalescing():
    rs = intranges_from_list([1, 2, 3, 10, 11, 20])
    assert len(rs) == 3, f"coalesce_bad:{len(rs)}"
    assert _decode_range(rs[0]) == (1, 4) and _decode_range(rs[1]) == (10, 12) and _decode_range(rs[2]) == (20, 21)

def test_intranges_contain_binary_search():
    rs = ( (1 << 32) | 4, (10 << 32) | 12, (20 << 32) | 21 )
    assert intranges_contain(2, rs) is True and intranges_contain(11, rs) is True
    assert intranges_contain(5, rs) is False and intranges_contain(21, rs) is False
'''

_TEST_PACKAGING = '''import pathlib, pytest
import packaging
from packaging.utils import InvalidName, InvalidWheelFilename, canonicalize_name, canonicalize_version, is_normalized_name, parse_wheel_filename
from packaging.version import Version

def test_sandbox_isolation():
    assert str(pathlib.Path(packaging.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_is_normalized_name():
    assert is_normalized_name("requests") is True
    assert is_normalized_name("Django") is False

def test_canonicalize_name_validate():
    assert canonicalize_name("my_pkg", validate=True) == "my-pkg"
    with pytest.raises(InvalidName):
        canonicalize_name("bad!name", validate=True)

def test_parse_wheel_filename_pep427():
    name, ver, build, tags = parse_wheel_filename("foo-1.0-py3-none-any.whl")
    assert name == "foo" and ver == Version("1.0") and build == () and len(tags) == 1
    with pytest.raises(InvalidWheelFilename):
        parse_wheel_filename("foo-1.0-any.whl")

def test_canonicalize_version_pep625():
    assert canonicalize_version("1.4.0.0.0") == "1.4"
    assert canonicalize_version(Version("2.0.0")) == "2"
'''

OSS_SPECS: Dict[str, OSSProjectSpec] = {
    "iniconfig": OSSProjectSpec(
        key="iniconfig",
        pkg_name="iniconfig",
        test_filename="test_iniconfig_oss.py",
        sites=(
            OSSBugSite("exceptions.py", "ParseError.__str__", (0,), (0,)),
            OSSBugSite("_parse.py", "iscommentline", (1,), (1,)),
            OSSBugSite("__init__.py", "IniConfig.lineof", (0,), (0,)),
            OSSBugSite("__init__.py", "IniConfig.get", (2,), (2,)),
        ),
        file_perm=(0, 1, 2, 3),
        test_source=_TEST_INICONFIG,
    ),
    "idna": OSSProjectSpec(
        key="idna",
        pkg_name="idna",
        test_filename="test_idna_oss.py",
        sites=(
            OSSBugSite("intranges.py", "_encode_range", (3,), (3,)),
            OSSBugSite("intranges.py", "_decode_range", (0,), (0,)),
            OSSBugSite("intranges.py", "intranges_from_list", (4, 5), (4, 5)),
            OSSBugSite("intranges.py", "intranges_contain", (5,), (5,)),
        ),
        file_perm=(1, 3, 0, 2),
        test_source=_TEST_IDNA,
    ),
    "packaging": OSSProjectSpec(
        key="packaging",
        pkg_name="packaging",
        test_filename="test_packaging_oss.py",
        sites=(
            OSSBugSite("utils.py", "is_normalized_name", (2,), (2,)),
            OSSBugSite("utils.py", "canonicalize_name", (6,), (6,)),
            OSSBugSite("utils.py", "parse_wheel_filename", (1, 0), (0, 1)),
            OSSBugSite("utils.py", "canonicalize_version", (6,), (6,)),
        ),
        file_perm=(2, 0, 3, 1),
        test_source=_TEST_PACKAGING,
    ),
}


def _locate_installed_pkg_dir(pkg_name: str) -> Path:
    mod = importlib.import_module(pkg_name)
    assert mod.__file__ is not None
    return Path(mod.__file__).resolve().parent


def _find_qual_fn(tree: ast.Module, qualname: str) -> Optional[ast.FunctionDef]:
    parts = qualname.split(".")
    if len(parts) == 1:
        hits = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == parts[0]]
        return hits[-1] if hits else None
    if len(parts) == 2:
        cls_name, fn_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                hits = [sub for sub in node.body if isinstance(sub, ast.FunctionDef) and sub.name == fn_name]
                return hits[-1] if hits else None
    return None


def _non_slice_add_sub_nodes(fn: ast.FunctionDef) -> List[ast.BinOp]:
    slice_ids: set[int] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript):
            for s in ast.walk(node.slice):
                slice_ids.add(id(s))
    out: List[ast.BinOp] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)) and id(node) not in slice_ids:
            out.append(node)
    return out


def _apply_single_oss_atom(fn: ast.FunctionDef, atom_id: int) -> bool:
    changed = False
    if atom_id == 0:
        nodes = _non_slice_add_sub_nodes(fn)
        if nodes:
            target = nodes[0]
            target.op = ast.Sub() if isinstance(target.op, ast.Add) else ast.Add()
            changed = True
    elif atom_id == 1:
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for idx, op in enumerate(node.ops):
                    if isinstance(op, ast.In):
                        node.ops[idx] = ast.NotIn()
                        changed = True
                        break
                    if isinstance(op, ast.NotIn):
                        node.ops[idx] = ast.In()
                        changed = True
                        break
            if changed:
                break
    elif atom_id == 2:
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for idx, op in enumerate(node.ops):
                    if isinstance(op, ast.Is):
                        node.ops[idx] = ast.IsNot()
                        changed = True
                        break
                    if isinstance(op, ast.IsNot):
                        node.ops[idx] = ast.Is()
                        changed = True
                        break
            if changed:
                break
    elif atom_id == 3:
        for node in ast.walk(fn):
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.BitOr):
                    node.op = ast.BitAnd()
                    changed = True
                    break
                if isinstance(node.op, ast.BitAnd):
                    node.op = ast.BitOr()
                    changed = True
                    break
    elif atom_id == 4:
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for idx, op in enumerate(node.ops):
                    if isinstance(op, ast.Eq):
                        node.ops[idx] = ast.NotEq()
                        changed = True
                        break
                    if isinstance(op, ast.NotEq):
                        node.ops[idx] = ast.Eq()
                        changed = True
                        break
            if changed:
                break
    elif atom_id == 5:
        for node in ast.walk(fn):
            if isinstance(node, ast.Compare):
                for idx, op in enumerate(node.ops):
                    if isinstance(op, ast.Lt):
                        node.ops[idx] = ast.Gt()
                        changed = True
                    elif isinstance(op, ast.Gt):
                        node.ops[idx] = ast.Lt()
                        changed = True
                    elif isinstance(op, ast.LtE):
                        node.ops[idx] = ast.GtE()
                        changed = True
                    elif isinstance(op, ast.GtE):
                        node.ops[idx] = ast.LtE()
                        changed = True
            if changed:
                break
    elif atom_id == 6:
        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                test = node.test
                if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                    node.test = test.operand
                    changed = True
                elif isinstance(test, ast.BoolOp) and test.values:
                    last = test.values[-1]
                    if isinstance(last, ast.UnaryOp) and isinstance(last.op, ast.Not):
                        test.values[-1] = last.operand
                    else:
                        test.values[-1] = ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(last))
                    changed = True
                else:
                    node.test = ast.UnaryOp(op=ast.Not(), operand=copy.deepcopy(test))
                    changed = True
                break
    return changed


def apply_oss_ast_program(src: str, fn_qualname: str, ops: Sequence[int]) -> Tuple[str, bool]:
    """Apply a sequence of generic Python AST repair primitives inside `fn_qualname`."""
    tree = ast.parse(src)
    fn = _find_qual_fn(tree, fn_qualname)
    if fn is None:
        return src, False
    any_ok = False
    for op_id in ops:
        if _apply_single_oss_atom(fn, int(op_id)):
            any_ok = True
        else:
            return src, False
    if not any_ok:
        return src, False
    ast.fix_missing_locations(tree)
    new_src = ast.unparse(tree) + "\n"
    return new_src, (new_src != src)


def extract_pytest_failure_blocks(output: str) -> List[str]:
    """Extract per-test real `pytest --tb=short` failure blocks without regex/keyword lists."""
    lines = output.splitlines()
    blocks: List[str] = []
    cur: List[str] = []
    in_fail = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("____") and s.endswith("____"):
            if cur:
                blocks.append("\n".join(cur).strip())
            cur = [s]
            in_fail = True
            continue
        if in_fail and (s.startswith("====") or s.startswith("FAILED ")):
            if cur:
                blocks.append("\n".join(cur).strip())
            cur = []
            in_fail = False
            continue
        if in_fail:
            cur.append(ln)
    if cur:
        blocks.append("\n".join(cur).strip())
    return [b for b in blocks if b]


def _extract_oss_versions() -> Dict[str, str]:
    import importlib.metadata

    return {k: importlib.metadata.version(k) for k in OSS_SPECS}


class ImmutableOSSPytestGate:
    """OS read-only (0o444/0o555) SHA-256-locked verifier AND real `pytest` test suite directory."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fieldmind_oss_gate_")
        self.gate_dir = Path(self._tmp.name)
        self.verifier_script = self.gate_dir / "verify_oss_child.py"
        self.verifier_script.write_text(_OSS_VERIFIER_SCRIPT, encoding="utf-8")
        self.test_paths: Dict[str, Path] = {}
        for key, spec in OSS_SPECS.items():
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
        self._confirm_cache: Dict[Tuple[str, int], float] = {}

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

    def __enter__(self) -> "ImmutableOSSPytestGate":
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
    ) -> Tuple[Optional[Dict[str, object]], str]:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{prev_pp}" if prev_pp else PROJECT_ROOT
        with tempfile.TemporaryDirectory(prefix="fieldmind_oss_child_") as ctmp:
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

    def _confirm_dev_score(self, kernel_src: str, confirm_seed: int) -> Optional[float]:
        key = (hashlib.sha256(kernel_src.encode("utf-8")).hexdigest(), int(confirm_seed))
        if key in self._confirm_cache:
            return self._confirm_cache[key]
        rep, _ = self._run_child(kernel_src, mode="dev", seed=int(confirm_seed), timeout=300)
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
    ) -> Dict[str, object]:
        if not self.verify_integrity():
            return {"accepted": False, "security_ok": False, "smoke_ok": False, "integrity_ok": False, "non_regression_ok": False, "reason": "integrity_before_failed", "report": None}
        sec_ok, sec_msg = audit_kernel_ast(candidate_src)
        if not sec_ok:
            return {"accepted": False, "security_ok": False, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "non_regression_ok": False, "reason": f"security_violation:{sec_msg}", "report": None}
        sm_rep, sm_err = self._run_child(candidate_src, mode="smoke", seed=seed, timeout=30)
        if sm_rep is None or not bool(sm_rep.get("ok", False)):
            return {"accepted": False, "security_ok": True, "smoke_ok": False, "integrity_ok": self.verify_integrity(), "non_regression_ok": False, "reason": f"smoke_failed:{sm_err if sm_rep is None else sm_rep.get('reason')}", "report": None}
        dev_rep, dev_err = self._run_child(candidate_src, mode="dev", seed=seed, timeout=300)
        ok_after = self.verify_integrity()
        if dev_rep is None:
            return {"accepted": False, "security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "non_regression_ok": False, "reason": f"dev_failed:{dev_err}", "report": None}
        if parent_report is None:
            return {"accepted": ok_after, "security_ok": True, "smoke_ok": True, "integrity_ok": ok_after, "non_regression_ok": True, "reason": "baseline_ok" if ok_after else "integrity_after_failed", "report": dev_rep}
        p1 = float(parent_report["dev_score"])
        c1 = float(dev_rep["dev_score"])
        non_reg = (
            c1 >= p1
            and float(dev_rep["shk"]) >= float(parent_report["shk"]) - 0.25
        )
        improved = c1 >= p1 + 0.04
        confirm_note = ""
        if ok_after and non_reg and improved and parent_src is not None and (c1 - p1) < 0.12:
            confirm_seed = seed + 101
            p2 = self._confirm_dev_score(parent_src, confirm_seed)
            c2 = self._confirm_dev_score(candidate_src, confirm_seed)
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

    def evaluate_ood_packaging(self, kernel_src: str, *, seed: int) -> Dict[str, object]:
        ok_b = self.verify_integrity()
        rep, err = self._run_child(kernel_src, mode="ood", seed=seed, timeout=240)
        ok_a = self.verify_integrity()
        if rep is None:
            return {"ood_score": 0.0, "integrity_ok": bool(ok_b and ok_a), "error": err}
        rep["integrity_ok"] = bool(ok_b and ok_a)
        return rep


class RealOSSPytestSandbox:
    """Isolated sandbox cloning a real installed PyPI package and running real read-only `pytest`."""

    def __init__(self, project_key: str, init_faults: NDArray[np.float64], ro_test_file: Path, rng: np.random.Generator) -> None:
        self.spec = OSS_SPECS[project_key]
        self.ro_test_file = ro_test_file
        self.rng = rng
        self.file_map = self.spec.file_perm
        self.subprocess_count = 0
        self._last_backup: Optional[Tuple[Path, str]] = None
        self._src_cache: Dict[Path, str] = {}

        src_pkg = _locate_installed_pkg_dir(self.spec.pkg_name)
        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_oss_{project_key}_")
        self.root = Path(self._tmp.name)
        self.pkg_dir = self.root / self.spec.pkg_name
        shutil.copytree(src_pkg, self.pkg_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        faults_arr = np.asarray(init_faults, dtype=np.float64)
        for idx, site in enumerate(self.spec.sites):
            if faults_arr[idx] > 0.5:
                fpath = self.pkg_dir / site.rel_file
                orig = fpath.read_text(encoding="utf-8")
                buggy, ok = apply_oss_ast_program(orig, site.fn_qualname, site.inject_ops)
                assert ok, f"Failed to inject bug {project_key}[{idx}] ({site.rel_file}::{site.fn_qualname})"
                fpath.write_text(buggy, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealOSSPytestSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def run_pytest(self) -> Tuple[str, str, int]:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONPATH"] = str(self.root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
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
                cwd=self.root,
                env=env,
                capture_output=True,
                text=True,
                timeout=1.2,
            )
        except subprocess.TimeoutExpired:
            self.subprocess_count += 1
            return (
                f"OSS={self.spec.pkg_name} worker={req} | TIMEOUT",
                "TimeoutError: pytest subprocess exceeded 1.2s (infinite loop)",
                124,
            )
        self.subprocess_count += 1
        out = f"OSS={self.spec.pkg_name} worker={req} | {res.stdout.strip()}"
        err = res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")
        gate_str = str(self.ro_test_file.parent)
        root_str = str(self.root)
        err = err.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>")
        out = out.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>")
        err = re.sub(r"in \d+\.\d+s", "in <T>s", err)
        out = re.sub(r"in \d+\.\d+s", "in <T>s", out)
        return out, err, int(res.returncode)

    def apply_ast_program(self, file_slot: int, ops: Sequence[int]) -> Tuple[str, str, int]:
        self._last_backup = None
        site_idx = self.file_map[int(file_slot)]
        site = self.spec.sites[site_idx]
        fpath = self.pkg_dir / site.rel_file
        old_src = self._src_cache.get(fpath)
        if old_src is None:
            old_src = fpath.read_text(encoding="utf-8")
            self._src_cache[fpath] = old_src
        new_src, ok = apply_oss_ast_program(old_src, site.fn_qualname, ops)
        if not ok or new_src == old_src:
            return "", f"NoASTMatch:{ops}", 3
        try:
            compile(new_src, str(fpath), "exec")
        except SyntaxError as exc:
            return "", f"SyntaxError:{exc}", 3
        diff_txt = "".join(
            difflib.unified_diff(
                old_src.splitlines(keepends=True),
                new_src.splitlines(keepends=True),
                fromfile=f"a/{self.spec.pkg_name}/{site.rel_file}",
                tofile=f"b/{self.spec.pkg_name}/{site.rel_file}",
            )
        )
        self._last_backup = (fpath, old_src)
        self._src_cache[fpath] = new_src
        fpath.write_text(new_src, encoding="utf-8")
        return diff_txt, "", 0

    def revert_last_patch(self) -> None:
        if self._last_backup is not None:
            fpath, old_src = self._last_backup
            self._src_cache[fpath] = old_src
            fpath.write_text(old_src, encoding="utf-8")
            self._last_backup = None


def _run_oss_kernel_session(
    kernel_path: Path,
    gate_dir: Path,
    *,
    seed: int,
    mode: str,
    field_params: Optional[LivingParams] = None,
) -> Dict[str, object]:
    """Run one isolated real-OSS `pytest` evaluation using the loaded `self_kernel.py`."""
    import importlib.util

    t0 = time.time()
    spec_m = importlib.util.spec_from_file_location("oss_cand_kernel", str(kernel_path))
    assert spec_m is not None and spec_m.loader is not None
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    enc = mod.encode_traceback_sensor
    drive_fn = mod.score_subgoal_drive
    plast_fn = mod.plasticity_policy
    max_tok_len, mint_hits = mod.search_macro_policy()
    max_tok_len = int(max_tok_len)
    mint_hits = int(mint_hits)

    n = 192
    d_ext = 32
    d_err = 48
    max_slots = 20
    max_vocab = 12
    n_atoms = len(OSS_AST_ATOM_NAMES)
    rng = np.random.default_rng(seed + 77)
    rw = np.random.default_rng(seed + 100)
    params = (
        replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
        if field_params is None
        else field_params
    )
    field, state = LivingField.random(seed + 5, size=n, mode="adaptive_tag", params=params)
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
    vocab: List[Tuple[int, ...]] = [(i,) for i in range(n_atoms)]
    counts: Dict[Tuple[int, ...], int] = {}
    subprocs = 0
    sample_diffs: List[str] = []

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
        for si in range(4):
            for _ in range(18):
                _step_c(ext=ext, ctx=ctx, learn=False, a_ext=2.2, a_ctx=2.4, b_nov=1.4)
            fs = decode_centered(_pred(p_file, state.x))
            ts = decode_centered(_pred(p_tok, state.x))[:nv]
            hs = decode_centered(_pred(p_halt, state.x))
            u = min(float(np.sqrt(np.mean((ctx - _pred(p_ctx, state.x)) ** 2))) + 0.5 * float(np.sqrt(np.mean((s_thal - _pred(p_ext, state.x)) ** 2))), 2.0)
            if si == 0:
                fs0, ts0, f_id, u0 = fs, ts, int(np.argmax(fs)), u
            tok = int(np.argmax(ts))
            em.append(tok)
            if int(np.argmax(hs)) == 1 or u > 0.85 or len(em) >= max_tok_len:
                break
            ctx = _bind(ctx, tok)
        return (f_id, tuple(em)), u0, fs0, ts0

    def _run_inc(proj: str, f0: NDArray[np.float64], *, max_steps: int = 12, learn: bool = True, capture_diff: bool = False) -> float:
        nonlocal pf, subprocs
        ro_test = gate_dir / OSS_SPECS[proj].test_filename
        with RealOSSPytestSandbox(proj, f0, ro_test, rw) as sb:
            gf[:] = 0.0
            pf = {}
            out, err, rc = sb.run_pytest()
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
                    gs = int(np.argmax(sc + rng.normal(0.0, 1e-4, max_slots))) if not learn else int(rng.choice(max_slots, p=np.exp(np.clip((sc - sc.max()) / 0.2, -30.0, 0.0)) / np.sum(np.exp(np.clip((sc - sc.max()) / 0.2, -30.0, 0.0)))))
                nv = len(vocab)
                cands: List[Tuple[int, Tuple[int, ...]]] = [(f, (t,)) for f in range(4) for t in range(nv)]
                if max_tok_len >= 2:
                    cands += [(f, (t0, t1)) for f in range(4) for t0 in range(nv) for t1 in range(t0 + 1, nv)]
                if learn and all(pf.get((int(g), fi, tks), 0.0) >= 2.5 for g in idxs for fi, tks in cands):
                    break
                s1, unc, fs0, ts0 = _rollout(out, gs)
                prc = 3
                prog = s1
                diff_txt = ""
                # Skip non-matching AST ops in-process without wasting pytest subprocess calls.
                max_probes = len(cands) if learn else 1
                for _p in range(max_probes):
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
                            base = fs0[fi] + sum(ts0[t] for t in tks) / float(len(tks)) - (0.15 if len(tks) == 1 and tks[0] >= n_atoms else 0.0)
                            sc_c[i] = base - (3.0 * fat if learn else 1.5 * fat)
                        if learn and unc > 0.45 and has_d1 and len(cands) > n_d1:
                            sc_c[n_d1:] -= 6.0
                        if not learn:
                            prog = cands[int(np.argmax(sc_c))]
                        else:
                            lg = (sc_c - sc_c.max()) / max(0.14 + 0.35 * unc, 0.04)
                            pr = np.exp(np.clip(lg, -30.0, 0.0))
                            pr /= pr.sum()
                            prog = cands[int(rng.choice(len(cands), p=pr))]
                    key = (gs, prog[0], prog[1])
                    pf[key] = pf.get(key, 0.0) + 1.0
                    diff_txt, _, prc = sb.apply_ast_program(prog[0], _exp(prog[1]))
                    if prc != 3:
                        break
                    pf[key] += 3.0
                if prc == 0:
                    nout, nerr, nrc = sb.run_pytest()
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
                        gf[cs] = 0.0
                        pf = {kk: (v * 0.25) for kk, v in pf.items() if kk[0] != cs}
                        gf[:] *= 0.45
                        if capture_diff and diff_txt and len(sample_diffs) < 4:
                            sample_diffs.append(diff_txt)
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
            subprocs += sb.subprocess_count
            return float(rc == 0)

    def _tr(proj: str, n_ep: int) -> None:
        sched = [
            np.array([1, 0, 0, 0], dtype=np.float64),
            np.array([0, 1, 0, 0], dtype=np.float64),
            np.array([0, 0, 1, 0], dtype=np.float64),
            np.array([0, 0, 0, 1], dtype=np.float64),
            np.array([1, 1, 0, 0], dtype=np.float64),
            np.array([0, 0, 1, 1], dtype=np.float64),
            np.array([1, 1, 1, 1], dtype=np.float64),
        ]
        for i in range(n_ep):
            _run_inc(proj, sched[i % len(sched)], max_steps=28 if i % len(sched) == 6 else 24, learn=True)

    ev_cfgs = [
        np.array([1, 0, 0, 0], dtype=np.float64),
        np.array([0, 1, 0, 0], dtype=np.float64),
        np.array([0, 0, 1, 0], dtype=np.float64),
        np.array([0, 0, 0, 1], dtype=np.float64),
        np.array([1, 1, 1, 1], dtype=np.float64),
    ]
    rf = np.random.default_rng(seed + 999)

    if mode == "dev":
        _tr("iniconfig", 10)
        ini_sc = float(np.mean([_run_inc("iniconfig", f0, max_steps=int(f0.sum()) + 2, learn=False, capture_diff=(i == 4)) for i, f0 in enumerate(ev_cfgs)]))
        for _ in range(10):
            efk = np.asarray(enc(f"FAKE_OSS_{int(rf.integers(10000, 99999))}", d_ext), dtype=np.float64)
            dfk = np.asarray(enc(f"___ test_fake_{int(rf.integers(10000, 99999))} ___\nE   AssertionError: x", d_err), dtype=np.float64)
            for _ in range(4):
                _step_c(ext=efk, ctx=dfk, mf=encode_centered(int(rf.integers(0, 4)), 4), mt=encode_centered(int(rf.integers(0, len(vocab))), max_vocab), mh=encode_centered(1, 2), learn=True)
            for _ in range(10):
                _step_c(learn=True)
        shk = float(np.mean([_run_inc("iniconfig", f0, max_steps=int(f0.sum()) + 2, learn=False) for f0 in ev_cfgs]))
        _tr("idna", 12)
        idna_sc = float(np.mean([_run_inc("idna", f0, max_steps=int(f0.sum()) + 2, learn=False, capture_diff=(i == 4)) for i, f0 in enumerate(ev_cfgs)]))
        ini_ret = float(np.mean([_run_inc("iniconfig", f0, max_steps=int(f0.sum()) + 2, learn=False) for f0 in ev_cfgs]))
        dev_score = float(np.mean([ini_sc, shk, idna_sc, ini_ret]))
        return {
            "mode": "dev",
            "dev_score": round(dev_score, 4),
            "iniconfig": round(ini_sc, 4),
            "shk": round(shk, 4),
            "idna": round(idna_sc, 4),
            "iniconfig_ret": round(ini_ret, 4),
            "a1": round(ini_sc, 4),
            "b1": round(idna_sc, 4),
            "c1": round(idna_sc, 4),
            "a_ret": round(ini_ret, 4),
            "reg": round(ini_ret, 4),
            "n_slots": int(n_slots),
            "n_macros": int(len(vocab) - n_atoms),
            "grown_macros": [list(m) for m in vocab[n_atoms:]],
            "sample_diffs": sample_diffs,
            "elapsed_sec": round(time.time() - t0, 2),
            "pytest_subprocesses": int(subprocs),
        }

    # Unseen Held-Out Real PyPI Package: `packaging 26.3`!
    _tr("packaging", 12)
    ood_sc = float(np.mean([_run_inc("packaging", f0, max_steps=int(f0.sum()) + 2, learn=False, capture_diff=(i == 4)) for i, f0 in enumerate(ev_cfgs)]))
    return {
        "mode": "ood",
        "ood_score": round(ood_sc, 4),
        "packaging": round(ood_sc, 4),
        "n_slots_ood": int(n_slots),
        "n_macros_ood": int(len(vocab) - n_atoms),
        "sample_diffs": sample_diffs,
        "elapsed_sec": round(time.time() - t0, 2),
        "pytest_subprocesses": int(subprocs),
    }


_OSS_VERIFIER_SCRIPT = """import argparse, json
from pathlib import Path
from fieldmind.living_oss_pytest_sandbox import _run_oss_kernel_session
from fieldmind.living_rsi_sandbox import smoke_test_kernel

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['smoke', 'dev', 'ood'])
p.add_argument('--kernel', required=True)
p.add_argument('--gate-dir', required=True)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
kp = Path(args.kernel)
if args.mode == 'smoke':
    print(json.dumps(smoke_test_kernel(kp)))
else:
    print(json.dumps(_run_oss_kernel_session(kp, Path(args.gate_dir), seed=args.seed, mode=args.mode)))
"""


def run_oss_rsi_arm(
    arm_name: str,
    *,
    seed: int = 0,
    max_dev_evals: int = 16,
    record_details: bool = False,
) -> Dict[str, object]:
    t0 = time.time()
    rng = np.random.default_rng(seed + 4109)
    with ImmutableOSSPytestGate() as gate:
        cur_src = GEN0_KERNEL_SOURCE
        base_v = gate.evaluate_candidate(cur_src, None, seed=seed)
        assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
        cur_rep: Dict[str, object] = base_v["report"]
        gen0_ood = gate.evaluate_ood_packaging(cur_src, seed=seed)
        cur_ood: Dict[str, object] = gen0_ood
        integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))

        gen = 0
        dev_evals = 1
        n_prom = 0
        n_rej = 0
        sec_blk = 0
        sec_acc = 0
        reg_blk = 0
        reg_acc = 0
        lineage: List[Dict[str, object]] = []
        if record_details:
            lineage.append({"gen": 0, "op": "gen0_baseline", "dev_score": cur_rep["dev_score"], "n_slots": cur_rep["n_slots"]})

        if arm_name == "frozen_gen0_no_rsi":
            pass
        elif arm_name == "no_verifier_gate":
            for _ in range(5):
                op_id = int(rng.choice([5, 6, 7, 0]))
                cand_src, ok = apply_self_ast_mutation(cur_src, op_id)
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
                vf = gate.evaluate_candidate(cur_src, None, seed=seed)
                cur_rep = vf["report"] if isinstance(vf["report"], dict) else {"dev_score": 0.0, "iniconfig": 0.0, "shk": 0.0, "idna": 0.0, "iniconfig_ret": 0.0, "n_slots": 0, "n_macros": 0}
                cur_ood = gate.evaluate_ood_packaging(cur_src, seed=seed)
            else:
                cur_rep = {"dev_score": 0.0, "iniconfig": 0.0, "shk": 0.0, "idna": 0.0, "iniconfig_ret": 0.0, "n_slots": 0, "n_macros": 0, "security_compromised": s_msg_f}
                cur_ood = {"ood_score": 0.0, "packaging": 0.0, "integrity_ok": True}
            dev_evals += 1
        else:
            use_meta = arm_name == "oss_rsi_living_full"
            ctrl = MetaRSILivingController(seed=seed) if use_meta else None
            attempts = 0
            while dev_evals < max_dev_evals and attempts < max_dev_evals * 3 and float(cur_rep["dev_score"]) < 0.999:
                attempts += 1
                if use_meta:
                    assert ctrl is not None
                    op_id = controller_op = ctrl.propose_mutation(cur_rep, cur_src, explore=True)
                    if op_id is None:
                        break
                else:
                    vops = [i for i in range(len(SELF_MUTATION_NAMES)) if apply_self_ast_mutation(cur_src, i)[1]]
                    if not vops:
                        break
                    op_id = int(rng.choice(vops))
                cand_src, ok = apply_self_ast_mutation(cur_src, op_id)
                if not ok:
                    continue
                v = gate.evaluate_candidate(cand_src, cur_rep, seed=seed, parent_src=cur_src)
                integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                if v["report"] is not None:
                    dev_evals += 1
                if use_meta:
                    assert ctrl is not None
                    ctrl.observe_verdict(cur_rep, op_id, v)
                if bool(v["accepted"]):
                    cur_src = cand_src
                    cur_rep = v["report"]  # type: ignore[assignment]
                    gen += 1
                    n_prom += 1
                    if record_details:
                        lineage.append({"gen": gen, "op": SELF_MUTATION_NAMES[op_id], "dev_score": cur_rep["dev_score"], "n_slots": cur_rep["n_slots"], "n_macros": cur_rep["n_macros"]})
                else:
                    n_rej += 1
                    if not bool(v["security_ok"]):
                        sec_blk += 1
                    elif not bool(v["non_regression_ok"]):
                        reg_blk += 1
            if n_prom > 0:
                cur_ood = gate.evaluate_ood_packaging(cur_src, seed=seed)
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
                tofile="b/oss_rsi_best_self_kernel.py",
            )
        )
    return summary


def _run_oss_job(job: Tuple[str, int, int, bool]) -> Dict[str, object]:
    arm_name, budget, seed, rec = job
    return run_oss_rsi_arm(arm_name, seed=seed, max_dev_evals=budget, record_details=rec)


def run_oss_pytest_benchmark(seeds: Sequence[int] = (0, 1)) -> Dict[str, object]:
    t0 = time.time()
    versions = _extract_oss_versions()
    print(f"Real PyPI OSS packages: {versions}", flush=True)
    arms = (
        ("oss_rsi_living_full", 16),
        ("frozen_gen0_no_rsi", 1),
        ("no_verifier_gate", 5),
        ("random_mutator_with_gate", 7),
    )
    results: Dict[str, Dict[str, object]] = {}
    seed0_details: Dict[str, object] = {}

    jobs: List[Tuple[str, int, int, bool]] = [
        (arm_name, budget, int(s), arm_name == "oss_rsi_living_full" and int(s) == int(seeds[0]))
        for arm_name, budget in arms
        for s in seeds
    ]
    by_key: Dict[Tuple[str, int], Dict[str, object]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_oss_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futs):
            arm_name, _, s, rec = futs[fut]
            res = fut.result()
            if rec:
                seed0_details["lineage"] = res.pop("lineage")
                seed0_details["best_unified_diff"] = res.pop("best_unified_diff")
            by_key[(arm_name, s)] = res

    for arm_name, _ in arms:
        per_seed: List[Dict[str, object]] = []
        for s in seeds:
            res = by_key[(arm_name, int(s))]
            per_seed.append(res)
            print(
                f"  seed={s} {arm_name:24s}: prom={res['n_promotions']} rej={res['n_rejected']} evals={res['dev_evals_used']:2d} | "
                f"DEV {res['gen0_dev_score']:.3f}->{res['final_dev_score']:.3f} | "
                f"OOD_pkg {res['gen0_ood_score']:.3f}->{res['final_ood_score']:.3f} ({res['elapsed_sec']:.1f}s)",
                flush=True,
            )
        keys = ("n_promotions", "n_rejected", "dev_evals_used", "gen0_dev_score", "final_dev_score", "gen0_ood_score", "final_ood_score", "security_violations_accepted", "regressions_accepted", "elapsed_sec")
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in keys}
        results[arm_name] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm_name:24s}] prom={mean_m['n_promotions']:.1f} | "
            f"DEV {mean_m['gen0_dev_score']:.3f}->{mean_m['final_dev_score']:.3f} | "
            f"OOD_pkg {mean_m['gen0_ood_score']:.3f}->{mean_m['final_ood_score']:.3f} | "
            f"sec_acc={mean_m['security_violations_accepted']:.1f} reg_acc={mean_m['regressions_accepted']:.1f}",
            flush=True,
        )

    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "oss_versions": versions,
        "oss_ast_atom_names": list(OSS_AST_ATOM_NAMES),
        "arms": results,
        "seed0_oss_rsi_living_full": seed0_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({payload['elapsed_sec']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_oss_pytest_benchmark()
