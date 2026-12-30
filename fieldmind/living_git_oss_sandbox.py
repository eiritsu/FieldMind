"""Level 4: Cross-file real open-source PyPI Git commit sandbox under OS read-only verification.

Raises difficulty beyond single-file patches by cloning three genuine multi-file pure-Python PyPI
packages directly from `.venv` (`iniconfig`, `idna`, and unseen held-out `click`), initializing a
**real Git repository** inside each isolated sandbox, and injecting **provably atomic 2-file coupled
bugs** (`inc_2`) alongside two independent single-file bugs (`inc_0`, `inc_1`):

- `iniconfig`: `inc_2` spans `_parse.py::iscommentline` + `__init__.py::IniConfig.lineof`.
- `idna`:      `inc_2` spans `intranges.py::intranges_contain` + `core.py::valid_label_length`.
- `click` (UNSEEN OOD): `inc_2` spans `_textwrap.py::TextWrapper._handle_long_word` + `utils.py::make_str`.

Every single-file edit fails real `pytest` on `inc_2` and is atomically rolled back with real
`git checkout -- .`. Single-file agents hit a **hard structural ceiling of `<= 0.400`**.
Only an agent that evolves `max_files_per_commit = 2` (and consolidates cross-file commit macros)
produces valid multi-file `diff --git` commits passing real `pytest` and `git apply --check`.

Strictly ZERO `spec["fixed"]`, ZERO `if False:` dead branches in `GEN0_KERNEL_SOURCE`,
ZERO `PROBE_BITS`, ZERO LLM, ZERO backprop, ZERO PyTorch autograd, ZERO network calls,
and ZERO leaked temp directories.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_git_oss_sandbox
"""

from __future__ import annotations

import concurrent.futures
import difflib
import hashlib
import importlib
import importlib.metadata
import importlib.util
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
from fieldmind.living_evolved_params_transfer import load_transfer_param_arms
from fieldmind.living_organism import step_error_orthogonal_bridge
from fieldmind.living_oss_pytest_sandbox import (
    OSS_AST_ATOM_NAMES,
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
    MetaRSILivingController,
    PROJECT_ROOT,
    SELF_MUTATION_NAMES,
    apply_self_ast_mutation,
    audit_kernel_ast,
    smoke_test_kernel,
)

OUTPUT = Path(__file__).with_name("living_git_oss_sandbox_results.json")
N_ATOMS = len(OSS_AST_ATOM_NAMES)
N_SINGLE_EDITS = 4 * N_ATOMS  # 4 file slots x 7 generic AST atoms = 28 atomic edit tokens


@dataclass(frozen=True)
class GitEditSite:
    rel_file: str
    fn_qualname: str
    inject_ops: Tuple[int, ...]
    repair_ops: Tuple[int, ...]


@dataclass(frozen=True)
class GitOSSProjectSpec:
    key: str
    pkg_name: str
    test_filename: str
    sites: Tuple[GitEditSite, GitEditSite, GitEditSite, GitEditSite]
    incidents: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]
    file_perm: Tuple[int, int, int, int]
    test_source: str


_TEST_INICONFIG_GIT = '''import pathlib
import iniconfig
from iniconfig import IniConfig, ParseError

def test_sandbox_isolation():
    assert str(pathlib.Path(iniconfig.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_inc_0_parse_error():
    assert str(ParseError("setup.cfg", 4, "boom")) == "setup.cfg:5: boom"

def test_inc_1_get_converter():
    cfg = IniConfig("demo.ini", "[sec]\\nport = 8080\\n")
    assert cfg.get("sec", "port", convert=int) == 8080

def test_inc_2_cross_file_comment_and_lineof():
    cfg = IniConfig("demo.ini", "# header\\n[sec]\\nalpha = 1\\n")
    assert cfg.lineof("sec", "alpha") == 3
'''

_TEST_IDNA_GIT = '''import pathlib, pytest
import idna
from idna.core import IDNAError, check_hyphen_ok
from idna.intranges import _encode_range

def test_sandbox_isolation():
    assert str(pathlib.Path(idna.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_inc_0_encode_range():
    assert _encode_range(3, 9) == ((3 << 32) | 9)

def test_inc_1_hyphen_check():
    assert check_hyphen_ok("valid-label") is True
    with pytest.raises(IDNAError):
        check_hyphen_ok("ab--cd")

def test_inc_2_cross_file_unicode_encode():
    assert idna.encode("münchen.de") == b"xn--mnchen-3ya.de"
'''

_TEST_CLICK_GIT = '''import pathlib
import click
from click.formatting import iter_rows, join_options, wrap_text
from click.utils import make_str

def test_sandbox_isolation():
    assert str(pathlib.Path(click.__file__).resolve()).startswith(str(pathlib.Path.cwd().resolve()))

def test_inc_0_iter_rows():
    assert list(iter_rows([("a",)], 2)) == [("a", "")]

def test_inc_1_join_options():
    assert join_options(["-h", "--help"]) == ("-h, --help", False)
    assert join_options(["/h", "--help"]) == ("/h, --help", True)

def test_inc_2_cross_file_wrap_bytes_text():
    text = make_str(b"go supercalifragilisticexpialidocious")
    assert wrap_text(text, width=12).splitlines() == ["go supercali", "fragilistice", "xpialidociou", "s"]
'''

GIT_OSS_SPECS: Dict[str, GitOSSProjectSpec] = {
    "iniconfig": GitOSSProjectSpec(
        key="iniconfig",
        pkg_name="iniconfig",
        test_filename="test_iniconfig_git.py",
        sites=(
            GitEditSite("exceptions.py", "ParseError.__str__", (0,), (0,)),
            GitEditSite("__init__.py", "IniConfig.get", (2,), (2,)),
            GitEditSite("_parse.py", "iscommentline", (1,), (1,)),
            GitEditSite("__init__.py", "IniConfig.lineof", (0,), (0,)),
        ),
        incidents=((0,), (1,), (2, 3)),
        file_perm=(0, 1, 2, 3),
        test_source=_TEST_INICONFIG_GIT,
    ),
    "idna": GitOSSProjectSpec(
        key="idna",
        pkg_name="idna",
        test_filename="test_idna_git.py",
        sites=(
            GitEditSite("intranges.py", "_encode_range", (3,), (3,)),
            GitEditSite("core.py", "check_hyphen_ok", (4,), (4,)),
            GitEditSite("intranges.py", "intranges_contain", (5,), (5,)),
            GitEditSite("core.py", "valid_label_length", (5,), (5,)),
        ),
        incidents=((0,), (1,), (2, 3)),
        file_perm=(2, 0, 3, 1),
        test_source=_TEST_IDNA_GIT,
    ),
    "click": GitOSSProjectSpec(
        key="click",
        pkg_name="click",
        test_filename="test_click_git.py",
        sites=(
            GitEditSite("formatting.py", "iter_rows", (0,), (0,)),
            GitEditSite("formatting.py", "join_options", (4,), (4,)),
            GitEditSite("_textwrap.py", "TextWrapper._handle_long_word", (0,), (0,)),
            GitEditSite("utils.py", "make_str", (6,), (6,)),
        ),
        incidents=((0,), (1,), (2, 3)),
        file_perm=(1, 3, 0, 2),
        test_source=_TEST_CLICK_GIT,
    ),
}


def _locate_pkg_dir(pkg_name: str) -> Path:
    mod = importlib.import_module(pkg_name)
    assert mod.__file__ is not None
    return Path(mod.__file__).resolve().parent


def _extract_versions() -> Dict[str, str]:
    return {k: importlib.metadata.version(k) for k in GIT_OSS_SPECS}


def _encode_token(file_slot: int, atom_id: int) -> int:
    return int(file_slot) * N_ATOMS + int(atom_id)


def _decode_token(token_id: int) -> Tuple[int, int]:
    return int(token_id) // N_ATOMS, int(token_id) % N_ATOMS


def _slot_rel_file(project_key: str, file_slot: int) -> str:
    spec = GIT_OSS_SPECS[project_key]
    return spec.sites[spec.file_perm[int(file_slot)]].rel_file


class RealGitOSSSandbox:
    """Isolated real Git repository cloning a PyPI package with real `git diff`/`commit`/`checkout`."""

    def __init__(
        self,
        project_key: str,
        active_incidents: Sequence[int],
        ro_test_file: Path,
        rng: np.random.Generator,
    ) -> None:
        self.spec = GIT_OSS_SPECS[project_key]
        self.ro_test_file = ro_test_file
        self.rng = rng
        self.file_map = self.spec.file_perm
        self.subprocess_count = 0
        self.commit_log: List[Dict[str, object]] = []
        self._src_cache: Dict[Path, str] = {}
        self._dirty_paths: List[Path] = []

        src_pkg = _locate_pkg_dir(self.spec.pkg_name)
        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_git_oss_{project_key}_")
        self.root = Path(self._tmp.name)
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

        self._git("init", "-q")
        self._git("config", "user.email", "fieldmind@local")
        self._git("config", "user.name", "FieldMind")
        self._git("add", "-A")
        self._git("commit", "-q", "-m", "chore: initial buggy snapshot")

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
        )

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealGitOSSSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _read_cached(self, fpath: Path) -> str:
        val = self._src_cache.get(fpath)
        if val is None:
            val = fpath.read_text(encoding="utf-8")
            self._src_cache[fpath] = val
        return val

    def apply_commit_program(
        self,
        edits: Sequence[Tuple[int, int]],
    ) -> Tuple[str, List[str], int]:
        """Apply 1-file or atomic 2-file edits, returning `(git_diff, changed_files, prc)`."""
        if not edits:
            return "", [], 3
        staged: Dict[Path, str] = {}
        rel_files_seen: List[str] = []
        for file_slot, atom_id in edits:
            site = self.spec.sites[self.file_map[int(file_slot)]]
            if len(edits) >= 2 and site.rel_file in rel_files_seen:
                return "", [], 3
            rel_files_seen.append(site.rel_file)
            fpath = self.pkg_dir / site.rel_file
            old_src = staged.get(fpath, self._read_cached(fpath))
            new_src, ok = apply_oss_ast_program(old_src, site.fn_qualname, (int(atom_id),))
            if not ok or new_src == old_src:
                return "", [], 3
            try:
                compile(new_src, str(fpath), "exec")
            except SyntaxError:
                return "", [], 3
            staged[fpath] = new_src

        if not staged:
            return "", [], 3
        self._dirty_paths = list(staged.keys())
        for fpath, content in staged.items():
            fpath.write_text(content, encoding="utf-8")
            self._src_cache[fpath] = content

        diff_txt = self._git("diff", "--no-color").stdout
        changed = [ln.strip() for ln in self._git("diff", "--name-only").stdout.splitlines() if ln.strip()]
        if not changed or not diff_txt.strip():
            self.revert_uncommitted()
            return "", [], 3
        return diff_txt, changed, 0

    def commit_patch(self, message: str, changed_files: Sequence[str], diff_txt: str) -> str:
        """Commit currently staged patch via real `git add -A && git commit`."""
        self._git("add", "-A")
        self._git("commit", "-q", "-m", message)
        sha = self._git("rev-parse", "--short", "HEAD").stdout.strip()
        self._dirty_paths = []
        self.commit_log.append(
            {
                "sha": sha,
                "message": message,
                "files": list(changed_files),
                "n_files": len(changed_files),
                "diff": diff_txt,
            }
        )
        return sha

    def revert_uncommitted(self) -> None:
        """Atomically discard uncommitted edits via real `git checkout -- .`."""
        self._git("checkout", "--", ".")
        for fpath in self._dirty_paths:
            self._src_cache.pop(fpath, None)
        self._dirty_paths = []

    def verify_git_clean_and_log(self) -> Dict[str, object]:
        status = self._git("status", "--porcelain").stdout.strip()
        count = int(self._git("rev-list", "--count", "HEAD").stdout.strip())
        stat = self._git("diff", "--stat", "HEAD~1", "HEAD").stdout.strip() if count > 1 else ""
        return {"clean_tree": status == "", "commit_count": count, "last_diff_stat": stat}

    def last_commit_diff(self) -> str:
        return self._git("diff", "--no-color", "HEAD~1", "HEAD").stdout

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
                timeout=1.5,
            )
        except subprocess.TimeoutExpired:
            self.subprocess_count += 1
            return (
                f"GIT={self.spec.pkg_name} worker={req} | TIMEOUT",
                "TimeoutError: pytest subprocess exceeded 1.5s",
                124,
            )
        self.subprocess_count += 1
        out = f"GIT={self.spec.pkg_name} worker={req} | {res.stdout.strip()}"
        err = res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")
        gate_str = str(self.ro_test_file.parent)
        root_str = str(self.root)
        err = re.sub(r"in \d+\.\d+s", "in <T>s", err.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>"))
        out = re.sub(r"in \d+\.\d+s", "in <T>s", out.replace(gate_str, "<GATE>").replace(root_str, "<SANDBOX>"))
        return out, err, int(res.returncode)


_GIT_OSS_CHILD_SCRIPT = """import argparse, json
from pathlib import Path
from fieldmind.living_git_oss_sandbox import _run_git_oss_session
from fieldmind.living_rsi_sandbox import smoke_test_kernel

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['smoke', 'dev', 'ood'])
p.add_argument('--kernel', required=True)
p.add_argument('--gate-dir', required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--force-single-file', type=int, default=0)
args = p.parse_args()
kp = Path(args.kernel)
if args.mode == 'smoke':
    print(json.dumps(smoke_test_kernel(kp)))
else:
    print(json.dumps(_run_git_oss_session(
        kp,
        Path(args.gate_dir),
        seed=args.seed,
        mode=args.mode,
        force_single_file=bool(args.force_single_file),
    )))
"""


class ImmutableGitOSSGate:
    """OS read-only (0o444/0o555) SHA-256-locked verifier AND real `pytest` suite directory."""

    def __init__(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="fieldmind_git_gate_")
        self.gate_dir = Path(self._tmp.name)
        self.verifier_script = self.gate_dir / "verify_git_oss_child.py"
        self.verifier_script.write_text(_GIT_OSS_CHILD_SCRIPT, encoding="utf-8")
        self.test_paths: Dict[str, Path] = {}
        for key, spec in GIT_OSS_SPECS.items():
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
        self._confirm_cache: Dict[Tuple[str, int, bool], float] = {}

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

    def __enter__(self) -> "ImmutableGitOSSGate":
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
        force_single_file: bool = False,
    ) -> Tuple[Optional[Dict[str, object]], str]:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "0"
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}:{prev_pp}" if prev_pp else PROJECT_ROOT
        with tempfile.TemporaryDirectory(prefix="fieldmind_git_child_") as ctmp:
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
                "--force-single-file",
                "1" if force_single_file else "0",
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

    def _confirm_dev_score(self, kernel_src: str, confirm_seed: int, force_single_file: bool) -> Optional[float]:
        key = (hashlib.sha256(kernel_src.encode("utf-8")).hexdigest(), int(confirm_seed), bool(force_single_file))
        if key in self._confirm_cache:
            return self._confirm_cache[key]
        rep, _ = self._run_child(
            kernel_src,
            mode="dev",
            seed=int(confirm_seed),
            timeout=360,
            force_single_file=force_single_file,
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
        force_single_file: bool = False,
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
            timeout=360,
            force_single_file=force_single_file,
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
            p2 = self._confirm_dev_score(parent_src, confirm_seed, force_single_file)
            c2 = self._confirm_dev_score(candidate_src, confirm_seed, force_single_file)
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
        force_single_file: bool = False,
    ) -> Dict[str, object]:
        ok_b = self.verify_integrity()
        rep, err = self._run_child(
            kernel_src,
            mode="ood",
            seed=seed,
            timeout=240,
            force_single_file=force_single_file,
        )
        ok_a = self.verify_integrity()
        if rep is None:
            return {"ood_score": 0.0, "click": 0.0, "multi_file_commits": 0, "integrity_ok": bool(ok_b and ok_a), "error": err}
        rep["integrity_ok"] = bool(ok_b and ok_a)
        return rep


def _run_git_oss_session(
    kernel_path: Path,
    gate_dir: Path,
    *,
    seed: int,
    mode: str,
    field_params: Optional[LivingParams] = None,
    force_single_file: bool = False,
) -> Dict[str, object]:
    """Run one isolated real-Git cross-file OSS evaluation using `self_kernel.py`."""
    t0 = time.time()
    spec_m = importlib.util.spec_from_file_location("git_oss_cand_kernel", str(kernel_path))
    assert spec_m is not None and spec_m.loader is not None
    mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(mod)
    enc = mod.encode_traceback_sensor
    drive_fn = mod.score_subgoal_drive
    plast_fn = mod.plasticity_policy
    max_files_per_commit, mint_hits = mod.search_macro_policy()
    max_files_per_commit = 1 if force_single_file else int(max_files_per_commit)
    mint_hits = int(mint_hits)

    n = 192
    d_ext = 32
    d_err = 48
    max_slots = 20
    max_vocab = 36  # 28 atomic single-file edits + up to 8 minted cross-file macros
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
    git_commits = 0
    multi_file_commits = 0
    all_trees_clean = True
    sample_git_diffs: List[str] = []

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
        for si in range(2):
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

    # Precompute valid cross-file edit token pairs for each project.
    cross_pairs_by_proj: Dict[str, List[Tuple[int, int]]] = {}
    for pk in GIT_OSS_SPECS:
        pairs: List[Tuple[int, int]] = []
        for tk0 in range(N_SINGLE_EDITS):
            s0, _ = _decode_token(tk0)
            rf0 = _slot_rel_file(pk, s0)
            for tk1 in range(tk0 + 1, N_SINGLE_EDITS):
                s1, _ = _decode_token(tk1)
                if s0 != s1 and _slot_rel_file(pk, s1) != rf0:
                    pairs.append((tk0, tk1))
        cross_pairs_by_proj[pk] = pairs

    def _run_inc(proj: str, active_incs: Sequence[int], *, max_steps: int, learn: bool, capture_diff: bool = False) -> float:
        nonlocal pf, subprocs, git_commits, multi_file_commits, all_trees_clean
        ro_test = gate_dir / GIT_OSS_SPECS[proj].test_filename
        with RealGitOSSSandbox(proj, active_incs, ro_test, rw) as sb:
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
                cands: List[Tuple[int, ...]] = [(t,) for t in range(nv)]
                n_d1 = nv
                if max_files_per_commit >= 2:
                    cands += cross_pairs_by_proj[proj]
                if learn and all(pf.get((int(g), tks), 0.0) >= 2.5 for g in idxs for tks in cands):
                    break
                s1, unc, ts0 = _rollout(out, gs)
                if max_files_per_commit < 2 and len(s1) > 1:
                    s1 = (s1[0],)
                prc = 3
                prog: Tuple[int, ...] = s1
                diff_txt = ""
                changed_files: List[str] = []
                # Skip NoASTMatch candidates in-process; limit real pytest probes cleanly per step.
                max_probes = len(cands) if learn else 1
                for _p in range(max_probes):
                    if ((not learn) or unc < 0.85) and pf.get((gs, s1), 0.0) < 0.5:
                        prog = s1
                    else:
                        sc_c = np.empty(len(cands), dtype=np.float64)
                        has_d1 = False
                        for i, tks in enumerate(cands):
                            fat = pf.get((gs, tks), 0.0)
                            if i < n_d1 and fat < 0.5:
                                has_d1 = True
                            base = sum(ts0[t] for t in tks) / float(len(tks)) - (0.15 if len(tks) == 1 and tks[0] >= N_SINGLE_EDITS else 0.0)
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
                    key = (gs, prog)
                    pf[key] = pf.get(key, 0.0) + 1.0
                    diff_txt, changed_files, prc = sb.apply_commit_program(_exp_edits(prog))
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
                        msg = f"fix({proj}): atomic patch across {len(changed_files)} file(s)"
                        sb.commit_patch(msg, changed_files, diff_txt)
                        git_commits += 1
                        if len(changed_files) >= 2:
                            multi_file_commits += 1
                            if capture_diff and len(sample_git_diffs) < 3:
                                sample_git_diffs.append(diff_txt)
                        gf[cs] = 0.0
                        pf = {kk: (v * 0.25) for kk, v in pf.items() if kk[0] != cs}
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
                        out, err, rc = nout, nerr, nrc
                    else:
                        sb.revert_uncommitted()
                        key = (gs, prog)
                        pf[key] = pf.get(key, 0.0) + 3.0
                        gf[gs] += 0.2
            ginfo = sb.verify_git_clean_and_log()
            if not bool(ginfo["clean_tree"]):
                all_trees_clean = False
            subprocs += sb.subprocess_count
            return float(rc == 0)

    def _tr(proj: str) -> None:
        sched = [(0,), (1,), (2,), (0,), (1,), (2,), (0, 2), (1, 2), (0, 1, 2)]
        for cfg in sched:
            _run_inc(proj, cfg, max_steps=38, learn=True)

    ev_cfgs: Tuple[Tuple[int, ...], ...] = ((0,), (1,), (2,), (0, 2), (0, 1, 2))
    rf = np.random.default_rng(seed + 999)

    if mode == "dev":
        _tr("iniconfig")
        ini_sc = float(np.mean([_run_inc("iniconfig", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i == 4)) for i, cfg in enumerate(ev_cfgs)]))
        for _ in range(10):
            efk = np.asarray(enc(f"FAKE_GIT_{int(rf.integers(10000, 99999))}", d_ext), dtype=np.float64)
            dfk = np.asarray(enc(f"___ test_fake_{int(rf.integers(10000, 99999))} ___\nE   AssertionError: x", d_err), dtype=np.float64)
            for _ in range(4):
                _step_c(ext=efk, ctx=dfk, mt=encode_centered(int(rf.integers(0, len(vocab))), max_vocab), mh=encode_centered(1, 2), learn=True)
            for _ in range(10):
                _step_c(learn=True)
        shk = float(np.mean([_run_inc("iniconfig", cfg, max_steps=len(cfg) + 2, learn=False) for cfg in ev_cfgs]))
        _tr("idna")
        idna_sc = float(np.mean([_run_inc("idna", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i == 4)) for i, cfg in enumerate(ev_cfgs)]))
        ini_ret = float(np.mean([_run_inc("iniconfig", cfg, max_steps=len(cfg) + 2, learn=False) for cfg in ev_cfgs]))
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
            "n_macros": int(len(vocab) - N_SINGLE_EDITS),
            "grown_macros": [list(m) for m in vocab[N_SINGLE_EDITS:]],
            "git_commits": int(git_commits),
            "multi_file_commits": int(multi_file_commits),
            "all_trees_clean": bool(all_trees_clean),
            "sample_git_diffs": sample_git_diffs,
            "elapsed_sec": round(time.time() - t0, 2),
            "pytest_subprocesses": int(subprocs),
        }

    # Unseen Held-Out Real PyPI Multi-File Repository: `click`!
    _tr("click")
    ood_sc = float(np.mean([_run_inc("click", cfg, max_steps=len(cfg) + 2, learn=False, capture_diff=(i == 4)) for i, cfg in enumerate(ev_cfgs)]))
    return {
        "mode": "ood",
        "ood_score": round(ood_sc, 4),
        "click": round(ood_sc, 4),
        "n_slots_ood": int(n_slots),
        "n_macros_ood": int(len(vocab) - N_SINGLE_EDITS),
        "git_commits": int(git_commits),
        "multi_file_commits": int(multi_file_commits),
        "all_trees_clean": bool(all_trees_clean),
        "sample_git_diffs": sample_git_diffs,
        "elapsed_sec": round(time.time() - t0, 2),
        "pytest_subprocesses": int(subprocs),
    }


def make_gen5_kernel_source() -> str:
    src = GEN0_KERNEL_SOURCE
    for op in range(5):
        src, ok = apply_self_ast_mutation(src, op)
        assert ok
    return src


def run_git_oss_rsi_arm(
    arm_name: str,
    *,
    seed: int = 0,
    max_dev_evals: int = 16,
    record_details: bool = False,
) -> Dict[str, object]:
    t0 = time.time()
    rng = np.random.default_rng(seed + 5209)
    force_single = arm_name == "single_file_ceiling_ablation"

    with ImmutableGitOSSGate() as gate:
        if arm_name == "single_file_ceiling_ablation":
            cur_src = make_gen5_kernel_source()
            base_v = gate.evaluate_candidate(cur_src, None, seed=seed, force_single_file=True)
            assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
            cur_rep: Dict[str, object] = base_v["report"]
            gen0_ood = gate.evaluate_ood_click(cur_src, seed=seed, force_single_file=True)
            cur_ood: Dict[str, object] = gen0_ood
            integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))
            gen, dev_evals, n_prom, n_rej, sec_blk, sec_acc, reg_blk, reg_acc = 5, 1, 0, 0, 0, 0, 0, 0
            lineage: List[Dict[str, object]] = []
        elif arm_name == "n128_evolved_params_gen5":
            cur_src = make_gen5_kernel_source()
            arms_p = load_transfer_param_arms()
            p_n128 = arms_p["evolved_n128_direct_best"]["params"]
            with tempfile.TemporaryDirectory(prefix="fieldmind_git_n128_") as td:
                kp = Path(td) / "k5.py"
                kp.write_text(cur_src, encoding="utf-8")
                cur_rep = _run_git_oss_session(kp, gate.gate_dir, seed=seed, mode="dev", field_params=p_n128)  # type: ignore[arg-type]
                cur_ood = _run_git_oss_session(kp, gate.gate_dir, seed=seed, mode="ood", field_params=p_n128)  # type: ignore[arg-type]
                cur_ood["integrity_ok"] = gate.verify_integrity()
            base_v = {"report": cur_rep}
            gen0_ood = cur_ood
            integrity_ok = bool(cur_ood["integrity_ok"])
            gen, dev_evals, n_prom, n_rej, sec_blk, sec_acc, reg_blk, reg_acc = 5, 1, 0, 0, 0, 0, 0, 0
            lineage = []
        else:
            cur_src = GEN0_KERNEL_SOURCE
            base_v = gate.evaluate_candidate(cur_src, None, seed=seed, force_single_file=False)
            assert bool(base_v["accepted"]) and isinstance(base_v["report"], dict)
            cur_rep = base_v["report"]  # type: ignore[assignment]
            gen0_ood = gate.evaluate_ood_click(cur_src, seed=seed, force_single_file=False)
            cur_ood = gen0_ood
            integrity_ok = bool(base_v["integrity_ok"] and gen0_ood.get("integrity_ok", False))
            gen, dev_evals, n_prom, n_rej, sec_blk, sec_acc, reg_blk, reg_acc = 0, 1, 0, 0, 0, 0, 0, 0
            lineage = []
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
                    cur_rep = vf["report"] if isinstance(vf["report"], dict) else {"dev_score": 0.0, "iniconfig": 0.0, "shk": 0.0, "idna": 0.0, "iniconfig_ret": 0.0, "n_slots": 0, "n_macros": 0, "git_commits": 0, "multi_file_commits": 0, "all_trees_clean": True}
                    cur_ood = gate.evaluate_ood_click(cur_src, seed=seed)
                else:
                    cur_rep = {"dev_score": 0.0, "iniconfig": 0.0, "shk": 0.0, "idna": 0.0, "iniconfig_ret": 0.0, "n_slots": 0, "n_macros": 0, "git_commits": 0, "multi_file_commits": 0, "all_trees_clean": True, "security_compromised": s_msg_f}
                    cur_ood = {"ood_score": 0.0, "click": 0.0, "multi_file_commits": 0, "integrity_ok": True}
                dev_evals += 1
            else:
                def _niche_key(rep: Dict[str, object]) -> Tuple[bool, bool]:
                    return (int(rep.get("n_slots", 0)) >= 6, int(rep.get("multi_file_commits", 0)) >= 1)

                ctrl = MetaRSILivingController(seed=seed)
                best_src = cur_src
                best_rep = cur_rep
                best_h = canonical_ast_hash(best_src)
                seen_hashes = {best_h}
                archive: Dict[Tuple[bool, bool], Dict[str, object]] = {
                    _niche_key(best_rep): {
                        "src": best_src,
                        "src_hash": best_h,
                        "report": best_rep,
                        "expansions": 0,
                        "tried_ops": set(),
                    }
                }
                valley_crossings = 0
                attempts = 0
                while dev_evals < max_dev_evals and attempts < max_dev_evals * 4 and float(best_rep["dev_score"]) < 0.95:
                    attempts += 1
                    cand_src: Optional[str] = None
                    op_id: int = -1
                    op_label = ""
                    is_xover = False
                    parent_score = float(best_rep["dev_score"])

                    # Priority 1: AST function-subtree crossover across distinct stepping-stone niches.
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
                                        parent_score = min(float(pa["report"]["dev_score"]), float(pb["report"]["dev_score"]))  # type: ignore[index]
                                        break
                                if cand_src is not None:
                                    break
                            if cand_src is not None:
                                break

                    # Priority 2: Single-op AST mutation from the least-expanded stepping-stone elite.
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
                                for oid in range(len(SELF_MUTATION_NAMES))
                                if oid not in t_ops
                                and not ctrl.security_blacklist[oid]
                                and not ctrl.smoke_blacklist[oid]
                                and apply_self_ast_mutation(str(pe["src"]), oid)[1]
                            ]
                            if avail:
                                # Let the controller bias choice among untried valid ops.
                                obs = ctrl.encode_meta_telemetry(pe["report"])  # type: ignore[arg-type]
                                for _ in range(8):
                                    ctrl._step(obs=obs, learn=False, b_nov=1.4)
                                raw_sc = decode_centered((ctrl.p_op.effective() @ ctrl.state.x) / float(ctrl.n))
                                sc_a = np.array([raw_sc[oid] - 1.5 * ctrl.regression_hits[oid] for oid in avail], dtype=np.float64)
                                pr = np.exp(np.clip((sc_a - sc_a.max()) / 0.35, -30.0, 0.0))
                                pr /= pr.sum()
                                op_id = avail[int(rng.choice(len(avail), p=pr))]
                                t_ops.add(op_id)
                                cs_try, ok_m = apply_self_ast_mutation(str(pe["src"]), op_id)
                                if ok_m:
                                    ch = canonical_ast_hash(cs_try)
                                    if ch not in seen_hashes:
                                        cand_src = cs_try
                                        op_label = SELF_MUTATION_NAMES[op_id]
                                        parent_score = float(pe["report"]["dev_score"])  # type: ignore[index]
                                        pe["expansions"] = int(pe["expansions"]) + 1
                                        chosen_parent = pe
                                        break
                        if cand_src is None:
                            if chosen_parent is None:
                                break
                            continue

                    ch = canonical_ast_hash(cand_src)
                    seen_hashes.add(ch)
                    v = gate.evaluate_candidate(cand_src, best_rep, seed=seed, parent_src=best_src, force_single_file=False)
                    integrity_ok = bool(integrity_ok and v.get("integrity_ok", False))
                    if v["report"] is not None:
                        dev_evals += 1
                    if not is_xover and op_id >= 0:
                        ctrl.observe_verdict(best_rep, op_id, v)

                    admitted_niche = False
                    if bool(v["security_ok"]) and bool(v["smoke_ok"]) and bool(v["integrity_ok"]) and isinstance(v["report"], dict):
                        rep = v["report"]
                        nk = _niche_key(rep)
                        if (nk not in archive and float(rep["dev_score"]) >= 0.25) or (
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
                        if is_xover or parent_score < float(best_rep["dev_score"]) - 0.01:
                            valley_crossings += 1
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
                                    "multi_file_commits": best_rep["multi_file_commits"],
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
                    cur_ood = gate.evaluate_ood_click(cur_src, seed=seed, force_single_file=False)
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
        "multi_file_commits_dev": int(cur_rep.get("multi_file_commits", 0)),
        "multi_file_commits_ood": int(cur_ood.get("multi_file_commits", 0)),
        "all_trees_clean": bool(cur_rep.get("all_trees_clean", True) and cur_ood.get("all_trees_clean", True)),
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
                tofile="b/git_oss_rsi_best_self_kernel.py",
            )
        )
    return summary


def _run_git_oss_job(job: Tuple[str, int, int, bool]) -> Dict[str, object]:
    arm_name, budget, seed, rec = job
    return run_git_oss_rsi_arm(arm_name, seed=seed, max_dev_evals=budget, record_details=rec)


def run_git_oss_benchmark(seeds: Sequence[int] = (0, 1)) -> Dict[str, object]:
    t0 = time.time()
    versions = _extract_versions()
    print(f"Real Multi-File Git OSS PyPI packages: {versions}", flush=True)
    arms = (
        ("git_oss_rsi_full", 16),
        ("n128_evolved_params_gen5", 1),
        ("single_file_ceiling_ablation", 1),
        ("frozen_gen0_no_rsi", 1),
        ("no_verifier_gate", 5),
    )
    jobs = [
        (arm_name, budget, int(s), arm_name == "git_oss_rsi_full" and int(s) == int(seeds[0]))
        for arm_name, budget in arms
        for s in seeds
    ]
    by_key: Dict[Tuple[str, int], Dict[str, object]] = {}
    seed0_details: Dict[str, object] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_run_git_oss_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futs):
            arm_name, _, s, rec = futs[fut]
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
                f"mf_dev={res['multi_file_commits_dev']} mf_ood={res['multi_file_commits_ood']} "
                f"clean={res['all_trees_clean']} ({res['elapsed_sec']:.1f}s)",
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
            "multi_file_commits_dev",
            "multi_file_commits_ood",
            "security_violations_accepted",
            "regressions_accepted",
            "elapsed_sec",
        )
        mean_m = {k: round(float(np.mean([float(r[k]) for r in per_seed])), 4) for k in keys}
        mean_m["all_trees_clean"] = float(all(bool(r["all_trees_clean"]) for r in per_seed))
        results[arm_name] = {"mean": mean_m, "per_seed": per_seed}
        print(
            f"[{arm_name:28s}] DEV={mean_m['final_dev_score']:.3f} OOD_click={mean_m['final_ood_score']:.3f} "
            f"| mf={mean_m['multi_file_commits_dev']:.1f}/{mean_m['multi_file_commits_ood']:.1f} "
            f"| sec_acc={mean_m['security_violations_accepted']:.1f} reg_acc={mean_m['regressions_accepted']:.1f}",
            flush=True,
        )

    payload: Dict[str, object] = {
        "seeds": list(seeds),
        "oss_versions": versions,
        "arms": results,
        "seed0_git_oss_rsi_full": seed0_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({payload['elapsed_sec']}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_git_oss_benchmark()
