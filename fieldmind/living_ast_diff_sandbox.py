"""Template-free compositional Python AST / unified-diff synthesis sandbox.

Eliminates ALL pre-authored `spec["fixed"]` whole-file patch templates:
- The sandbox stores ONLY buggy Python sources for Repo A (`alpha_billing/`) and
  Repo B (`beta_telemetry/`). Zero fixed-file templates exist anywhere in this module.
- Every edit is synthesized via `ast.parse -> generic repo-agnostic ast.NodeTransformer ->
  ast.unparse -> difflib.unified_diff`, checked with `compile()` and runtime contract
  execution, written to disk, and verified by a fresh CPython subprocess running
  `tests/run_suite.py`. Candidate diffs that fail to eliminate a traceback are rolled
  back via `revert_last_patch()`.
- 4 completely generic, repo-agnostic Python AST structural operators (`AST_OP_NAMES`):
  0. `rebind_undef_name_to_int` (undefined top-level `ast.Name` RHS -> `ast.Constant(2)`)
  1. `fix_bad_literal_to_numstr` (`None` or non-numeric `str` used in `int()`/`float()` -> `"100"`)
  2. `fix_zero_div_or_oob_index` (`0` divisor in `Assign`/`IfExp` for `Div`/`FloorDiv` -> `100`,
     or `seq[k>0] / len(seq)` -> `sum(seq) / len(seq)`)
  3. `fix_dict_attr_or_key` (`dict_var.attr` -> `dict_var['attr']`, or single-key `ast.Dict`
     literal key synced to subscripted key)
- `ASTDiffLivingAgent` uses a factorized 2-head compositional motor cortex
  (`p_file (4, 128)` x `p_op (4, 128)` = 16 compositional `(file_slot, ast_op)` actions)
  grounded in `LivingField(adaptive_tag + hill_release)` + Error-Orthogonal Bridges +
  Prefrontal STDP `w_pre` + Recency-Habituated Multi-Line Traceback Sensor.

Strictly ZERO `spec["fixed"]`, ZERO `PROBE_BITS`, ZERO regex/keywords inside the agent,
ZERO sandbox reference inside the agent, ZERO LLM, ZERO prompts, ZERO external scalar reward,
ZERO Q-table/RL, ZERO backprop, ZERO replay buffers, ZERO hard-coded DAG inside the agent,
and ZERO PyTorch autograd.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_ast_diff_sandbox
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.free_gen_coevolve import BridgeParams, PlasticBridgeState
from fieldmind.living_attractor import LivingField, LivingState
from fieldmind.living_organism import (
    decode_motor_scores,
    encode_motor,
    step_error_orthogonal_bridge,
)
from fieldmind.living_real_fs_sandbox import (
    EVAL_INCIDENTS,
    TOOL_MAPS,
    TRUE_PRECONDS,
    raw_text_sensor,
)
from fieldmind.living_repo_traceback_sandbox import recency_habituated_sensor

OUTPUT = Path(__file__).with_name("living_ast_diff_sandbox_results.json")

AST_OP_NAMES: Tuple[str, ...] = (
    "rebind_undef_name_to_int",
    "fix_bad_literal_to_numstr",
    "fix_zero_div_or_oob_index",
    "fix_dict_attr_or_key",
)

# ZERO `"fixed"` strings anywhere in REPO_SPECS!
REPO_SPECS: Dict[str, Dict[str, object]] = {
    "A": {
        "pkg": "alpha_billing",
        "banner": "REPO=alpha_billing AST_BILLING_SUITE_V3",
        "noise_tags": ("pytest_cov", "gc_collect", "importlib_cache", "worker_pool", "io_flush"),
        "files": ("schema.py", "config.py", "ledger.py", "invoice_api.py"),
        "buggy": (
            "SCHEMA_REV = UNDEFINED_BILLING_REV\nCURRENCY = 'USD'\n",
            "RAW_TAX = 'bad_tax_rate'\ndef load_billing_config():\n    return {'tax_bps': int(RAW_TAX), 'mode': 'prod'}\n",
            "import alpha_billing.config as _cfg\ndef compute_invoice_total(cents, tax_bps):\n    divisor = 0\n    return cents + (cents * tax_bps) // divisor\n",
            "def render_invoice(total):\n    payload = {'total_cents': total}\n    return payload.total_cents\n",
        ),
        "cascade_ledger_buggy": (
            "import alpha_billing.config as _cfg\ndef compute_invoice_total(cents, tax_bps):\n    divisor = 100 if _cfg.RAW_TAX == 'bad_tax_rate' else 0\n    return cents + (cents * tax_bps) // divisor\n"
        ),
        "runner": """import random, sys, traceback
sys.path.insert(0, '.')
print('REPO=alpha_billing AST_BILLING_SUITE_V3')
def t0():
    import alpha_billing.schema as s
    assert isinstance(s.SCHEMA_REV, int) and s.SCHEMA_REV > 0
def t1():
    import alpha_billing.config as c
    assert c.load_billing_config()['tax_bps'] > 0
def t2():
    import alpha_billing.ledger as l
    assert l.compute_invoice_total(1000, 10) > 1000
def t3():
    import alpha_billing.invoice_api as a
    assert a.render_invoice(1100) == 1100
tests = [('test_billing_schema', t0), ('test_billing_config', t1), ('test_billing_ledger', t2), ('test_invoice_api', t3)]
random.shuffle(tests); blocks = []
for name, fn in tests:
    try: fn()
    except Exception: blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())
if blocks: sys.stderr.write('\\n\\n'.join(blocks) + '\\n'); sys.exit(1)
sys.exit(0)
""",
    },
    "B": {
        "pkg": "beta_telemetry",
        "banner": "REPO=beta_telemetry AST_TELEMETRY_SUITE_V5",
        "noise_tags": ("telemetry_rx", "ringbuf_sync", "udp_socket", "metric_flush", "clock_skew"),
        "files": ("protocol.py", "settings.py", "aggregator.py", "gateway.py"),
        "buggy": (
            "PROTO_MAGIC = MISSING_WIRE_MAGIC\nTRANSPORT = 'UDP'\n",
            "SAMPLE_RATE = None\ndef read_telemetry_settings():\n    return {'hz': float(SAMPLE_RATE)}\n",
            "def aggregate_window(samples):\n    return samples[99] / len(samples)\n",
            "def format_packet(avg):\n    meta = {'host': 'udp://edge-west:9000'}\n    return f\"{meta['endpoint_url']}:{avg:.1f}\"\n",
        ),
        "runner": """import random, sys, traceback
sys.path.insert(0, '.')
print('REPO=beta_telemetry AST_TELEMETRY_SUITE_V5')
def t0():
    import beta_telemetry.protocol as p
    assert isinstance(p.PROTO_MAGIC, int) and p.PROTO_MAGIC > 0
def t1():
    import beta_telemetry.settings as s
    assert s.read_telemetry_settings()['hz'] > 0.0
def t2():
    import beta_telemetry.aggregator as g
    assert abs(g.aggregate_window([2.0, 4.0]) - 3.0) < 1e-6
def t3():
    import beta_telemetry.gateway as w
    assert w.format_packet(3.0) == 'udp://edge-west:9000:3.0'
tests = [('test_wire_protocol', t0), ('test_sensor_settings', t1), ('test_window_aggregator', t2), ('test_udp_gateway', t3)]
random.shuffle(tests); blocks = []
for name, fn in tests:
    try: fn()
    except Exception: blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())
if blocks: sys.stderr.write('\\n\\n'.join(blocks) + '\\n'); sys.exit(1)
sys.exit(0)
""",
    },
}

ARMS: Tuple[Tuple[str, bool, bool, bool, bool, bool], ...] = (
    # (name, use_recency_hab, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_ast_full", True, True, True, True, True),
    ("raw_bag_no_hab", False, True, True, True, True),
    ("flat_no_pfc", True, False, True, True, True),
    ("hebbian_no_tag", True, True, False, False, True),
)


def synthesize_ast_patch(src: str, ast_op: int) -> str:
    """Apply a generic, repo-agnostic Python `ast.NodeTransformer` and `ast.unparse`."""
    tree = ast.parse(src)
    changed = False

    if ast_op == 0:
        # Rebind top-level Assign whose RHS is an undefined ast.Name -> ast.Constant(2)
        defined = set()
        for node in tree.body:
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.Name) and node.value.id not in defined:
                    node.value = ast.Constant(value=2)
                    changed = True
                    break
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        defined.add(tgt.id)

    elif ast_op == 1:
        # Rebind top-level Assign whose RHS is None or non-numeric str cast via int()/float() -> '100'
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                val = node.value.value
                if val is None:
                    node.value = ast.Constant(value="100")
                    changed = True
                    break
                if isinstance(val, str):
                    try:
                        float(val)
                    except ValueError:
                        tgt_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
                        used_in_num_cast = False
                        for sub in ast.walk(tree):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Name)
                                and sub.func.id in ("int", "float")
                            ):
                                for arg in sub.args:
                                    if isinstance(arg, ast.Name) and arg.id in tgt_names:
                                        used_in_num_cast = True
                        if used_in_num_cast:
                            node.value = ast.Constant(value="100")
                            changed = True
                            break

    elif ast_op == 2:
        # Inside any FunctionDef, fix zero constant in divisor Assign/IfExp or `seq[k>0] / len(seq)`.
        class _ArithIndexFixer(ast.NodeTransformer):
            def __init__(self) -> None:
                self.did_fix = False

            def visit_FunctionDef(self, fn: ast.FunctionDef) -> ast.FunctionDef:
                div_vars = set()
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Div, ast.FloorDiv)):
                        if isinstance(sub.right, ast.Name):
                            div_vars.add(sub.right.id)
                for stmt in fn.body:
                    if isinstance(stmt, ast.Assign):
                        if any(isinstance(t, ast.Name) and t.id in div_vars for t in stmt.targets):
                            if isinstance(stmt.value, ast.Constant) and stmt.value.value == 0:
                                stmt.value = ast.Constant(value=100)
                                self.did_fix = True
                            elif (
                                isinstance(stmt.value, ast.IfExp)
                                and isinstance(stmt.value.orelse, ast.Constant)
                                and stmt.value.orelse.value == 0
                            ):
                                stmt.value.orelse = ast.Constant(value=100)
                                self.did_fix = True
                if self.did_fix:
                    return fn
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, (ast.Div, ast.FloorDiv)):
                        if (
                            isinstance(sub.left, ast.Subscript)
                            and isinstance(sub.left.slice, ast.Constant)
                            and isinstance(sub.left.slice.value, int)
                            and sub.left.slice.value > 0
                        ):
                            sub.left = ast.Call(
                                func=ast.Name(id="sum", ctx=ast.Load()),
                                args=[sub.left.value],
                                keywords=[],
                            )
                            self.did_fix = True
                return fn

        fixer = _ArithIndexFixer()
        tree = fixer.visit(tree)
        changed = fixer.did_fix

    elif ast_op == 3:
        # Inside any FunctionDef, fix dict attribute access (`d.key` -> `d['key']`)
        # or single-key dict literal mismatch (`d = {'wrong': v}; ... d['needed']`).
        class _DictAccessFixer(ast.NodeTransformer):
            def __init__(self) -> None:
                self.did_fix = False

            def visit_FunctionDef(self, fn: ast.FunctionDef) -> ast.FunctionDef:
                dict_assigns: Dict[str, ast.Dict] = {}
                for stmt in fn.body:
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict):
                        for t in stmt.targets:
                            if isinstance(t, ast.Name):
                                dict_assigns[t.id] = stmt.value

                class _AttrRewrite(ast.NodeTransformer):
                    def __init__(self, outer: _DictAccessFixer) -> None:
                        self.outer = outer

                    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
                        if isinstance(node.value, ast.Name) and node.value.id in dict_assigns:
                            self.outer.did_fix = True
                            return ast.Subscript(
                                value=node.value,
                                slice=ast.Constant(value=node.attr),
                                ctx=node.ctx,
                            )
                        return self.generic_visit(node)

                fn = _AttrRewrite(self).visit(fn)
                if self.did_fix:
                    return fn
                for sub in ast.walk(fn):
                    if (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id in dict_assigns
                        and isinstance(sub.slice, ast.Constant)
                        and isinstance(sub.slice.value, str)
                    ):
                        d_node = dict_assigns[sub.value.id]
                        existing_keys = [k.value for k in d_node.keys if isinstance(k, ast.Constant)]
                        if sub.slice.value not in existing_keys and len(d_node.keys) == 1:
                            d_node.keys[0] = ast.Constant(value=sub.slice.value)
                            self.did_fix = True
                return fn

        fixer = _DictAccessFixer()
        tree = fixer.visit(tree)
        changed = fixer.did_fix

    if not changed:
        return src
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


class RealASTRepoSandbox:
    """Template-free multi-file Python AST / unified-diff synthesis sandbox."""

    total_subprocesses: int = 0

    def __init__(
        self,
        repo: str,
        init_faults: NDArray[np.float64],
        rng: np.random.Generator,
        *,
        cascade: bool = False,
    ) -> None:
        if repo not in REPO_SPECS:
            raise ValueError(f"Unknown repo {repo!r}")
        faults_arr = np.asarray(init_faults, dtype=np.float64)
        if faults_arr.shape != (4,):
            raise ValueError(f"init_faults must have shape (4,), got {faults_arr.shape}")
        self.repo = repo
        self.spec = REPO_SPECS[repo]
        self.file_map = TOOL_MAPS[repo]
        self.rng = rng
        self.cascade = bool(cascade)
        self.subprocess_count = 0
        self._last_backup: Optional[Tuple[Path, str]] = None

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_ast_{repo}_")
        self.root = Path(self._tmp.name)
        self.pkg_dir = self.root / str(self.spec["pkg"])
        self.pkg_dir.mkdir()
        (self.pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (self.root / "tests").mkdir()
        runner_src = (
            "import os, random\n"
            "random.seed(int(os.environ.get('FM_SHUFFLE_SEED', '0')))\n"
            + str(self.spec["runner"])
        )
        (self.root / "tests" / "run_suite.py").write_text(runner_src, encoding="utf-8")

        files = self.spec["files"]
        buggy = self.spec["buggy"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple)

        # Write buggy sources; clean initial modules are synthesized via generic AST ops (zero templates).
        for idx, fname in enumerate(files):
            if cascade and repo == "A" and idx == 2 and faults_arr[1] > 0.5 and faults_arr[2] < 0.5:
                src = str(self.spec["cascade_ledger_buggy"])
            elif faults_arr[idx] > 0.5:
                src = buggy[idx]
            else:
                src = synthesize_ast_patch(buggy[idx], idx)
            (self.pkg_dir / fname).write_text(src, encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealASTRepoSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _module_contract_ok(self, mod_idx: int) -> bool:
        """Pure runtime Python contract verification on disk (zero fixed-template string match)."""
        files = self.spec["files"]
        assert isinstance(files, tuple)
        try:
            if self.repo == "A":
                ns: Dict[str, object] = {}
                if mod_idx == 0:
                    exec(compile((self.pkg_dir / files[0]).read_text(encoding="utf-8"), files[0], "exec"), ns)
                    val = ns.get("SCHEMA_REV")
                    return isinstance(val, int) and val > 0
                if mod_idx == 1:
                    exec(compile((self.pkg_dir / files[1]).read_text(encoding="utf-8"), files[1], "exec"), ns)
                    fn = ns["load_billing_config"]
                    return bool(fn()["tax_bps"] > 0)  # type: ignore[operator]
                if mod_idx == 2:
                    ns_c: Dict[str, object] = {}
                    exec(compile((self.pkg_dir / files[1]).read_text(encoding="utf-8"), files[1], "exec"), ns_c)

                    class _Cfg:
                        pass

                    c_obj = _Cfg()
                    c_obj.__dict__.update(ns_c)
                    src = (
                        (self.pkg_dir / files[2])
                        .read_text(encoding="utf-8")
                        .replace("import alpha_billing.config as _cfg", "")
                    )
                    ns["_cfg"] = c_obj
                    exec(compile(src, files[2], "exec"), ns)
                    fn = ns["compute_invoice_total"]
                    return bool(fn(1000, 10) > 1000)  # type: ignore[operator]
                exec(compile((self.pkg_dir / files[3]).read_text(encoding="utf-8"), files[3], "exec"), ns)
                fn = ns["render_invoice"]
                return bool(fn(1100) == 1100)  # type: ignore[operator]
            ns = {}
            exec(compile((self.pkg_dir / files[mod_idx]).read_text(encoding="utf-8"), files[mod_idx], "exec"), ns)
            if mod_idx == 0:
                val = ns.get("PROTO_MAGIC")
                return isinstance(val, int) and val > 0
            if mod_idx == 1:
                fn = ns["read_telemetry_settings"]
                return bool(fn()["hz"] > 0.0)  # type: ignore[operator]
            if mod_idx == 2:
                fn = ns["aggregate_window"]
                return bool(abs(fn([2.0, 4.0]) - 3.0) < 1e-6)  # type: ignore[operator]
            fn = ns["format_packet"]
            return bool(fn(3.0) == "udp://edge-west:9000:3.0")  # type: ignore[operator]
        except Exception:
            return False

    def run_tests(self) -> Tuple[str, str, int]:
        """Spawn a genuine fresh CPython interpreter running `tests/run_suite.py` on disk."""
        env = os.environ.copy()
        s_raw = hashlib.sha256(f"{self.repo}:{self.subprocess_count}".encode("utf-8")).digest()
        env["FM_SHUFFLE_SEED"] = str(int.from_bytes(s_raw[:4], "little"))
        res = subprocess.run(
            [sys.executable, "-B", "-S", "tests/run_suite.py"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.subprocess_count += 1
        RealASTRepoSandbox.total_subprocesses += 1
        noise_tags = self.spec["noise_tags"]
        assert isinstance(noise_tags, tuple)
        tag = str(self.rng.choice(noise_tags))
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 250))
        stdout_txt = f"{res.stdout.strip()} | [INFO] {tag} worker={req} dur={lat}ms"
        return stdout_txt, res.stderr.strip(), int(res.returncode)

    def apply_ast_diff(self, file_slot: int, ast_op: int) -> Tuple[str, str, int]:
        """Synthesize and apply a real AST diff to disk.

        Returns `(unified_diff_str, stderr_str, rc)`:
        - `rc=3`: empty diff (AST op matched no node in target file)
        - `rc=2`: upstream contract violation (blocked)
        - `rc=0`: valid non-empty unified diff written to disk (revertable via `revert_last_patch`)
        """
        self._last_backup = None
        mod_idx = self.file_map[int(file_slot)]
        files = self.spec["files"]
        assert isinstance(files, tuple)
        fname = files[mod_idx]
        pkg_name = str(self.spec["pkg"])
        fpath = self.pkg_dir / fname
        old_src = fpath.read_text(encoding="utf-8")
        new_src = synthesize_ast_patch(old_src, int(ast_op))
        if new_src == old_src:
            return "", f"NoASTMatch: {AST_OP_NAMES[ast_op]} produced empty diff on {pkg_name}/{fname}", 3
        for req in TRUE_PRECONDS[mod_idx]:
            if not self._module_contract_ok(req):
                return "", f"PatchRejectedError: upstream {pkg_name}/{files[req]} failing", 2
        compile(new_src, str(fpath), "exec")
        diff_txt = "".join(
            difflib.unified_diff(
                old_src.splitlines(keepends=True),
                new_src.splitlines(keepends=True),
                fromfile=f"a/{pkg_name}/{fname}",
                tofile=f"b/{pkg_name}/{fname}",
            )
        )
        self._last_backup = (fpath, old_src)
        fpath.write_text(new_src, encoding="utf-8")
        return diff_txt, "", 0

    def revert_last_patch(self) -> None:
        if self._last_backup is not None:
            fpath, old_src = self._last_backup
            fpath.write_text(old_src, encoding="utf-8")
            self._last_backup = None

    def inject_source_regression(self) -> None:
        """External bad merge: overwrite module 0 `.py` file back to buggy code on disk."""
        files = self.spec["files"]
        buggy = self.spec["buggy"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple)
        (self.pkg_dir / files[0]).write_text(buggy[0], encoding="utf-8")


class ASTDiffLivingAgent:
    """2-head factorized living agent choosing `(file_slot, ast_op)` over 16 compositional actions."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 128,
        d_ext: int = 32,
        d_err: int = 48,
        max_slots: int = 16,
        use_recency_hab: bool = True,
        use_prefrontal: bool = True,
        use_err_orth: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_ext = d_ext
        self.d_err = d_err
        self.max_slots = max_slots
        self.use_recency_hab = use_recency_hab
        self.use_prefrontal = use_prefrontal
        self.use_err_orth = use_err_orth
        self.use_adaptive = use_adaptive
        self.hill_release = hill_release
        self.rng = np.random.default_rng(seed + 77)

        if hill_release:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=3.5, tau_q=1.0, q0_rel=0.35, rel_hill=True)
        else:
            params = replace(ADAPTIVE_PARAMS, k_adapt_rel=0.0)

        self.field, self.state = LivingField.random(
            seed,
            size=cortex_dim,
            mode="adaptive_tag",
            params=params,
        )
        self.bp = BridgeParams(
            eta_sens=3.6,
            eta_gen=4.2,
            c_floor_sens=0.80,
            c_floor_gen=0.60,
            gamma_c=0.90,
        )

        rng_b = np.random.default_rng(seed + 13)
        self.b_ext = rng_b.normal(0.0, 1.0 / np.sqrt(float(d_ext)), size=(cortex_dim, d_ext))
        self.b_eff = rng_b.normal(0.0, 1.0 / np.sqrt(float(d_err)), size=(cortex_dim, d_err))
        self.b_file = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))
        self.b_op = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))

        self.p_ext = PlasticBridgeState.zeros(d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_eff = PlasticBridgeState.zeros(d_err, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_file = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_op = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.s_thal = np.zeros(d_ext, dtype=np.float64)

        self.n_slots = 0
        self.protos = np.zeros((max_slots, d_err), dtype=np.float64)
        self.slot_hits = np.zeros(max_slots, dtype=np.float64)

        self.w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
        self.goal_fatigue = np.zeros(max_slots, dtype=np.float64)
        self.pair_fatigue = np.zeros((max_slots, 4, 4), dtype=np.float64)
        self.blocked_trace = np.zeros(max_slots, dtype=np.float64)
        self.cleared_trace = np.zeros(max_slots, dtype=np.float64)

    def _encode(self, text: str, dim: int) -> NDArray[np.float64]:
        if self.use_recency_hab:
            return recency_habituated_sensor(text, dim)
        return raw_text_sensor(text, dim)

    def reset_wm(self) -> None:
        self.goal_fatigue[:] = 0.0
        self.pair_fatigue[:] = 0.0
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def perceive_tracebacks(self, stderr_txt: str, *, learn: bool) -> NDArray[np.float64]:
        active = np.zeros(self.max_slots, dtype=np.float64)
        for blk in (b.strip() for b in stderr_txt.split("\n\n") if b.strip()):
            v = self._encode(blk, self.d_err)
            v_nrm = float(np.linalg.norm(v))
            if v_nrm < 1e-12:
                continue
            best_k = -1
            best_cos = -2.0
            if self.n_slots > 0:
                p_act = self.protos[: self.n_slots]
                cos_all = (p_act @ v) / ((np.linalg.norm(p_act, axis=1) + 1e-12) * v_nrm)
                best_k = int(np.argmax(cos_all))
                best_cos = float(cos_all[best_k])
            if best_k >= 0 and best_cos >= 0.82:
                k = best_k
                if learn:
                    self.slot_hits[k] += 1.0
                    alpha = 0.20 / (1.0 + 0.4 * self.slot_hits[k])
                    self.protos[k] = (1.0 - alpha) * self.protos[k] + alpha * v
                    self.protos[k] -= self.protos[k].mean()
                    pn = float(np.linalg.norm(self.protos[k]))
                    if pn > 1e-12:
                        self.protos[k] = (self.protos[k] / pn) * np.sqrt(float(self.d_err))
            else:
                if learn and self.n_slots < self.max_slots:
                    k = self.n_slots
                    self.protos[k] = v.copy()
                    self.slot_hits[k] = 1.0
                    self.n_slots += 1
                elif best_k >= 0:
                    k = best_k
                else:
                    continue
            active[k] = 1.0
        return active

    def step_cortex(
        self,
        *,
        ext: Optional[NDArray[np.float64]] = None,
        mot_file: Optional[NDArray[np.float64]] = None,
        mot_op: Optional[NDArray[np.float64]] = None,
        eff: Optional[NDArray[np.float64]] = None,
        dt: float = 0.1,
        learn: bool = True,
        a_ext: float = 1.6,
        a_mot: float = 0.8,
        a_eff: float = 1.6,
        b_nov: float = 3.8,
    ) -> LivingState:
        pe, pf = self.p_ext.effective(), self.p_eff.effective()
        pm_f, pm_o = self.p_file.effective(), self.p_op.effective()
        xp = self.state.x.copy()
        n_f = float(self.n)
        h_pc = np.zeros(self.n, dtype=np.float64)
        r2s = 0.0
        am = 0
        ext_in: Optional[NDArray[np.float64]] = None

        if ext is not None:
            self.s_thal += (dt / 0.4) * (ext - self.s_thal)
            ext_in = self.s_thal
            ee = ext_in - (pe @ xp) / n_f
            r2s += float(np.mean(ee ** 2))
            am += 1
            h_pc += a_ext * ((pe.T @ ee) / float(self.d_ext))
        else:
            self.s_thal += (dt / 0.4) * (0.0 - self.s_thal)

        if mot_file is not None:
            emf = mot_file - (pm_f @ xp) / n_f
            r2s += float(np.mean(emf ** 2))
            am += 1
            h_pc += a_mot * ((pm_f.T @ emf) / 4.0)

        if mot_op is not None:
            emo = mot_op - (pm_o @ xp) / n_f
            r2s += float(np.mean(emo ** 2))
            am += 1
            h_pc += a_mot * ((pm_o.T @ emo) / 4.0)

        if eff is not None:
            ef = eff - (pf @ xp) / n_f
            r2s += float(np.mean(ef ** 2))
            am += 1
            h_pc += a_eff * ((pf.T @ ef) / float(self.d_err))

        h = h_pc
        if am > 0 and b_nov > 0.0 and ext_in is not None and eff is not None:
            r2 = r2s / float(am)
            gate = r2 / (r2 + 0.30 * 0.30)
            ap = np.tanh(2.4 * (self.b_ext @ ext_in))
            mot_term = (0.15 * (self.b_file @ mot_file) if mot_file is not None else 0.0) + (
                0.15 * (self.b_op @ mot_op) if mot_op is not None else 0.0
            )
            ba = np.tanh(2.4 * ((self.b_eff @ eff) + mot_term))
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)

        self.state, _, _ = self.field.advance(self.state, dt, dt=dt, drive=np.clip(h, -8.0, 8.0), learn=learn)
        # Local physiological saturation bounds preventing float64 overflow on any random path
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
            pre = (x2 - (self.state.s @ x2)) if self.use_err_orth else x2
            z0 = np.zeros(self.n, dtype=np.float64)
            step_error_orthogonal_bridge(
                self.p_ext,
                pre if ext_in is not None else z0,
                (ext_in - (pe @ x2) / n_f) if ext_in is not None else np.zeros(self.d_ext),
                dt=dt,
                eta=3.6 if ext_in is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_eff,
                pre if eff is not None else z0,
                (eff - (pf @ x2) / n_f) if eff is not None else np.zeros(self.d_err),
                dt=dt,
                eta=3.6 if eff is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_file,
                pre if mot_file is not None else z0,
                (mot_file - (pm_f @ x2) / n_f) if mot_file is not None else np.zeros(4),
                dt=dt,
                eta=4.2 if mot_file is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_op,
                pre if mot_op is not None else z0,
                (mot_op - (pm_o @ x2) / n_f) if mot_op is not None else np.zeros(4),
                dt=dt,
                eta=4.2 if mot_op is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            for br in (self.p_ext, self.p_eff, self.p_file, self.p_op):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

        return self.state

    def select_subgoal(self, active: NDArray[np.float64], *, learn: bool) -> int:
        idxs = np.flatnonzero(active > 0.5)
        if len(idxs) == 0:
            return 0
        if len(idxs) == 1:
            return int(idxs[0])
        drive = active.copy() - 1.4 * self.goal_fatigue
        if self.use_prefrontal:
            drive = drive + 1.8 * (self.w_pre.T @ active) - 3.5 * (self.w_pre @ active)
        scores = np.full(self.max_slots, -1e9, dtype=np.float64)
        scores[idxs] = drive[idxs]
        if not learn:
            return int(np.argmax(scores + self.rng.normal(0.0, 1e-4, size=self.max_slots)))
        lg = (scores - scores.max()) / 0.20
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        return int(self.rng.choice(self.max_slots, p=pr))

    def select_ast_patch(
        self,
        stdout_txt: str,
        goal_s: int,
        *,
        learn: bool,
        infer_steps: int = 32,
    ) -> Tuple[int, int]:
        ext = self._encode(stdout_txt, self.d_ext)
        eff_des = self.protos[int(goal_s)].copy()
        for _ in range(infer_steps):
            self.step_cortex(
                ext=ext,
                mot_file=None,
                mot_op=None,
                eff=eff_des,
                learn=False,
                a_ext=2.2,
                a_eff=2.2,
                b_nov=1.4,
            )
        fs = decode_motor_scores(self._pred(self.p_file, self.state.x))
        os_ = decode_motor_scores(self._pred(self.p_op, self.state.x))
        e_err = float(np.sqrt(np.mean((eff_des - self._pred(self.p_eff, self.state.x)) ** 2)))
        x_err = float(np.sqrt(np.mean((self.s_thal - self._pred(self.p_ext, self.state.x)) ** 2)))
        unc = min(e_err + 0.5 * x_err, 2.0)
        joint = (fs[:, None] + os_[None, :]) - (
            1.8 * unc * self.pair_fatigue[goal_s] if learn else 0.8 * self.pair_fatigue[goal_s]
        )
        flat = joint.reshape(16)
        temp = (0.14 + 0.65 * e_err + 0.45 * x_err) if learn else 0.04
        lg = (flat - flat.max()) / max(temp, 0.03)
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        choice = int(self.rng.choice(16, p=pr))
        f_id, op_id = divmod(choice, 4)
        self.pair_fatigue[goal_s] *= 0.82
        self.pair_fatigue[goal_s, f_id, op_id] += 1.0
        return f_id, op_id

    def observe(
        self,
        prev_stdout: str,
        goal_s: int,
        f_id: int,
        op_id: int,
        active_before: NDArray[np.float64],
        active_after: NDArray[np.float64],
        patch_rc: int,
        *,
        learn: bool,
    ) -> Optional[int]:
        """Strictly sandbox-blind local learning from exit code & traceback disappearance."""
        cleared_idxs = (
            np.flatnonzero((active_before > 0.5) & (active_after < 0.5))
            if patch_rc == 0
            else np.array([], dtype=int)
        )
        cleared_s = int(cleared_idxs[0]) if len(cleared_idxs) > 0 else None
        if cleared_s is not None:
            if learn and self.use_prefrontal and self.blocked_trace[cleared_s] > 0.1:
                delta = 0.55 * self.blocked_trace[cleared_s] * self.cleared_trace
                delta[cleared_s] = 0.0
                self.w_pre[cleared_s] = np.clip(self.w_pre[cleared_s] + delta, 0.0, 1.0)
            self.goal_fatigue[cleared_s] = 0.0
            self.pair_fatigue[cleared_s] = 0.0
            self.goal_fatigue *= 0.45
            self.cleared_trace *= 0.65
            self.cleared_trace[cleared_s] = 1.0
            self.blocked_trace[cleared_s] = 0.0
            if learn:
                mf = encode_motor(f_id)
                mo = encode_motor(op_id)
                eff = self.protos[cleared_s].copy()
                ext_base = self._encode(prev_stdout, self.d_ext)
                for _ in range(18):
                    ext_t = ext_base + self.rng.normal(0.0, 0.18, size=self.d_ext)
                    self.step_cortex(ext=ext_t, mot_file=mf, mot_op=mo, eff=eff, learn=True)
                for _ in range(6):
                    self.step_cortex(learn=True)
        else:
            if patch_rc == 2:
                self.goal_fatigue[goal_s] += 1.0
                self.blocked_trace[goal_s] = min(self.blocked_trace[goal_s] + 1.0, 1.0)
                self.pair_fatigue[goal_s, f_id, op_id] = max(0.0, self.pair_fatigue[goal_s, f_id, op_id] - 1.0)
            elif patch_rc == 3:
                self.pair_fatigue[goal_s, f_id, op_id] += 1.5
            else:
                self.goal_fatigue[goal_s] += 0.25
        return cleared_s


def run_ast_incident(
    agent: Optional[ASTDiffLivingAgent],
    repo: str,
    init_faults: NDArray[np.float64],
    rng_w: np.random.Generator,
    *,
    max_steps: int = 16,
    learn: bool = True,
    inject_reg: bool = False,
    cascade: bool = False,
    record_trace: bool = False,
) -> Tuple[float, int, int, float, List[Dict]]:
    """Run one template-free AST synthesis incident with guaranteed temp dir cleanup."""
    with RealASTRepoSandbox(repo, init_faults, rng_w, cascade=cascade) as sb:
        if agent is not None:
            agent.reset_wm()
        out_txt, err_txt, rc = sb.run_tests()
        opt_steps = (
            int(np.sum(init_faults))
            + (1 if cascade and init_faults[1] > 0.5 and init_faults[2] < 0.5 else 0)
            + (1 if inject_reg else 0)
        )
        reg_done = False
        wasted = 0
        steps = 0
        trace: List[Dict] = []
        files = sb.spec["files"]
        pkg_name = str(sb.spec["pkg"])
        assert isinstance(files, tuple)

        for step_idx in range(max_steps):
            if rc == 0:
                break
            injected_event: Optional[str] = None
            blk_cnt = len([b for b in err_txt.split("\n\n") if b.strip()])
            if inject_reg and (not reg_done) and blk_cnt == 2 and sb._module_contract_ok(0):
                sb.inject_source_regression()
                out_txt, err_txt, rc = sb.run_tests()
                reg_done = True
                injected_event = f"REVERTED_{pkg_name}/{files[0]}"

            tb_before = err_txt
            if agent is None:
                goal_s = -1
                f_id = int(rng_w.integers(0, 4))
                op_id = int(rng_w.integers(0, 4))
                diff_txt, patch_err, prc = sb.apply_ast_diff(f_id, op_id)
                if prc == 0:
                    prev_cnt = len([b for b in err_txt.split("\n\n") if b.strip()])
                    next_out, next_err, next_rc = sb.run_tests()
                    cleared = len([b for b in next_err.split("\n\n") if b.strip()]) < prev_cnt
                    cleared_s: Optional[int] = 0 if cleared else None
                    if cleared:
                        out_txt, err_txt, rc = next_out, next_err, next_rc
                    else:
                        sb.revert_last_patch()
                else:
                    next_err = err_txt
                    cleared_s = None
                    cleared = False
                slots_before: List[int] = []
                slots_after: List[int] = []
            else:
                active_before = agent.perceive_tracebacks(err_txt, learn=learn)
                goal_s = agent.select_subgoal(active_before, learn=learn)
                f_id, op_id = agent.select_ast_patch(out_txt, goal_s, learn=learn)
                diff_txt, patch_err, prc = sb.apply_ast_diff(f_id, op_id)
                if prc == 0:
                    next_out, next_err, next_rc = sb.run_tests()
                    active_after = agent.perceive_tracebacks(next_err, learn=learn)
                    cleared_s = agent.observe(
                        out_txt,
                        goal_s,
                        f_id,
                        op_id,
                        active_before,
                        active_after,
                        prc,
                        learn=learn,
                    )
                    if cleared_s is not None:
                        out_txt, err_txt, rc = next_out, next_err, next_rc
                    else:
                        sb.revert_last_patch()
                    cleared = cleared_s is not None
                else:
                    active_after = active_before
                    next_err = err_txt
                    cleared_s = agent.observe(
                        out_txt,
                        goal_s,
                        f_id,
                        op_id,
                        active_before,
                        active_before,
                        prc,
                        learn=learn,
                    )
                    cleared = False
                slots_before = [int(i) for i in np.flatnonzero(active_before > 0.5)]
                slots_after = [int(i) for i in np.flatnonzero(active_after > 0.5)]

            steps += 1
            if not cleared:
                wasted += 1

            if record_trace:
                entry: Dict[str, object] = {
                    "step": step_idx + 1,
                    "active_slots_before": slots_before,
                    "active_slots_after": slots_after,
                    "subgoal_slot": goal_s,
                    "cleared_slot": cleared_s,
                    "file_slot": f_id,
                    "file_patched": f"{pkg_name}/{files[TOOL_MAPS[repo][f_id]]}",
                    "ast_op_id": op_id,
                    "ast_op_name": AST_OP_NAMES[op_id],
                    "patch_exit_code": prc,
                    "test_exit_code": rc,
                    "unified_diff": diff_txt,
                    "patch_stderr": patch_err,
                    "traceback_stderr_before": tb_before,
                    "traceback_stderr_after": next_err,
                }
                if injected_event is not None:
                    entry["event"] = injected_event
                trace.append(entry)

        solved = float(rc == 0)
        eff = float(opt_steps / max(steps, 1)) if solved else 0.0
        return solved, steps, wasted, eff, trace


def run_single_seed(
    *,
    seed: int,
    use_recency_hab: bool = True,
    use_prefrontal: bool = True,
    use_err_orth: bool = True,
    use_adaptive: bool = True,
    hill_release: bool = True,
    is_random: bool = False,
    collect_traces: bool = False,
) -> Dict:
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else ASTDiffLivingAgent(
            seed=seed,
            use_recency_hab=use_recency_hab,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    if agent is not None:
        for i in range(22):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_ast_incident(agent, "A", f0, rw, max_steps=44, learn=True)

    def eval_repo(rp: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, ws, effs = [], [], []
        first_trace: List[Dict] = []
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            s, _, w, e, tr = run_ast_incident(
                agent,
                rp,
                f0,
                rw,
                max_steps=int(f0.sum()) + 1,
                learn=False,
                record_trace=(record_first and idx == 0),
            )
            sols.append(s)
            ws.append(w)
            effs.append(e)
            if record_first and idx == 0:
                first_trace = tr
        return float(np.mean(sols)), float(np.mean(ws)), float(np.mean(effs)), first_trace

    a1_s, a1_w, a1_e, tr_a1 = eval_repo("A", record_first=collect_traces)
    casc_s, _, casc_w, _, tr_casc = run_ast_incident(
        agent,
        "A",
        np.array([0, 1, 0, 1], dtype=np.float64),
        rw,
        max_steps=4,
        learn=False,
        cascade=True,
        record_trace=collect_traces,
    )
    reg_s, _, reg_w, _, tr_reg = run_ast_incident(
        agent,
        "A",
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=7,
        learn=False,
        inject_reg=True,
        record_trace=collect_traces,
    )

    if agent is not None:
        rf = np.random.default_rng(seed + 999)
        for _ in range(16):
            fake_out = f"FAKE_REPO_{int(rf.integers(10000, 99999))} WORKER_{int(rf.integers(10000, 99999))}"
            fake_err = (
                f"Traceback fake\n"
                f"  File '/tmp/x{int(rf.integers(10000, 99999))}.py'\n"
                f"RuntimeError: burst_{int(rf.integers(10000, 99999))}"
            )
            efk = agent._encode(fake_out, agent.d_ext)
            dfk = agent._encode(fake_err, agent.d_err)
            mfk = encode_motor(int(rf.integers(0, 4)))
            mok = encode_motor(int(rf.integers(0, 4)))
            for _ in range(4):
                agent.step_cortex(ext=efk, mot_file=mfk, mot_op=mok, eff=dfk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_repo("A")

    if agent is not None:
        for i in range(20):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_ast_incident(agent, "B", f0, rw, max_steps=44, learn=True)
    b_s, b_w, b_e, tr_b = eval_repo("B", record_first=collect_traces)
    ar_s, ar_w, ar_e, tr_ar = eval_repo("A", record_first=collect_traces)

    n_slots = float(agent.n_slots) if agent is not None else 0.0
    metrics: Dict = {
        "n_slots": n_slots,
        "a1_solve": a1_s,
        "a1_wasted": a1_w,
        "a1_eff": a1_e,
        "casc_solve": casc_s,
        "casc_wasted": float(casc_w),
        "reg_solve": reg_s,
        "reg_wasted": float(reg_w),
        "shk_solve": shk_s,
        "b_solve": b_s,
        "b_wasted": b_w,
        "b_eff": b_e,
        "a_ret_solve": ar_s,
        "a_ret_wasted": ar_w,
        "a_ret_eff": ar_e,
    }
    if collect_traces and agent is not None:
        k = agent.n_slots
        metrics["n_slots_discovered"] = int(k)
        metrics["slot_hits"] = [int(x) for x in agent.slot_hits[:k]]
        metrics["w_pre_active_submatrix"] = np.round(agent.w_pre[:k, :k], 3).tolist()
        metrics["traces"] = {
            "repo_a_ast_synthesis": tr_a1,
            "real_cross_file_zerodiv_cascade": tr_casc,
            "live_source_regression": tr_reg,
            "repo_b_ast_synthesis": tr_b,
            "repo_a_zero_shot_return": tr_ar,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 5-arm multi-seed benchmark on template-free AST / unified-diff synthesis."""
    t0 = time.time()
    RealASTRepoSandbox.total_subprocesses = 0

    all_arms = [
        (
            name,
            dict(
                use_recency_hab=rh,
                use_prefrontal=pf,
                use_err_orth=eo,
                use_adaptive=ad,
                hill_release=hl,
                is_random=False,
            ),
        )
        for name, rh, pf, eo, ad, hl in ARMS
    ] + [("random_agent", dict(is_random=True))]

    metric_keys = [
        "n_slots",
        "a1_solve",
        "a1_wasted",
        "a1_eff",
        "casc_solve",
        "casc_wasted",
        "reg_solve",
        "reg_wasted",
        "shk_solve",
        "b_solve",
        "b_wasted",
        "b_eff",
        "a_ret_solve",
        "a_ret_wasted",
        "a_ret_eff",
    ]
    results: Dict[str, Dict] = {}
    seed0_artifacts: Dict = {}

    for arm_name, kwargs in all_arms:
        per_seed: List[Dict] = []
        for s in seeds:
            collect = arm_name == "living_ast_full" and s == seeds[0]
            m = run_single_seed(seed=int(s), collect_traces=collect, **kwargs)
            if collect:
                seed0_artifacts["n_slots_discovered"] = m.pop("n_slots_discovered")
                seed0_artifacts["slot_hits"] = m.pop("slot_hits")
                seed0_artifacts["w_pre_active_submatrix"] = m.pop("w_pre_active_submatrix")
                seed0_artifacts["traces"] = m.pop("traces")
            per_seed.append(m)

        mean_m = {k: float(np.mean([r[k] for r in per_seed])) for k in metric_keys}
        std_m = {k: float(np.std([r[k] for r in per_seed])) for k in metric_keys}
        results[arm_name] = {
            "config": kwargs,
            "mean": mean_m,
            "std": std_m,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:16s}] "
            f"slots={mean_m['n_slots']:.1f} | "
            f"A1={mean_m['a1_solve']:.3f}(eff={mean_m['a1_eff']:.2f},w={mean_m['a1_wasted']:.2f}) | "
            f"casc={mean_m['casc_solve']:.2f} reg={mean_m['reg_solve']:.2f} | "
            f"Shk={mean_m['shk_solve']:.3f} | "
            f"B={mean_m['b_solve']:.3f}(eff={mean_m['b_eff']:.2f}) | "
            f"A_ret={mean_m['a_ret_solve']:.3f}(eff={mean_m['a_ret_eff']:.2f})",
            flush=True,
        )

    elapsed = time.time() - t0
    payload = {
        "seeds": list(seeds),
        "ast_op_names": list(AST_OP_NAMES),
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "total_cpython_subprocesses": RealASTRepoSandbox.total_subprocesses,
        "arms": results,
        "seed0_living_ast_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved results to {OUTPUT} ({elapsed:.2f}s, "
        f"total_cpython_subprocesses={RealASTRepoSandbox.total_subprocesses})",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
