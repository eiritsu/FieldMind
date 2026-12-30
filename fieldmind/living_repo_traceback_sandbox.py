"""Real multi-file Python repository sandbox with genuine CPython multi-line tracebacks.

Upgrades `living_raw_cli_sandbox.py` from single-line shell stderr to genuine multi-file Python
source repositories executed by fresh CPython interpreters (`subprocess.run([sys.executable, "-S", ...])`):
- Two distinct 4-file Python packages inside `tempfile.TemporaryDirectory`:
  - Repo A (`alpha_billing/`): `schema.py` (`NameError`), `config.py` (`ValueError`),
    `ledger.py` (`ZeroDivisionError`), `invoice_api.py` (`AttributeError`).
  - Repo B (`beta_telemetry/`): `protocol.py` (`ModuleNotFoundError`), `settings.py` (`TypeError`),
    `aggregator.py` (`IndexError`), `gateway.py` (`KeyError`).
- Every test run spawns a real CPython subprocess executing `tests/run_suite.py` in randomized
  test order, producing real multi-line `Traceback (most recent call last):` blocks containing
  randomized macOS temp directory paths and Python 3.14 caret underlines (`^^^^^`).
- Genuine multi-file source patching on disk (`apply_patch(tool_id)`) gated by upstream module
  contracts (`cmd_rc = 2` on blocked patch, `cmd_rc = 0` + real `.py` rewrite when allowed).
- Real cross-file runtime API cascade (`cascade=True` on `[0, 1, 0, 1]`): patching
  `alpha_billing/config.py` flips `LEGACY_DIVISOR_FALLBACK` from `10000` to `0`, genuinely
  triggering a new CPython `ZeroDivisionError` multi-line traceback in `alpha_billing/ledger.py`.
- Stateless, zero-regex, zero-backprop, zero-LLM **Within-Block Habituated + Causal Recency
  Sensor** (`recency_habituated_sensor`) suppressing boilerplate (`^^^^^` and repeated temp paths)
  without regex or keyword lists.

Strictly ZERO `PROBE_BITS`, ZERO regex/keywords inside the agent, ZERO sandbox reference inside
the agent, ZERO LLM, ZERO prompts, ZERO external scalar reward, ZERO Q-table/RL, ZERO backprop,
ZERO replay buffers, ZERO hard-coded DAG inside the agent, and ZERO PyTorch autograd.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_repo_traceback_sandbox
"""

from __future__ import annotations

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

OUTPUT = Path(__file__).with_name("living_repo_traceback_sandbox_results.json")

REPO_SPECS: Dict[str, Dict[str, object]] = {
    "A": {
        "pkg": "alpha_billing",
        "banner": "REPO=alpha_billing PYTHON_BILLING_SUITE_V2",
        "noise_tags": ("pytest_cov", "gc_collect", "importlib_cache", "worker_pool", "io_flush"),
        "files": ("schema.py", "config.py", "ledger.py", "invoice_api.py"),
        "buggy": (
            "SCHEMA_REV = UNDEFINED_BILLING_REV\nCURRENCY = 'USD'\n",
            "RAW_TAX = 'bad_tax_rate'\nLEGACY_DIVISOR_FALLBACK = 0\ndef load_billing_config():\n    return {'tax_bps': int(RAW_TAX), 'mode': 'prod'}\n",
            "from alpha_billing.config import LEGACY_DIVISOR_FALLBACK\ndef compute_invoice_total(cents, tax_bps):\n    divisor = LEGACY_DIVISOR_FALLBACK\n    return cents + (cents * tax_bps) // divisor\n",
            "def render_invoice(total):\n    payload = {'total_cents': total}\n    return payload.total_cents\n",
        ),
        "cascade_config_buggy": (
            "RAW_TAX = 'bad_tax_rate'\nLEGACY_DIVISOR_FALLBACK = 10000\ndef load_billing_config():\n    return {'tax_bps': int(RAW_TAX), 'mode': 'legacy'}\n"
        ),
        "fixed": (
            "SCHEMA_REV = 2\nCURRENCY = 'USD'\n",
            "RAW_TAX = '825'\nLEGACY_DIVISOR_FALLBACK = 0\ndef load_billing_config():\n    return {'tax_bps': int(RAW_TAX), 'mode': 'prod'}\n",
            "def compute_invoice_total(cents, tax_bps):\n    divisor = 10000\n    return cents + (cents * tax_bps) // divisor\n",
            "def render_invoice(total):\n    payload = {'total_cents': total}\n    return payload['total_cents']\n",
        ),
        "runner": """import random, sys, traceback
sys.path.insert(0, '.')
print('REPO=alpha_billing PYTHON_BILLING_SUITE_V2')
def t0():
    import alpha_billing.schema as s
    assert s.SCHEMA_REV == 2
def t1():
    import alpha_billing.config as c
    assert c.load_billing_config()['tax_bps'] == 825
def t2():
    import alpha_billing.ledger as l
    assert l.compute_invoice_total(10000, 825) == 10825
def t3():
    import alpha_billing.invoice_api as a
    assert a.render_invoice(10825) == 10825
tests = [('test_billing_schema', t0), ('test_billing_config', t1), ('test_billing_ledger', t2), ('test_invoice_api', t3)]
random.shuffle(tests)
blocks = []
for name, fn in tests:
    try:
        fn()
    except Exception:
        blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())
if blocks:
    sys.stderr.write('\\n\\n'.join(blocks) + '\\n')
    sys.exit(1)
sys.exit(0)
""",
    },
    "B": {
        "pkg": "beta_telemetry",
        "banner": "REPO=beta_telemetry PYTHON_TELEMETRY_SUITE_V4",
        "noise_tags": ("telemetry_rx", "ringbuf_sync", "udp_socket", "metric_flush", "clock_skew"),
        "files": ("protocol.py", "settings.py", "aggregator.py", "gateway.py"),
        "buggy": (
            "from beta_telemetry._missing_wire import PROTO_MAGIC\n",
            "SAMPLE_RATE = None\ndef read_telemetry_settings():\n    return {'hz': float(SAMPLE_RATE)}\n",
            "def aggregate_window(samples):\n    return samples[99] / len(samples)\n",
            "def format_packet(avg):\n    meta = {'host': 'edge-west'}\n    return f\"{meta['endpoint_url']}:{avg:.1f}\"\n",
        ),
        "fixed": (
            "PROTO_MAGIC = 0xBEEF\n",
            "SAMPLE_RATE = '60.0'\ndef read_telemetry_settings():\n    return {'hz': float(SAMPLE_RATE)}\n",
            "def aggregate_window(samples):\n    return sum(samples) / len(samples)\n",
            "def format_packet(avg):\n    meta = {'endpoint_url': 'udp://edge-west:9000'}\n    return f\"{meta['endpoint_url']}:{avg:.1f}\"\n",
        ),
        "runner": """import random, sys, traceback
sys.path.insert(0, '.')
print('REPO=beta_telemetry PYTHON_TELEMETRY_SUITE_V4')
def t0():
    import beta_telemetry.protocol as p
    assert p.PROTO_MAGIC == 0xBEEF
def t1():
    import beta_telemetry.settings as s
    assert s.read_telemetry_settings()['hz'] == 60.0
def t2():
    import beta_telemetry.aggregator as g
    assert g.aggregate_window([2.0, 4.0]) == 3.0
def t3():
    import beta_telemetry.gateway as w
    assert w.format_packet(3.0) == 'udp://edge-west:9000:3.0'
tests = [('test_wire_protocol', t0), ('test_sensor_settings', t1), ('test_window_aggregator', t2), ('test_udp_gateway', t3)]
random.shuffle(tests)
blocks = []
for name, fn in tests:
    try:
        fn()
    except Exception:
        blocks.append(f'FAIL: {name}\\n' + traceback.format_exc().strip())
if blocks:
    sys.stderr.write('\\n\\n'.join(blocks) + '\\n')
    sys.exit(1)
sys.exit(0)
""",
    },
}

ARMS: Tuple[Tuple[str, bool, bool, bool, bool, bool], ...] = (
    # (name, use_recency_hab, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_tb_full", True, True, True, True, True),
    ("raw_bag_no_hab", False, True, True, True, True),
    ("flat_no_pfc", True, False, True, True, True),
    ("no_err_orth", True, True, False, True, True),
    ("hebbian_no_tag", True, True, False, False, True),
)


def recency_habituated_sensor(text: str, dim: int = 48) -> NDArray[np.float64]:
    """Zero-backprop, zero-LLM, zero-regex stateless sensory encoder.

    Combines within-block unique byte 3-gram habituation (suppressing repeated `^^^^^` and
    duplicated temp paths) with bottom-to-top causal recency weighting (`0.25 -> 1.0`).
    """
    vec = np.zeros(dim, dtype=np.float64)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    n_lines = max(len(lines), 1)
    seen = set()
    for idx in range(n_lines - 1, -1, -1):
        w = 0.25 + 0.75 * (float(idx) / max(n_lines - 1, 1))
        raw = f" {lines[idx]} ".encode("utf-8", errors="ignore")
        for i in range(len(raw) - 2):
            tri = raw[i : i + 3]
            if tri in seen:
                continue
            seen.add(tri)
            h = ((2166136261 ^ tri[0]) * 16777619) & 0xFFFFFFFF
            h = ((h ^ tri[1]) * 16777619) & 0xFFFFFFFF
            h = ((h ^ tri[2]) * 16777619) & 0xFFFFFFFF
            vec[h % dim] += w if ((h >> 16) & 1) == 0 else -w
    vec -= vec.mean()
    nrm = float(np.linalg.norm(vec))
    return (vec / nrm) * np.sqrt(float(dim)) if nrm > 1e-12 else vec


class RealRepoSandbox:
    """Real multi-file Python repository sandbox with genuine CPython multi-line tracebacks."""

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
        self.tool_map = TOOL_MAPS[repo]
        self.rng = rng
        self.cascade = bool(cascade)
        self.subprocess_count = 0

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_repo_{repo}_")
        self.root = Path(self._tmp.name)
        pkg_name = str(self.spec["pkg"])
        self.pkg_dir = self.root / pkg_name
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
        fixed = self.spec["fixed"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple) and isinstance(fixed, tuple)

        for idx, fname in enumerate(files):
            if cascade and repo == "A" and idx == 1 and faults_arr[1] > 0.5 and faults_arr[2] < 0.5:
                # Cascade setup: config.py carries legacy fallback so ledger.py passes until config.py is patched!
                (self.pkg_dir / fname).write_text(str(self.spec["cascade_config_buggy"]), encoding="utf-8")
            elif cascade and repo == "A" and idx == 2 and faults_arr[1] > 0.5 and faults_arr[2] < 0.5:
                # ledger.py imports LEGACY_DIVISOR_FALLBACK -> breaks with ZeroDivisionError after config patch!
                (self.pkg_dir / fname).write_text(buggy[2], encoding="utf-8")
            elif faults_arr[idx] > 0.5:
                (self.pkg_dir / fname).write_text(buggy[idx], encoding="utf-8")
            else:
                (self.pkg_dir / fname).write_text(fixed[idx], encoding="utf-8")

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealRepoSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _file_is_fixed(self, idx: int) -> bool:
        files = self.spec["files"]
        fixed = self.spec["fixed"]
        assert isinstance(files, tuple) and isinstance(fixed, tuple)
        content = (self.pkg_dir / files[idx]).read_text(encoding="utf-8")
        return content == fixed[idx]

    def run_tests(self) -> Tuple[str, str, int]:
        """Spawn a genuine fresh CPython interpreter running `tests/run_suite.py` on disk."""
        env = os.environ.copy()
        env["FM_SHUFFLE_SEED"] = str(int(self.rng.integers(0, 2**31 - 1)))
        res = subprocess.run(
            [sys.executable, "-B", "-S", "tests/run_suite.py"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.subprocess_count += 1
        RealRepoSandbox.total_subprocesses += 1
        noise_tags = self.spec["noise_tags"]
        assert isinstance(noise_tags, tuple)
        tag = str(self.rng.choice(noise_tags))
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 250))
        stdout_txt = f"{res.stdout.strip()} | [INFO] {tag} worker={req} dur={lat}ms"
        return stdout_txt, res.stderr.strip(), int(res.returncode)

    def apply_patch(self, tool_id: int) -> Tuple[str, str, int]:
        """Rewrite real Python source file on disk, gated by upstream module contracts."""
        op_idx = self.tool_map[int(tool_id)]
        files = self.spec["files"]
        fixed = self.spec["fixed"]
        assert isinstance(files, tuple) and isinstance(fixed, tuple)
        fname = files[op_idx]
        pkg_name = str(self.spec["pkg"])
        banner = str(self.spec["banner"])
        if self._file_is_fixed(op_idx):
            return f"{banner}\npatch noop: {pkg_name}/{fname} already clean", "", 0
        for req in TRUE_PRECONDS[op_idx]:
            if not self._file_is_fixed(req):
                req_file = files[req]
                err = (
                    f"PatchRejectedError: cannot apply patch to {pkg_name}/{fname} "
                    f"while upstream {pkg_name}/{req_file} fails contract"
                )
                return banner, err, 2
        (self.pkg_dir / fname).write_text(fixed[op_idx], encoding="utf-8")
        return f"{banner}\npatch applied: {pkg_name}/{fname}", "", 0

    def inject_source_regression(self) -> None:
        """External bad merge: overwrite module 0 `.py` file back to buggy code on disk."""
        files = self.spec["files"]
        buggy = self.spec["buggy"]
        assert isinstance(files, tuple) and isinstance(buggy, tuple)
        (self.pkg_dir / files[0]).write_text(buggy[0], encoding="utf-8")


class TracebackLivingAgent:
    """Pure raw multi-line traceback living agent (zero PROBE_BITS, zero regex, zero reward, zero backprop)."""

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
        self.b_mot = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))

        self.p_ext = PlasticBridgeState.zeros(d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_mot = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_eff = PlasticBridgeState.zeros(d_err, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.s_thal = np.zeros(d_ext, dtype=np.float64)

        self.n_slots = 0
        self.protos = np.zeros((max_slots, d_err), dtype=np.float64)
        self.slot_hits = np.zeros(max_slots, dtype=np.float64)

        self.w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
        self.goal_fatigue = np.zeros(max_slots, dtype=np.float64)
        self.m_fatigue = np.zeros((max_slots, 4), dtype=np.float64)
        self.blocked_trace = np.zeros(max_slots, dtype=np.float64)
        self.cleared_trace = np.zeros(max_slots, dtype=np.float64)

    def _encode(self, text: str, dim: int) -> NDArray[np.float64]:
        if self.use_recency_hab:
            return recency_habituated_sensor(text, dim)
        return raw_text_sensor(text, dim)

    def reset_wm(self) -> None:
        self.goal_fatigue[:] = 0.0
        self.m_fatigue[:] = 0.0
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def perceive_tracebacks(self, stderr_txt: str, *, learn: bool) -> NDArray[np.float64]:
        """Self-organize blank-line-separated multi-line traceback blocks via cosine competition."""
        active = np.zeros(self.max_slots, dtype=np.float64)
        blocks = [blk.strip() for blk in stderr_txt.split("\n\n") if blk.strip()]
        for blk in blocks:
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
        mot: Optional[NDArray[np.float64]] = None,
        eff: Optional[NDArray[np.float64]] = None,
        dt: float = 0.1,
        learn: bool = True,
        a_ext: float = 1.6,
        a_mot: float = 1.0,
        a_eff: float = 1.6,
        b_nov: float = 3.8,
    ) -> LivingState:
        pe = self.p_ext.effective()
        pm = self.p_mot.effective()
        pf = self.p_eff.effective()
        x_prev = self.state.x.copy()
        n_f = float(self.n)
        h_pc = np.zeros(self.n, dtype=np.float64)
        r2_sum = 0.0
        active_mods = 0

        ext_in: Optional[NDArray[np.float64]] = None
        if ext is not None:
            self.s_thal += (dt / 0.4) * (ext - self.s_thal)
            ext_in = self.s_thal
            ee = ext_in - (pe @ x_prev) / n_f
            r2_sum += float(np.mean(ee ** 2))
            active_mods += 1
            h_pc += a_ext * ((pe.T @ ee) / float(self.d_ext))
        else:
            self.s_thal += (dt / 0.4) * (0.0 - self.s_thal)

        if mot is not None:
            em = mot - (pm @ x_prev) / n_f
            r2_sum += float(np.mean(em ** 2))
            active_mods += 1
            h_pc += a_mot * ((pm.T @ em) / 4.0)

        if eff is not None:
            ef = eff - (pf @ x_prev) / n_f
            r2_sum += float(np.mean(ef ** 2))
            active_mods += 1
            h_pc += a_eff * ((pf.T @ ef) / float(self.d_err))

        h = h_pc
        if active_mods > 0 and b_nov > 0.0 and ext_in is not None and eff is not None:
            r2 = r2_sum / float(active_mods)
            gate = r2 / (r2 + 0.30 * 0.30)
            ap = np.tanh(2.4 * (self.b_ext @ ext_in))
            ba = np.tanh(2.4 * ((self.b_eff @ eff) + (0.25 * (self.b_mot @ mot) if mot is not None else 0.0)))
            z = ap * ba
            z -= z.mean()
            z /= max(float(np.std(z)), 1e-6)
            h = (1.0 - 0.75 * gate) * h_pc + b_nov * gate * np.tanh(2.0 * z)

        self.state, _, _ = self.field.advance(self.state, dt, dt=dt, drive=np.clip(h, -8.0, 8.0), learn=learn)
        np.clip(self.state.f, -0.25, 0.25, out=self.state.f)
        np.clip(self.state.s, -0.25, 0.25, out=self.state.s)
        if self.state.c is not None:
            np.clip(self.state.c, -20.0, 20.0, out=self.state.c)
        if self.state.q is not None:
            np.clip(self.state.q, 0.0, 50.0, out=self.state.q)
        if self.state.theta_c is not None:
            np.clip(self.state.theta_c, 0.0, 20.0, out=self.state.theta_c)

        if learn:
            x_post = self.state.x
            pre = (x_post - (self.state.s @ x_post)) if self.use_err_orth else x_post
            z0 = np.zeros(self.n, dtype=np.float64)
            step_error_orthogonal_bridge(
                self.p_ext,
                pre if ext_in is not None else z0,
                (ext_in - (pe @ x_post) / n_f) if ext_in is not None else np.zeros(self.d_ext),
                dt=dt,
                eta=3.6 if ext_in is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_mot,
                pre if mot is not None else z0,
                (mot - (pm @ x_post) / n_f) if mot is not None else np.zeros(4),
                dt=dt,
                eta=4.2 if mot is not None else 0.0,
                c_floor=0.60,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_eff,
                pre if eff is not None else z0,
                (eff - (pf @ x_post) / n_f) if eff is not None else np.zeros(self.d_err),
                dt=dt,
                eta=3.6 if eff is not None else 0.0,
                c_floor=0.80,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            for br in (self.p_ext, self.p_mot, self.p_eff):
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

    def select_tool(
        self,
        stdout_txt: str,
        goal_s: int,
        *,
        learn: bool,
        infer_steps: int = 32,
    ) -> int:
        ext = self._encode(stdout_txt, self.d_ext)
        eff_des = self.protos[int(goal_s)].copy()
        for _ in range(infer_steps):
            self.step_cortex(ext=ext, mot=None, eff=eff_des, learn=False, a_ext=2.2, a_eff=2.2, b_nov=1.4)
        ms = decode_motor_scores(self._pred(self.p_mot, self.state.x))
        e_err = float(np.sqrt(np.mean((eff_des - self._pred(self.p_eff, self.state.x)) ** 2)))
        x_err = float(np.sqrt(np.mean((self.s_thal - self._pred(self.p_ext, self.state.x)) ** 2)))
        unc = min(e_err + 0.5 * x_err, 2.0)
        sc = ms - (1.5 * unc * self.m_fatigue[goal_s] if learn else 0.6 * self.m_fatigue[goal_s])
        temp = (0.16 + 0.7 * e_err + 0.5 * x_err) if learn else 0.04
        lg = (sc - sc.max()) / max(temp, 0.03)
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        tool = int(self.rng.choice(4, p=pr))
        self.m_fatigue[goal_s] *= 0.60
        self.m_fatigue[goal_s, tool] += 1.0
        return tool

    def observe(
        self,
        prev_stdout: str,
        goal_s: int,
        tool: int,
        active_before: NDArray[np.float64],
        active_after: NDArray[np.float64],
        cmd_rc: int,
        *,
        learn: bool,
    ) -> Optional[int]:
        """Strictly sandbox-blind local learning from stdout, exit code, and traceback disappearance."""
        cleared_idxs = (
            np.flatnonzero((active_before > 0.5) & (active_after < 0.5))
            if cmd_rc == 0
            else np.array([], dtype=int)
        )
        cleared_s = int(cleared_idxs[0]) if len(cleared_idxs) > 0 else None
        blocked = cmd_rc == 2
        if cleared_s is not None:
            if learn and self.use_prefrontal and self.blocked_trace[cleared_s] > 0.1:
                delta = 0.55 * self.blocked_trace[cleared_s] * self.cleared_trace
                delta[cleared_s] = 0.0
                self.w_pre[cleared_s] = np.clip(self.w_pre[cleared_s] + delta, 0.0, 1.0)
            self.goal_fatigue[cleared_s] = 0.0
            self.goal_fatigue *= 0.45
            self.cleared_trace *= 0.65
            self.cleared_trace[cleared_s] = 1.0
            self.blocked_trace[cleared_s] = 0.0
            if learn:
                mot = encode_motor(tool)
                eff = self.protos[cleared_s].copy()
                ext_base = self._encode(prev_stdout, self.d_ext)
                for _ in range(18):
                    ext_t = ext_base + self.rng.normal(0.0, 0.18, size=self.d_ext)
                    self.step_cortex(ext=ext_t, mot=mot, eff=eff, learn=True)
                for _ in range(6):
                    self.step_cortex(learn=True)
        else:
            if blocked:
                self.goal_fatigue[goal_s] += 1.0
                self.blocked_trace[goal_s] = min(self.blocked_trace[goal_s] + 1.0, 1.0)
            else:
                self.goal_fatigue[goal_s] += 0.25
        return cleared_s


def measure_traceback_sensor_separation(dim: int = 48, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Compare `recency_habituated_sensor` vs naive `raw_text_sensor` across distinct temp dirs."""
    rng_c = np.random.default_rng(seed)
    blocks_by_key: Dict[Tuple[str, str], List[str]] = {}
    all_blocks_trial0: List[str] = []

    for repo in ("A", "B"):
        for trial in (0, 1):
            with RealRepoSandbox(repo, np.array([1, 1, 1, 1], dtype=np.float64), rng_c) as sb:
                _, err_txt, _ = sb.run_tests()
                for blk in (b.strip() for b in err_txt.split("\n\n") if b.strip()):
                    key = (repo, blk.splitlines()[0])
                    blocks_by_key.setdefault(key, []).append(blk)
                    if trial == 0:
                        all_blocks_trial0.append(blk)

    def _cos(u: NDArray[np.float64], v: NDArray[np.float64]) -> float:
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

    keys = sorted(blocks_by_key.keys())
    out: Dict[str, Dict[str, float]] = {}
    for label, enc_fn in (("recency_habituated", recency_habituated_sensor), ("naive_raw_bag", raw_text_sensor)):
        vecs = {k: [enc_fn(b, dim) for b in blocks_by_key[k]] for k in keys}
        same = [_cos(vecs[k][0], vecs[k][1]) for k in keys]
        diff_w = [
            _cos(vecs[k1][0], vecs[k2][1])
            for i, k1 in enumerate(keys)
            for j, k2 in enumerate(keys)
            if i < j and k1[0] == k2[0]
        ]
        diff_c = [
            _cos(vecs[k1][0], vecs[k2][1])
            for i, k1 in enumerate(keys)
            for j, k2 in enumerate(keys)
            if i < j and k1[0] != k2[0]
        ]
        protos: List[NDArray[np.float64]] = []
        for blk in all_blocks_trial0:
            v = enc_fn(blk, dim)
            if not any(_cos(p, v) >= 0.82 for p in protos):
                protos.append(v)
        out[label] = {
            "same_min": float(min(same)),
            "same_mean": float(np.mean(same)),
            "diff_within_max": float(max(diff_w)),
            "diff_cross_max": float(max(diff_c)),
            "slots_discovered": float(len(protos)),
        }
    return out


def run_repo_incident(
    agent: Optional[TracebackLivingAgent],
    repo: str,
    init_faults: NDArray[np.float64],
    rng_w: np.random.Generator,
    *,
    max_steps: int = 8,
    learn: bool = True,
    inject_reg: bool = False,
    cascade: bool = False,
    record_trace: bool = False,
) -> Tuple[float, int, int, float, List[Dict]]:
    """Run one multi-file repo repair incident with guaranteed temp dir cleanup."""
    with RealRepoSandbox(repo, init_faults, rng_w, cascade=cascade) as sb:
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
            if inject_reg and (not reg_done) and blk_cnt == 2 and sb._file_is_fixed(0):
                sb.inject_source_regression()
                out_txt, err_txt, rc = sb.run_tests()
                reg_done = True
                injected_event = f"REVERTED_{pkg_name}/{files[0]}"

            test_out_before = out_txt
            tb_before = err_txt
            if agent is None:
                goal_s = -1
                tool = int(rng_w.integers(0, 4))
                patch_out, patch_err, patch_rc = sb.apply_patch(tool)
                prev_cnt = len([b for b in err_txt.split("\n\n") if b.strip()])
                next_out, next_err, rc = sb.run_tests()
                next_cnt = len([b for b in next_err.split("\n\n") if b.strip()])
                cleared_s: Optional[int] = 0 if (patch_rc == 0 and next_cnt < prev_cnt) else None
                slots_before: List[int] = []
                slots_after: List[int] = []
            else:
                active_before = agent.perceive_tracebacks(err_txt, learn=learn)
                goal_s = agent.select_subgoal(active_before, learn=learn)
                tool = agent.select_tool(out_txt, goal_s, learn=learn)
                patch_out, patch_err, patch_rc = sb.apply_patch(tool)
                next_out, next_err, rc = sb.run_tests()
                active_after = agent.perceive_tracebacks(next_err, learn=learn)
                cleared_s = agent.observe(
                    out_txt,
                    goal_s,
                    tool,
                    active_before,
                    active_after,
                    patch_rc,
                    learn=learn,
                )
                slots_before = [int(i) for i in np.flatnonzero(active_before > 0.5)]
                slots_after = [int(i) for i in np.flatnonzero(active_after > 0.5)]

            out_txt, err_txt = next_out, next_err
            steps += 1
            if cleared_s is None:
                wasted += 1

            if record_trace:
                entry: Dict[str, object] = {
                    "step": step_idx + 1,
                    "active_slots_before": slots_before,
                    "active_slots_after": slots_after,
                    "subgoal_slot": goal_s,
                    "cleared_slot": cleared_s,
                    "tool_id": tool,
                    "file_patched": f"{pkg_name}/{files[TOOL_MAPS[repo][tool]]}",
                    "patch_exit_code": patch_rc,
                    "test_exit_code": rc,
                    "test_stdout_before": test_out_before,
                    "traceback_stderr_before": tb_before,
                    "patch_stdout": patch_out,
                    "patch_stderr": patch_err,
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
    """Run all 5 lifecycle phases for one arm and seed on real multi-file Python repos."""
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else TracebackLivingAgent(
            seed=seed,
            use_recency_hab=use_recency_hab,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    # Phase 1: Live multi-file repair in Repo A (`alpha_billing`)
    if agent is not None:
        for i in range(18):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_repo_incident(agent, "A", f0, rw, max_steps=14, learn=True)

    def eval_repo(rp: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, ws, effs = [], [], []
        first_trace: List[Dict] = []
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            s, _, w, e, tr = run_repo_incident(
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

    # Phase 2a: Real cross-file `ZeroDivisionError` API cascade ([0, 1, 0, 1])
    casc_s, _, casc_w, _, tr_casc = run_repo_incident(
        agent,
        "A",
        np.array([0, 1, 0, 1], dtype=np.float64),
        rw,
        max_steps=4,
        learn=False,
        cascade=True,
        record_trace=collect_traces,
    )

    # Phase 2b: Real external source regression reverting `alpha_billing/schema.py` mid-repair
    reg_s, _, reg_w, _, tr_reg = run_repo_incident(
        agent,
        "A",
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=7,
        learn=False,
        inject_reg=True,
        record_trace=collect_traces,
    )

    # Phase 3: 16 brief noisy crash/traceback bursts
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
            for _ in range(4):
                agent.step_cortex(ext=efk, mot=mfk, eff=dfk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_repo("A")

    # Phase 4: Repo B (`beta_telemetry`) — distinct Python bugs, modules, AND swapped tool IDs!
    if agent is not None:
        for i in range(16):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_repo_incident(agent, "B", f0, rw, max_steps=14, learn=True)
    b_s, b_w, b_e, tr_b = eval_repo("B", record_first=collect_traces)

    # Phase 5: Zero-shot continuous return to Repo A (NO learning, NO reset)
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
            "repo_a_4file_repair": tr_a1,
            "real_cross_file_zerodiv_cascade": tr_casc,
            "live_source_regression": tr_reg,
            "repo_b_mutated_tools": tr_b,
            "repo_a_zero_shot_return": tr_ar,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 6-arm multi-seed benchmark on real multi-file Python repos."""
    t0 = time.time()
    RealRepoSandbox.total_subprocesses = 0
    sep = measure_traceback_sensor_separation(dim=48, seed=0)
    for label, stats in sep.items():
        print(
            f"Sensor[{label:18s}]: same_min={stats['same_min']:.3f} mean={stats['same_mean']:.3f} | "
            f"diff_w_max={stats['diff_within_max']:.3f} diff_c_max={stats['diff_cross_max']:.3f} | "
            f"slots={stats['slots_discovered']:.0f}",
            flush=True,
        )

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
            collect = arm_name == "living_tb_full" and s == seeds[0]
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
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "traceback_sensor_comparison": sep,
        "total_cpython_subprocesses": RealRepoSandbox.total_subprocesses,
        "arms": results,
        "seed0_living_tb_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved results to {OUTPUT} ({elapsed:.2f}s, "
        f"total_cpython_subprocesses={RealRepoSandbox.total_subprocesses})",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
