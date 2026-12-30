"""Real mini-filesystem & POSIX `/bin/sh` CLI sandbox for the 2-layer living tool agent.

Upgrades `living_tool_sandbox.py` from an in-memory virtual dict to a genuine on-disk sandbox:
- Real files inside `tempfile.TemporaryDirectory` (`.build.lock`, `config.json`, `src/app.py`,
  `build/artifact.sha`, `run/service.status`) and executable POSIX `/bin/sh` scripts
  (`bin/probe`, `bin/op0..op3`), cleaned up cleanly on `.close()` / context exit.
- Real `subprocess.run(["/bin/sh", ...])` execution returning genuine POSIX exit codes (`0`, `1`,
  `2`), real `stdout`, and real `stderr` mixed with rotating noisy server logs.
- Real POSIX `cksum` invalidation side effect (`cascade_checksum=True` on `[0, 1, 0, 1]`):
  patching `config.json` genuinely changes `cksum src/app.py config.json` vs `build/artifact.sha`,
  causing `STALE_BUILD` to appear dynamically on disk so the agent must rebuild before restarting.
- Zero-backprop, zero-LLM stateless signed FNV-1a byte 3-gram text sensor (`raw_text_sensor`)
  projecting raw CLI `stdout + stderr` directly into continuous sensory space (no regex cluster
  ID parsing, no synthetic niche vectors).

Strictly ZERO human prompts, ZERO external scalar reward, ZERO Q-tables/RL, ZERO backpropagation,
ZERO replay buffers, ZERO hard-coded dependency DAG inside the agent, ZERO PyTorch autograd,
and ZERO LLM.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_real_fs_sandbox
"""

from __future__ import annotations

import json
import stat
import subprocess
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
from fieldmind.living_closed_loop import H4
from fieldmind.living_organism import (
    decode_motor_scores,
    encode_motor,
    step_error_orthogonal_bridge,
)

OUTPUT = Path(__file__).with_name("living_real_fs_sandbox_results.json")

FAULT_NAMES: Tuple[str, ...] = ("LOCK_HELD", "CONFIG_CORRUPT", "STALE_BUILD", "SERVICE_DOWN")
OP_NAMES: Tuple[str, ...] = ("unlock", "patch_config", "build", "restart")

# Hidden physical preconditions enforced ONLY inside the on-disk `/bin/sh` scripts.
# Never exposed to `RealFSToolAgent`.
TRUE_PRECONDS: Dict[int, Tuple[int, ...]] = {
    0: (),
    1: (0,),
    2: (0, 1),
    3: (1, 2),
}

# Tool ID -> canonical operation mapping in Cluster A vs mutated Cluster B
TOOL_MAPS: Dict[str, Tuple[int, ...]] = {
    "A": (0, 1, 2, 3),
    "B": (1, 0, 3, 2),
}

# Heterogeneous OS/distro CLI wording (Ubuntu/systemd vs Alpine/OpenRC).
# The agent NEVER parses these strings with regex or if-else; it only runs `raw_text_sensor`.
CLUSTER_PROFILES: Dict[str, Dict[str, object]] = {
    "A": {
        "hdr": "ubuntu-prod-east systemd[1] svc-alpha-core",
        "lock_err": "systemd-lockd: exclusive mutex .build.lock held by dpkg-worker",
        "cfg_err": "systemd-cfgchk: malformed json syntax in /etc/alpha/config.json",
        "bld_err": "ubuntu-apt-build: artifact digest stale vs src/app.py+config.json",
        "svc_err": "systemctl-alpha: daemon unit inactive dead in run/service.status",
        "ok_pfx": "ubuntu-systemd-ok",
        "blk_pfx": "ubuntu-systemd-denied",
        "noise_tags": ("journald_sync", "apt_cache_hit", "eth0_rx_frame", "systemd_tick", "ext4_commit"),
    },
    "B": {
        "hdr": "alpine-edge-west openrc-init pkg-beta-mesh",
        "lock_err": "openrc-flock: busy sentinel .build.lock owned by apk-runner",
        "cfg_err": "musl-json-lint: corrupt payload detected inside config.json",
        "bld_err": "alpine-abuild: checksum drift found against build/artifact.sha",
        "svc_err": "rc-service-beta: supervise worker stopped inside run/service.status",
        "ok_pfx": "alpine-openrc-done",
        "blk_pfx": "alpine-openrc-refused",
        "noise_tags": ("busybox_cron", "apk_index_rx", "wg0_keepalive", "musl_gc_sweep", "tmpfs_flush"),
    },
}

EVAL_INCIDENTS: Tuple[NDArray[np.float64], ...] = (
    np.array([1, 1, 1, 1], dtype=np.float64),
    np.array([0, 1, 1, 1], dtype=np.float64),
    np.array([1, 0, 1, 1], dtype=np.float64),
    np.array([1, 1, 0, 1], dtype=np.float64),
    np.array([1, 0, 1, 0], dtype=np.float64),
)

ARMS: Tuple[Tuple[str, bool, bool, bool, bool], ...] = (
    # (name, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_hier_full", True, True, True, True),
    ("flat_no_pfc", False, True, True, True),
    ("no_err_orth", True, False, True, True),
    ("hebbian_no_tag", True, False, False, True),
)


def raw_text_sensor(text: str, dim: int = 32) -> NDArray[np.float64]:
    """Zero-backprop, zero-LLM stateless signed FNV-1a byte 3-gram projection of raw CLI text."""
    vec = np.zeros(dim, dtype=np.float64)
    raw_bytes = f" {text} ".encode("utf-8", errors="ignore")
    n = len(raw_bytes)
    for i in range(n - 2):
        h = ((2166136261 ^ raw_bytes[i]) * 16777619) & 0xFFFFFFFF
        h = ((h ^ raw_bytes[i + 1]) * 16777619) & 0xFFFFFFFF
        h = ((h ^ raw_bytes[i + 2]) * 16777619) & 0xFFFFFFFF
        vec[h % dim] += 1.0 if ((h >> 16) & 1) == 0 else -1.0
    vec -= vec.mean()
    nrm = float(np.linalg.norm(vec))
    if nrm > 1e-12:
        vec = (vec / nrm) * np.sqrt(float(dim))
    return vec


def _make_op_script(op_idx: int, prof: Dict[str, object]) -> str:
    """Generate a real POSIX `/bin/sh` script using built-ins plus real `cksum` on disk."""
    hdr = str(prof["hdr"])
    ok = str(prof["ok_pfx"])
    blk = str(prof["blk_pfx"])
    if op_idx == 0:  # unlock
        return f"""#!/bin/sh
echo "{hdr}"
if [ ! -f .build.lock ]; then
  echo "{ok}: noop unlock"
  exit 0
fi
rm -f .build.lock
echo "{ok}: removed .build.lock"
exit 0
"""
    if op_idx == 1:  # patch_config
        return f"""#!/bin/sh
echo "{hdr}"
IFS= read -r CFG < config.json 2>/dev/null || CFG=""
case "$CFG" in *'"valid": true'*) echo "{ok}: noop config"; exit 0 ;; esac
if [ -f .build.lock ]; then
  echo "{blk}: {prof['lock_err']}" >&2
  exit 2
fi
printf '{{"valid": true, "mode": "prod", "rev": 2}}\\n' > config.json
echo "{ok}: patched config.json"
exit 0
"""
    if op_idx == 2:  # build
        return f"""#!/bin/sh
echo "{hdr}"
CUR=$(cksum src/app.py config.json 2>/dev/null)
OLD=$(cat build/artifact.sha 2>/dev/null || echo NONE)
if [ "$CUR" = "$OLD" ]; then
  echo "{ok}: noop build"
  exit 0
fi
if [ -f .build.lock ]; then
  echo "{blk}: {prof['lock_err']}" >&2
  exit 2
fi
IFS= read -r CFG < config.json 2>/dev/null || CFG=""
case "$CFG" in *'"valid": true'*) ;; *)
  echo "{blk}: {prof['cfg_err']}" >&2
  exit 2
;; esac
cksum src/app.py config.json > build/artifact.sha
echo "{ok}: rebuilt build/artifact.sha"
exit 0
"""
    # op_idx == 3: restart
    return f"""#!/bin/sh
echo "{hdr}"
IFS= read -r SVC < run/service.status 2>/dev/null || SVC=""
if [ "$SVC" = "RUNNING" ]; then
  echo "{ok}: noop restart"
  exit 0
fi
IFS= read -r CFG < config.json 2>/dev/null || CFG=""
case "$CFG" in *'"valid": true'*) ;; *)
  echo "{blk}: {prof['cfg_err']}" >&2
  exit 2
;; esac
CUR=$(cksum src/app.py config.json 2>/dev/null)
OLD=$(cat build/artifact.sha 2>/dev/null || echo NONE)
if [ "$CUR" != "$OLD" ]; then
  echo "{blk}: {prof['bld_err']}" >&2
  exit 2
fi
echo "RUNNING" > run/service.status
echo "{ok}: service RUNNING"
exit 0
"""


def _make_probe_script(prof: Dict[str, object]) -> str:
    """Generate a real POSIX `/bin/sh` healthcheck probe inspecting actual disk files."""
    return f"""#!/bin/sh
echo "{prof['hdr']}"
F0=0; F1=0; F2=0; F3=0
if [ -f .build.lock ]; then
  F0=1; echo "{prof['lock_err']}" >&2
fi
IFS= read -r CFG < config.json 2>/dev/null || CFG=""
case "$CFG" in *'"valid": true'*) ;; *)
  F1=1; echo "{prof['cfg_err']}" >&2
;; esac
CUR=$(cksum src/app.py config.json 2>/dev/null)
OLD=$(cat build/artifact.sha 2>/dev/null || echo NONE)
if [ "$CUR" != "$OLD" ]; then
  F2=1; echo "{prof['bld_err']}" >&2
fi
IFS= read -r SVC < run/service.status 2>/dev/null || SVC=""
if [ "$SVC" != "RUNNING" ]; then
  F3=1; echo "{prof['svc_err']}" >&2
fi
echo "PROBE_BITS=$F0$F1$F2$F3"
[ "$F0$F1$F2$F3" = "0000" ] && exit 0 || exit 1
"""


class RealFSSandbox:
    """Real filesystem + real `subprocess.run` POSIX CLI sandbox inside `TemporaryDirectory`."""

    total_subprocesses: int = 0

    def __init__(
        self,
        cluster: str,
        init_faults: NDArray[np.float64],
        rng: np.random.Generator,
        *,
        cascade_checksum: bool = False,
    ) -> None:
        if cluster not in TOOL_MAPS:
            raise ValueError(f"Unknown cluster {cluster!r}")
        faults_arr = np.asarray(init_faults, dtype=np.float64)
        if faults_arr.shape != (4,):
            raise ValueError(f"init_faults must have shape (4,), got {faults_arr.shape}")
        self.cluster = cluster
        self.prof = CLUSTER_PROFILES[cluster]
        self.tool_map = TOOL_MAPS[cluster]
        self.rng = rng
        self.cascade_checksum = bool(cascade_checksum)
        self.subprocess_count = 0
        self._last_faults: Optional[NDArray[np.float64]] = None

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_fs_{cluster}_")
        self.root = Path(self._tmp.name)
        for subdir in ("bin", "src", "build", "run"):
            (self.root / subdir).mkdir()

        (self.root / "src" / "app.py").write_text("APP_VERSION = 2\n", encoding="utf-8")
        if faults_arr[0] > 0.5:
            (self.root / ".build.lock").write_text("LOCKED pid=4821\n", encoding="utf-8")
        if faults_arr[1] > 0.5:
            (self.root / "config.json").write_text("{ broken_json: missing_quote\n", encoding="utf-8")
        else:
            (self.root / "config.json").write_text(
                '{"valid": true, "mode": "prod", "rev": 2}\n',
                encoding="utf-8",
            )

        # When `init_faults[2] < 0.5` and `cascade_checksum=True` while `config.json` is broken,
        # `build/artifact.sha` records the real `cksum` of the broken config so patching `config.json`
        # genuinely invalidates the artifact checksum on disk and raises `STALE_BUILD`.
        if faults_arr[2] < 0.5:
            chk = subprocess.run(
                ["cksum", "src/app.py", "config.json"],
                cwd=self.root,
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self._count_subprocess()
            (self.root / "build" / "artifact.sha").write_text(chk, encoding="utf-8")
        else:
            (self.root / "build" / "artifact.sha").write_text("STALE_0000 0\n", encoding="utf-8")

        (self.root / "run" / "service.status").write_text(
            "DOWN\n" if faults_arr[3] > 0.5 else "RUNNING\n",
            encoding="utf-8",
        )

        probe_path = self.root / "bin" / "probe"
        probe_path.write_text(_make_probe_script(self.prof), encoding="utf-8")
        probe_path.chmod(probe_path.stat().st_mode | stat.S_IEXEC)
        for tid, op_idx in enumerate(self.tool_map):
            op_path = self.root / "bin" / f"op{tid}"
            op_path.write_text(_make_op_script(op_idx, self.prof), encoding="utf-8")
            op_path.chmod(op_path.stat().st_mode | stat.S_IEXEC)

    def _count_subprocess(self) -> None:
        self.subprocess_count += 1
        RealFSSandbox.total_subprocesses += 1

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RealFSSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def noisy_log_line(self) -> str:
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 950))
        noise_tags = self.prof["noise_tags"]
        assert isinstance(noise_tags, tuple)
        tag = str(self.rng.choice(noise_tags))
        return f"[INFO] {tag} req={req} lat={lat}ms"

    def probe(self) -> Tuple[NDArray[np.float64], str, int]:
        """Execute real `/bin/sh bin/probe` on disk. Returns `(faults, raw_text, returncode)`."""
        res = subprocess.run(["/bin/sh", "bin/probe"], cwd=self.root, capture_output=True, text=True)
        self._count_subprocess()
        bits = "1111"
        for line in res.stdout.splitlines():
            if line.startswith("PROBE_BITS="):
                bits = line.split("=", 1)[1].strip()
        faults = np.array([1.0 if ch == "1" else 0.0 for ch in bits[:4]], dtype=np.float64)
        self._last_faults = faults.copy()
        raw_text = f"{res.stdout.strip()} | {res.stderr.strip()} | {self.noisy_log_line()}"
        return faults, raw_text, int(res.returncode)

    def run_tool(
        self,
        tool_id: int,
    ) -> Tuple[Optional[int], bool, NDArray[np.float64], str, str, int, int]:
        """Execute real `/bin/sh bin/op{tool_id}` on disk and re-probe.

        Returns `(cleared_op, blocked, after_faults, cmd_raw, after_probe_raw, cmd_rc, after_rc)`.
        """
        if self._last_faults is None:
            before_f, _, _ = self.probe()
        else:
            before_f = self._last_faults.copy()
        res = subprocess.run(
            ["/bin/sh", f"bin/op{int(tool_id)}"],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self._count_subprocess()
        after_f, after_txt, after_rc = self.probe()
        cleared_idxs = np.flatnonzero((before_f > 0.5) & (after_f < 0.5))
        cleared_op = int(cleared_idxs[0]) if len(cleared_idxs) > 0 else None
        blocked = res.returncode == 2
        cmd_raw = f"{res.stdout.strip()} | {res.stderr.strip()}"
        return cleared_op, blocked, after_f, cmd_raw, after_txt, int(res.returncode), int(after_rc)

    def inject_lock_regression(self) -> None:
        """External disk fault injection: drop a real `.build.lock` file mid-repair."""
        (self.root / ".build.lock").write_text("LOCKED external_cron pid=7777\n", encoding="utf-8")
        self._last_faults = None


class RealFSToolAgent:
    """2-layer zero-reward, zero-backprop living tool agent driven by raw CLI text."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 128,
        d_ext: int = 32,
        use_prefrontal: bool = True,
        use_err_orth: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_ext = d_ext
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
        self.b_eff = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))
        self.b_mot = rng_b.normal(0.0, 1.0 / np.sqrt(4.0), size=(cortex_dim, 4))

        self.p_ext = PlasticBridgeState.zeros(d_ext, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_mot = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.p_eff = PlasticBridgeState.zeros(4, cortex_dim, theta_init=0.25, dtype=np.float64)
        self.s_thal = np.zeros(d_ext, dtype=np.float64)

        self.w_pre = np.zeros((4, 4), dtype=np.float64)
        self.goal_fatigue = np.zeros(4, dtype=np.float64)
        self.m_fatigue = np.zeros((4, 4), dtype=np.float64)
        self.blocked_trace = np.zeros(4, dtype=np.float64)
        self.cleared_trace = np.zeros(4, dtype=np.float64)

    def reset_wm(self) -> None:
        self.goal_fatigue[:] = 0.0
        self.m_fatigue[:] = 0.0
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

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
        a_eff: float = 1.0,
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
            h_pc += a_eff * ((pf.T @ ef) / 4.0)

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

        if learn:
            x_post = self.state.x
            pre = (x_post - (self.state.s @ x_post)) if self.use_err_orth else x_post
            z0 = np.zeros(self.n, dtype=np.float64)
            step_error_orthogonal_bridge(
                self.p_ext,
                pre if ext_in is not None else z0,
                (ext_in - (pe @ x_post) / n_f) if ext_in is not None else np.zeros(self.d_ext),
                dt=dt,
                eta=self.bp.eta_sens if ext_in is not None else 0.0,
                c_floor=self.bp.c_floor_sens,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_mot,
                pre if mot is not None else z0,
                (mot - (pm @ x_post) / n_f) if mot is not None else np.zeros(4),
                dt=dt,
                eta=self.bp.eta_gen if mot is not None else 0.0,
                c_floor=self.bp.c_floor_gen,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            step_error_orthogonal_bridge(
                self.p_eff,
                pre if eff is not None else z0,
                (eff - (pf @ x_post) / n_f) if eff is not None else np.zeros(4),
                dt=dt,
                eta=self.bp.eta_gen if eff is not None else 0.0,
                c_floor=self.bp.c_floor_gen,
                adaptive=self.use_adaptive,
                params=self.bp,
            )
            for br in (self.p_ext, self.p_mot, self.p_eff):
                np.clip(br.f, -20.0, 20.0, out=br.f)
                np.clip(br.s, -20.0, 20.0, out=br.s)

        return self.state

    def select_subgoal(self, faults: NDArray[np.float64], *, learn: bool) -> int:
        active = np.flatnonzero(faults > 0.5)
        if len(active) == 1:
            return int(active[0])
        drive = faults.copy() - 1.4 * self.goal_fatigue
        if self.use_prefrontal:
            drive = drive + 1.8 * (self.w_pre.T @ faults) - 3.5 * (self.w_pre @ faults)
        scores = np.full(4, -1e9, dtype=np.float64)
        scores[active] = drive[active]
        if not learn:
            return int(np.argmax(scores + self.rng.normal(0.0, 1e-4, size=4)))
        lg = (scores - scores.max()) / 0.20
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        return int(self.rng.choice(4, p=pr))

    def select_tool(
        self,
        raw_text: str,
        goal_k: int,
        *,
        learn: bool,
        infer_steps: int = 32,
    ) -> int:
        ext = raw_text_sensor(raw_text, self.d_ext)
        eff_des = H4[int(goal_k)].copy()
        for _ in range(infer_steps):
            self.step_cortex(ext=ext, mot=None, eff=eff_des, learn=False, a_ext=2.2, a_eff=1.8, b_nov=1.4)
        ms = decode_motor_scores(self._pred(self.p_mot, self.state.x))
        e_err = float(np.sqrt(np.mean((eff_des - self._pred(self.p_eff, self.state.x)) ** 2)))
        x_err = float(np.sqrt(np.mean((self.s_thal - self._pred(self.p_ext, self.state.x)) ** 2)))
        unc = min(e_err + 0.5 * x_err, 2.0)
        sc = ms - (1.5 * unc * self.m_fatigue[goal_k] if learn else 0.6 * self.m_fatigue[goal_k])
        temp = (0.16 + 0.7 * e_err + 0.5 * x_err) if learn else 0.04
        lg = (sc - sc.max()) / max(temp, 0.03)
        pr = np.exp(np.clip(lg, -30.0, 0.0))
        pr /= pr.sum()
        tool = int(self.rng.choice(4, p=pr))
        self.m_fatigue[goal_k] *= 0.60
        self.m_fatigue[goal_k, tool] += 1.0
        return tool

    def observe(
        self,
        sb: RealFSSandbox,
        probe_raw: str,
        cmd_raw: str,
        goal_k: int,
        tool: int,
        cleared_op: Optional[int],
        blocked: bool,
        *,
        learn: bool,
    ) -> None:
        if cleared_op is not None:
            if learn and self.use_prefrontal and self.blocked_trace[cleared_op] > 0.1:
                delta = 0.55 * self.blocked_trace[cleared_op] * self.cleared_trace
                delta[cleared_op] = 0.0
                self.w_pre[cleared_op] = np.clip(self.w_pre[cleared_op] + delta, 0.0, 1.0)
            self.goal_fatigue[cleared_op] = 0.0
            self.goal_fatigue *= 0.45
            self.cleared_trace *= 0.65
            self.cleared_trace[cleared_op] = 1.0
            self.blocked_trace[cleared_op] = 0.0
            if learn:
                mot = encode_motor(tool)
                eff = H4[int(cleared_op)].copy()
                base_real = f"{probe_raw} | {cmd_raw}"
                for _ in range(18):
                    txt = f"{base_real} | {sb.noisy_log_line()}"
                    self.step_cortex(ext=raw_text_sensor(txt, self.d_ext), mot=mot, eff=eff, learn=True)
                for _ in range(6):
                    self.step_cortex(learn=True)
        else:
            if blocked:
                self.goal_fatigue[goal_k] += 1.0
                self.blocked_trace[goal_k] = min(self.blocked_trace[goal_k] + 1.0, 1.0)
            else:
                self.goal_fatigue[goal_k] += 0.25


def measure_sensor_separation(dim: int = 32, seed: int = 0) -> Dict[str, float]:
    """Measure cosine separation of `raw_text_sensor` on genuine `RealFSSandbox.probe()` outputs."""
    rng_c = np.random.default_rng(seed)
    vecs: Dict[str, List[NDArray[np.float64]]] = {"A": [], "B": []}
    sample_states = (
        np.array([1, 1, 1, 1], dtype=np.float64),
        np.array([0, 1, 1, 1], dtype=np.float64),
        np.array([1, 0, 1, 1], dtype=np.float64),
        np.array([0, 1, 0, 1], dtype=np.float64),
    )
    for cl in ("A", "B"):
        for f0 in sample_states:
            with RealFSSandbox(cl, f0, rng_c) as sb:
                _, txt, _ = sb.probe()
                vecs[cl].append(raw_text_sensor(txt, dim))

    def _cos(u: NDArray[np.float64], v: NDArray[np.float64]) -> float:
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

    va, vb = vecs["A"], vecs["B"]
    wa = float(np.mean([_cos(va[i], va[j]) for i in range(len(va)) for j in range(i + 1, len(va))]))
    wb = float(np.mean([_cos(vb[i], vb[j]) for i in range(len(vb)) for j in range(i + 1, len(vb))]))
    cab = float(np.mean([_cos(u, v) for u in va for v in vb]))
    return {"within_A": wa, "within_B": wb, "cross_AB": cab}


def run_real_incident(
    agent: Optional[RealFSToolAgent],
    cluster: str,
    init_faults: NDArray[np.float64],
    rng_w: np.random.Generator,
    *,
    max_steps: int = 8,
    learn: bool = True,
    inject_reg: bool = False,
    cascade: bool = False,
    record_trace: bool = False,
) -> Tuple[float, int, int, float, List[Dict]]:
    """Run one incident against a genuine on-disk `RealFSSandbox` with guaranteed cleanup."""
    with RealFSSandbox(cluster, init_faults, rng_w, cascade_checksum=cascade) as sb:
        if agent is not None:
            agent.reset_wm()
        faults, raw_txt, rc = sb.probe()
        opt_steps = (
            int(np.sum(init_faults))
            + (1 if cascade and init_faults[1] > 0.5 and init_faults[2] < 0.5 else 0)
            + (1 if inject_reg else 0)
        )
        reg_done = False
        wasted = 0
        steps = 0
        trace: List[Dict] = []

        for step_idx in range(max_steps):
            if rc == 0:
                break
            injected_event: Optional[str] = None
            if inject_reg and (not reg_done) and int(np.sum(faults)) == 2 and faults[0] < 0.5:
                sb.inject_lock_regression()
                faults, raw_txt, rc = sb.probe()
                reg_done = True
                injected_event = "DISK_DROP_.build.lock"

            faults_before = [FAULT_NAMES[i] for i in np.flatnonzero(faults > 0.5)]
            prev_raw = raw_txt
            if agent is None:
                goal_k = -1
                tool = int(rng_w.integers(0, 4))
                cleared, blocked, faults, cmd_raw, raw_txt, cmd_rc, rc = sb.run_tool(tool)
            else:
                goal_k = agent.select_subgoal(faults, learn=learn)
                tool = agent.select_tool(prev_raw, goal_k, learn=learn)
                cleared, blocked, faults, cmd_raw, raw_txt, cmd_rc, rc = sb.run_tool(tool)
                agent.observe(sb, prev_raw, cmd_raw, goal_k, tool, cleared, blocked, learn=learn)

            steps += 1
            if cleared is None:
                wasted += 1

            if record_trace:
                faults_after = [FAULT_NAMES[i] for i in np.flatnonzero(faults > 0.5)]
                entry: Dict[str, object] = {
                    "step": step_idx + 1,
                    "active_faults_before": faults_before,
                    "active_faults_after": faults_after,
                    "subgoal": FAULT_NAMES[goal_k] if goal_k >= 0 else "RANDOM",
                    "cmd": f"/bin/sh bin/op{tool}",
                    "op_mapped": OP_NAMES[TOOL_MAPS[cluster][tool]],
                    "cmd_exit_code": cmd_rc,
                    "probe_exit_code": rc,
                    "cmd_output": cmd_raw,
                    "probe_output": raw_txt,
                    "cleared": FAULT_NAMES[cleared] if cleared is not None else None,
                    "blocked": bool(blocked),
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
    use_prefrontal: bool = True,
    use_err_orth: bool = True,
    use_adaptive: bool = True,
    hill_release: bool = True,
    is_random: bool = False,
    collect_traces: bool = False,
) -> Dict:
    """Run all lifecycle phases for one arm and seed on real on-disk sandboxes."""
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else RealFSToolAgent(
            seed=seed,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    # Phase 1: Live multi-step disk repair experience in Cluster A (Ubuntu/systemd)
    if agent is not None:
        for i in range(16):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_real_incident(agent, "A", f0, rw, max_steps=14, learn=True)

    def eval_cluster(cl: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, ws, effs = [], [], []
        first_trace: List[Dict] = []
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            s, _, w, e, tr = run_real_incident(
                agent,
                cl,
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

    a1_s, a1_w, a1_e, tr_a1 = eval_cluster("A", record_first=collect_traces)

    # Phase 2a: Real POSIX `cksum` invalidation cascade ([0,1,0,1] -> patch -> STALE_BUILD -> build -> restart)
    casc_s, _, casc_w, _, tr_casc = run_real_incident(
        agent,
        "A",
        np.array([0, 1, 0, 1], dtype=np.float64),
        rw,
        max_steps=4,
        learn=False,
        cascade=True,
        record_trace=collect_traces,
    )

    # Phase 2b: Real external `.build.lock` file dropped mid-repair
    reg_s, _, reg_w, _, tr_reg = run_real_incident(
        agent,
        "A",
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=7,
        learn=False,
        inject_reg=True,
        record_trace=collect_traces,
    )

    # Phase 3: 16 brief noisy log-burst fake shocks
    if agent is not None:
        rf = np.random.default_rng(seed + 999)
        for _ in range(16):
            garb = f"CRASH_FAKE_{int(rf.integers(10000, 99999))} ERR_SPURIOUS_{int(rf.integers(10000, 99999))}"
            efk = raw_text_sensor(garb, agent.d_ext)
            mfk = encode_motor(int(rf.integers(0, 4)))
            dfk = H4[int(rf.integers(0, 4))].copy()
            for _ in range(4):
                agent.step_cortex(ext=efk, mot=mfk, eff=dfk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_cluster("A")

    # Phase 4: Cluster B (Alpine/OpenRC) with mutated executable shell scripts on disk
    if agent is not None:
        for i in range(14):
            f0 = np.array([1, 1, 1, 1], dtype=np.float64) if i % 2 == 0 else np.array([1, 1, 0, 1], dtype=np.float64)
            run_real_incident(agent, "B", f0, rw, max_steps=14, learn=True)
    b_s, b_w, b_e, tr_b = eval_cluster("B", record_first=collect_traces)

    # Phase 5: Zero-shot continuous return to Cluster A (NO learning, NO reset)
    ar_s, ar_w, ar_e, tr_ar = eval_cluster("A", record_first=collect_traces)

    metrics: Dict = {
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
        metrics["w_pre_learned"] = np.round(agent.w_pre, 3).tolist()
        metrics["traces"] = {
            "cluster_a_4step": tr_a1,
            "real_checksum_cascade": tr_casc,
            "live_disk_lock_regression": tr_reg,
            "cluster_b_mutated_scripts": tr_b,
            "cluster_a_zero_shot_return": tr_ar,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 5-arm multi-seed benchmark on genuine on-disk sandboxes."""
    t0 = time.time()
    RealFSSandbox.total_subprocesses = 0
    sep = measure_sensor_separation(dim=32, seed=0)
    print(
        f"RawTextSensor(D=32) cosine: "
        f"within_A={sep['within_A']:.3f}, within_B={sep['within_B']:.3f}, cross_AB={sep['cross_AB']:.3f}",
        flush=True,
    )

    all_arms = [
        (name, dict(use_prefrontal=pf, use_err_orth=eo, use_adaptive=ad, hill_release=hl, is_random=False))
        for name, pf, eo, ad, hl in ARMS
    ] + [("random_agent", dict(is_random=True))]

    metric_keys = [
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
            collect = arm_name == "living_hier_full" and s == seeds[0]
            m = run_single_seed(seed=int(s), collect_traces=collect, **kwargs)
            if collect:
                seed0_artifacts["w_pre_learned"] = m.pop("w_pre_learned")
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
        "fault_names": list(FAULT_NAMES),
        "op_names": list(OP_NAMES),
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "raw_text_sensor_cosine": sep,
        "total_real_subprocesses": RealFSSandbox.total_subprocesses,
        "arms": results,
        "seed0_living_hier_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved results to {OUTPUT} ({elapsed:.2f}s, "
        f"total_real_subprocesses={RealFSSandbox.total_subprocesses})",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
