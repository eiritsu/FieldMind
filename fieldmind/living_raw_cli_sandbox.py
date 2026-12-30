"""Pure raw-CLI real filesystem sandbox (ZERO PROBE_BITS) & unsupervised symptom-cortex agent.

Removes `PROBE_BITS` and every structured fault vector from the environment interface:
- Both `probe()` and `run_tool(tool_id)` expose strictly raw POSIX `(stdout: str, stderr: str, exit_code: int)`.
- `bin/probe` writes ONLY the host banner + rotating `[INFO]` log noise to `stdout`, and raw
  unstructured `stderr` error lines shuffled into a random order on every probe with rotating
  `[pid=XXXX ts=YYYms]` jitter (breaking positional indexing and exact string diffing), exiting
  `0` (healthy) or `1` (unhealthy).
- `RawCLILivingAgent` carries ZERO hard-coded fault count (`4`), ZERO regex/keywords, ZERO
  sandbox reference, ZERO reward/Q-table/backprop/replay buffer, and ZERO LLM. An open-capacity
  unsupervised symptom cortex (`max_slots=16`, starting at `n_slots=0`) self-organizes raw
  `stderr` prototypes via `raw_text_sensor(line, 32)` + cosine competition, discovers causal
  preconditions `w_pre (16, 16)` purely via local STDP from POSIX exit code `2` (blocked) and
  cosine symptom disappearance on exit code `0`, and grounds `(raw_stdout, symptom_proto) <-> tool_id`
  in the Error-Orthogonal `LivingField(adaptive_tag + hill_release)`.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.living_raw_cli_sandbox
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
from fieldmind.living_organism import (
    decode_motor_scores,
    encode_motor,
    step_error_orthogonal_bridge,
)
from fieldmind.living_real_fs_sandbox import (
    CLUSTER_PROFILES,
    EVAL_INCIDENTS,
    FAULT_NAMES,
    OP_NAMES,
    TOOL_MAPS,
    TRUE_PRECONDS,
    _make_op_script,
    raw_text_sensor,
)

OUTPUT = Path(__file__).with_name("living_raw_cli_sandbox_results.json")

ARMS: Tuple[Tuple[str, bool, bool, bool, bool], ...] = (
    # (name, use_prefrontal, use_err_orth, use_adaptive, hill_release)
    ("living_raw_full", True, True, True, True),
    ("flat_no_pfc", False, True, True, True),
    ("no_err_orth", True, False, True, True),
    ("hebbian_no_tag", True, False, False, True),
)


def _make_raw_probe_script(prof: Dict[str, object]) -> str:
    """Generate a POSIX `/bin/sh` healthcheck returning ONLY raw stdout/stderr and exit 0/1."""
    return f"""#!/bin/sh
echo "{prof['hdr']}"
FAIL=0
if [ -f .build.lock ]; then
  FAIL=1; echo "{prof['lock_err']}" >&2
fi
IFS= read -r CFG < config.json 2>/dev/null || CFG=""
case "$CFG" in *'"valid": true'*) ;; *)
  FAIL=1; echo "{prof['cfg_err']}" >&2
;; esac
CUR=$(cksum src/app.py config.json 2>/dev/null)
OLD=$(cat build/artifact.sha 2>/dev/null || echo NONE)
if [ "$CUR" != "$OLD" ]; then
  FAIL=1; echo "{prof['bld_err']}" >&2
fi
IFS= read -r SVC < run/service.status 2>/dev/null || SVC=""
if [ "$SVC" != "RUNNING" ]; then
  FAIL=1; echo "{prof['svc_err']}" >&2
fi
exit $FAIL
"""


class RawCLIFSSandbox:
    """Pure raw-CLI real filesystem sandbox: strictly `(stdout, stderr, exit_code)`."""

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

        self._tmp = tempfile.TemporaryDirectory(prefix=f"fieldmind_rawfs_{cluster}_")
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

        # When `init_faults[2] < 0.5` while `config.json` is broken (`cascade_checksum=True`),
        # `build/artifact.sha` records the real `cksum` of the broken config so patching
        # `config.json` genuinely invalidates the artifact checksum on disk -> STALE_BUILD pops up.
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
        probe_path.write_text(_make_raw_probe_script(self.prof), encoding="utf-8")
        probe_path.chmod(probe_path.stat().st_mode | stat.S_IEXEC)
        for tid, op_idx in enumerate(self.tool_map):
            op_path = self.root / "bin" / f"op{tid}"
            op_path.write_text(_make_op_script(op_idx, self.prof), encoding="utf-8")
            op_path.chmod(op_path.stat().st_mode | stat.S_IEXEC)

    def _count_subprocess(self) -> None:
        self.subprocess_count += 1
        RawCLIFSSandbox.total_subprocesses += 1

    def close(self) -> None:
        self._tmp.cleanup()

    def __enter__(self) -> "RawCLIFSSandbox":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def probe(self) -> Tuple[str, str, int]:
        """Run `/bin/sh bin/probe`. Returns strictly `(stdout, stderr, exit_code)`.

        Randomly shuffles `stderr` lines and appends rotating `[pid=... ts=...ms]` jitter
        so positional indexing and exact string diffing both fail.
        """
        res = subprocess.run(["/bin/sh", "bin/probe"], cwd=self.root, capture_output=True, text=True)
        self._count_subprocess()
        err_lines = [ln.strip() for ln in res.stderr.splitlines() if ln.strip()]
        if len(err_lines) > 1:
            perm = self.rng.permutation(len(err_lines))
            err_lines = [err_lines[int(i)] for i in perm]
        jittered = [
            f"{ln} [pid={int(self.rng.integers(1000, 9999))} ts={int(self.rng.integers(10, 999))}ms]"
            for ln in err_lines
        ]
        noise_tags = self.prof["noise_tags"]
        assert isinstance(noise_tags, tuple)
        tag = str(self.rng.choice(noise_tags))
        req = f"{int(self.rng.integers(0x1000, 0xFFFF)):04x}"
        lat = int(self.rng.integers(5, 950))
        stdout_txt = f"{res.stdout.strip()} | [INFO] {tag} req={req} lat={lat}ms"
        stderr_txt = "\n".join(jittered)
        return stdout_txt, stderr_txt, int(res.returncode)

    def run_tool(self, tool_id: int) -> Tuple[str, str, int]:
        """Run `/bin/sh bin/op{tool_id}`. Returns strictly `(stdout, stderr, exit_code)`."""
        res = subprocess.run(
            ["/bin/sh", f"bin/op{int(tool_id)}"],
            cwd=self.root,
            capture_output=True,
            text=True,
        )
        self._count_subprocess()
        return res.stdout.strip(), res.stderr.strip(), int(res.returncode)

    def inject_lock_regression(self) -> None:
        """External disk fault injection: drop a real `.build.lock` file mid-repair."""
        (self.root / ".build.lock").write_text("LOCKED external_cron pid=7777\n", encoding="utf-8")


class RawCLILivingAgent:
    """Pure raw-CLI 2-layer living agent with open-capacity unsupervised symptom cortex."""

    def __init__(
        self,
        *,
        seed: int = 0,
        cortex_dim: int = 128,
        d_ext: int = 32,
        d_err: int = 32,
        max_slots: int = 16,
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

        # Open-capacity unsupervised symptom cortex (starts empty!)
        self.n_slots = 0
        self.protos = np.zeros((max_slots, d_err), dtype=np.float64)
        self.slot_hits = np.zeros(max_slots, dtype=np.float64)

        # Emergent prefrontal causal precondition matrix over self-organized symptom slots
        self.w_pre = np.zeros((max_slots, max_slots), dtype=np.float64)
        self.goal_fatigue = np.zeros(max_slots, dtype=np.float64)
        self.m_fatigue = np.zeros((max_slots, 4), dtype=np.float64)
        self.blocked_trace = np.zeros(max_slots, dtype=np.float64)
        self.cleared_trace = np.zeros(max_slots, dtype=np.float64)

    def reset_wm(self) -> None:
        self.goal_fatigue[:] = 0.0
        self.m_fatigue[:] = 0.0
        self.blocked_trace[:] = 0.0
        self.cleared_trace[:] = 0.0

    def _pred(self, br: PlasticBridgeState, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (br.effective() @ x) / float(self.n)

    def perceive_stderr(self, stderr_txt: str, *, learn: bool) -> NDArray[np.float64]:
        """Self-organize raw jittered `stderr` lines into active symptom slots via cosine competition."""
        active = np.zeros(self.max_slots, dtype=np.float64)
        for ln in (s.strip() for s in stderr_txt.splitlines() if s.strip()):
            v = raw_text_sensor(ln, self.d_err)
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
            if best_k >= 0 and best_cos >= 0.62:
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
        ext = raw_text_sensor(stdout_txt, self.d_ext)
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
        """Strictly sandbox-blind local learning from raw stdout, exit code, and symptom disappearance."""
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
                ext_base = raw_text_sensor(prev_stdout, self.d_ext)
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


def measure_jittered_stderr_separation(dim: int = 32, seed: int = 0) -> Dict[str, float]:
    """Measure line-level cosine separation on real shuffled, pid/ts-jittered `stderr` outputs."""
    rng_c = np.random.default_rng(seed)
    same_cos: List[float] = []
    diff_cos: List[float] = []

    def _cos(u: NDArray[np.float64], v: NDArray[np.float64]) -> float:
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

    for cl in ("A", "B"):
        with RawCLIFSSandbox(cl, np.array([1, 1, 1, 1], dtype=np.float64), rng_c) as sb:
            _, e1, _ = sb.probe()
            _, e2, _ = sb.probe()
        # Sort ONLY inside this diagnostic measurement; the agent never sorts or inspects text.
        l1 = sorted(e1.splitlines())
        l2 = sorted(e2.splitlines())
        v1 = [raw_text_sensor(s, dim) for s in l1]
        v2 = [raw_text_sensor(s, dim) for s in l2]
        for i in range(len(v1)):
            same_cos.append(_cos(v1[i], v2[i]))
            for j in range(len(v2)):
                if i != j:
                    diff_cos.append(_cos(v1[i], v2[j]))
    return {
        "same_fault_min": float(min(same_cos)),
        "same_fault_mean": float(np.mean(same_cos)),
        "diff_fault_max": float(max(diff_cos)),
        "diff_fault_mean": float(np.mean(diff_cos)),
    }


def run_raw_incident(
    agent: Optional[RawCLILivingAgent],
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
    """Run one incident against `RawCLIFSSandbox` with guaranteed temp dir cleanup."""
    with RawCLIFSSandbox(cluster, init_faults, rng_w, cascade_checksum=cascade) as sb:
        if agent is not None:
            agent.reset_wm()
        out_txt, err_txt, rc = sb.probe()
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
            err_count = len([ln for ln in err_txt.splitlines() if ln.strip()])
            if inject_reg and (not reg_done) and err_count == 2 and not (sb.root / ".build.lock").exists():
                sb.inject_lock_regression()
                out_txt, err_txt, rc = sb.probe()
                reg_done = True
                injected_event = "DISK_DROP_.build.lock"

            probe_out_before = out_txt
            probe_err_before = err_txt
            if agent is None:
                goal_s = -1
                tool = int(rng_w.integers(0, 4))
                cmd_out, cmd_err, cmd_rc = sb.run_tool(tool)
                prev_cnt = len([ln for ln in err_txt.splitlines() if ln.strip()])
                next_out, next_err, rc = sb.probe()
                next_cnt = len([ln for ln in next_err.splitlines() if ln.strip()])
                cleared_s: Optional[int] = 0 if (cmd_rc == 0 and next_cnt < prev_cnt) else None
                slots_before: List[int] = []
                slots_after: List[int] = []
            else:
                active_before = agent.perceive_stderr(err_txt, learn=learn)
                goal_s = agent.select_subgoal(active_before, learn=learn)
                tool = agent.select_tool(out_txt, goal_s, learn=learn)
                cmd_out, cmd_err, cmd_rc = sb.run_tool(tool)
                next_out, next_err, rc = sb.probe()
                active_after = agent.perceive_stderr(next_err, learn=learn)
                cleared_s = agent.observe(
                    out_txt,
                    goal_s,
                    tool,
                    active_before,
                    active_after,
                    cmd_rc,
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
                    "cmd": f"/bin/sh bin/op{tool}",
                    "op_mapped": OP_NAMES[TOOL_MAPS[cluster][tool]],
                    "cmd_exit_code": cmd_rc,
                    "probe_exit_code": rc,
                    "probe_stdout_before": probe_out_before,
                    "probe_stderr_before": probe_err_before,
                    "cmd_stdout": cmd_out,
                    "cmd_stderr": cmd_err,
                    "probe_stderr_after": next_err,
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
    """Run all 5 lifecycle phases for one arm and seed on pure raw-CLI sandboxes."""
    rw = np.random.default_rng(seed + 100)
    agent = (
        None
        if is_random
        else RawCLILivingAgent(
            seed=seed,
            use_prefrontal=use_prefrontal,
            use_err_orth=use_err_orth,
            use_adaptive=use_adaptive,
            hill_release=hill_release,
        )
    )

    # Phase 1: Live multi-step disk repair in Cluster A (Ubuntu/systemd)
    if agent is not None:
        for i in range(18):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_raw_incident(agent, "A", f0, rw, max_steps=14, learn=True)

    def eval_cluster(cl: str, *, record_first: bool = False) -> Tuple[float, float, float, List[Dict]]:
        sols, ws, effs = [], [], []
        first_trace: List[Dict] = []
        for idx, f0 in enumerate(EVAL_INCIDENTS):
            s, _, w, e, tr = run_raw_incident(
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

    # Phase 2a: Real POSIX `cksum` invalidation cascade ([0, 1, 0, 1])
    casc_s, _, casc_w, _, tr_casc = run_raw_incident(
        agent,
        "A",
        np.array([0, 1, 0, 1], dtype=np.float64),
        rw,
        max_steps=4,
        learn=False,
        cascade=True,
        record_trace=collect_traces,
    )

    # Phase 2b: Real external `.build.lock` dropped mid-repair
    reg_s, _, reg_w, _, tr_reg = run_raw_incident(
        agent,
        "A",
        np.array([1, 1, 1, 1], dtype=np.float64),
        rw,
        max_steps=7,
        learn=False,
        inject_reg=True,
        record_trace=collect_traces,
    )

    # Phase 3: 16 brief fake noisy crash/panic bursts
    if agent is not None:
        rf = np.random.default_rng(seed + 999)
        for _ in range(16):
            garb_out = f"CRASH_HOST_{int(rf.integers(10000, 99999))} LOG_{int(rf.integers(10000, 99999))}"
            garb_err = f"SPURIOUS_PANIC_{int(rf.integers(10000, 99999))} TRACE_{int(rf.integers(10000, 99999))}"
            efk = raw_text_sensor(garb_out, agent.d_ext)
            dfk = raw_text_sensor(garb_err, agent.d_err)
            mfk = encode_motor(int(rf.integers(0, 4)))
            for _ in range(4):
                agent.step_cortex(ext=efk, mot=mfk, eff=dfk, learn=True)
            for _ in range(12):
                agent.step_cortex(learn=True)
    shk_s, _, _, _ = eval_cluster("A")

    # Phase 4: Cluster B (Alpine/OpenRC) — brand-new error strings AND swapped shell tools!
    if agent is not None:
        for i in range(16):
            if i % 2 == 0:
                f0 = np.array([1, 1, 1, 1], dtype=np.float64)
            else:
                f0 = rw.integers(0, 2, size=4).astype(np.float64)
                if f0.sum() < 2:
                    f0[:2] = 1.0
            run_raw_incident(agent, "B", f0, rw, max_steps=14, learn=True)
    b_s, b_w, b_e, tr_b = eval_cluster("B", record_first=collect_traces)

    # Phase 5: Zero-shot continuous return to Cluster A (NO learning, NO reset)
    ar_s, ar_w, ar_e, tr_ar = eval_cluster("A", record_first=collect_traces)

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
            "cluster_a_4step": tr_a1,
            "real_checksum_cascade": tr_casc,
            "live_disk_lock_regression": tr_reg,
            "cluster_b_mutated_scripts": tr_b,
            "cluster_a_zero_shot_return": tr_ar,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 5-arm multi-seed benchmark on pure raw-CLI real filesystem sandboxes."""
    t0 = time.time()
    RawCLIFSSandbox.total_subprocesses = 0
    sep = measure_jittered_stderr_separation(dim=32, seed=0)
    print(
        f"Jittered stderr line cos: "
        f"same_min={sep['same_fault_min']:.3f} mean={sep['same_fault_mean']:.3f} | "
        f"diff_max={sep['diff_fault_max']:.3f} mean={sep['diff_fault_mean']:.3f}",
        flush=True,
    )

    all_arms = [
        (name, dict(use_prefrontal=pf, use_err_orth=eo, use_adaptive=ad, hill_release=hl, is_random=False))
        for name, pf, eo, ad, hl in ARMS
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
            collect = arm_name == "living_raw_full" and s == seeds[0]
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
        "fault_names_eval_only": list(FAULT_NAMES),
        "op_names_eval_only": list(OP_NAMES),
        "true_preconds_hidden": {str(k): list(v) for k, v in TRUE_PRECONDS.items()},
        "tool_maps": {k: list(v) for k, v in TOOL_MAPS.items()},
        "jittered_stderr_cosine": sep,
        "total_real_subprocesses": RawCLIFSSandbox.total_subprocesses,
        "arms": results,
        "seed0_living_raw_full": seed0_artifacts,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved results to {OUTPUT} ({elapsed:.2f}s, "
        f"total_real_subprocesses={RawCLIFSSandbox.total_subprocesses})",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_benchmark()
