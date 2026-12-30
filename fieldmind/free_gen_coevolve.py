"""Bidirectional Co-Evolving Representation & Free Non-Ordered Character-Level Chinese Generation.

Fuses the strictly local, continuous-time Living Attractor kernel
(`LivingField(mode="adaptive_tag", k_adapt_rel=5.0, tau_q=1.0, q0_rel=0.40, rel_hill=True)`)
with:
1. Plastic bidirectional predictive-coding sensory bridge `P_sens` (`v <-> x`)
   protected by the adaptive local synaptic-tagging cascade (zero coordinate drift
   across sequential worlds + heavy-noise sensory denoising).
2. Plastic bidirectional character-lattice bridge `P_gen` (`Y <-> x`) over the full
   real Chinese character vocabulary + `<EOS>` (zero preset candidate sentences or templates).
3. Strictly local adjacent-position lateral bigram energy `J_lat` (`pos <-> pos+1`)
   for parallel non-ordered character cleanup under corruption.

Strictly zero backpropagation, zero replay buffers, zero task/ground-truth labels
inside the dynamics, and zero PyTorch autograd inside `BidirectionalLivingCortex`.

Run:
    /Users/y/Desktop/LLM/.venv/bin/python -u -m fieldmind.free_gen_coevolve
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fieldmind.adaptive_tag_bench import ADAPTIVE_PARAMS
from fieldmind.data import CONCEPT_PATH
from fieldmind.ep_chinese import ZeroBackpropChineseRuntime, load_ep_chinese_ebm
from fieldmind.living_attractor import LivingField, LivingState

CHINESE_TOPIC_IDS: Tuple[int, ...] = (0, 2, 4, 6, 8, 10)
EOS_TOKEN = "<EOS>"
OUTPUT = Path(__file__).with_name("free_gen_coevolve_results.json")

ARMS: Tuple[Tuple[str, bool, bool, bool], ...] = (
    # (name, use_pc, use_adaptive, hill_release)
    ("pc_adaptive_hill", True, True, True),
    ("pc_adaptive_locked", True, True, False),
    ("feedforward_adaptive_hill", False, True, True),
    ("pc_hebbian_hill", True, False, True),
)


@dataclass(frozen=True)
class BridgeParams:
    eta_sens: float = 2.2
    eta_gen: float = 2.8
    eta_lat: float = 1.5
    tau_c: float = 3.5
    tau_tr: float = 2.0
    lam: float = 0.45
    gamma_c: float = 0.95
    c_floor_sens: float = 0.04
    c_floor_gen: float = 0.02
    c0_lat: float = 0.12
    tau_th: float = 14.0
    theta_init_sens: float = 0.15
    theta_init_gen: float = 0.08
    hebb_leak: float = 0.08


@dataclass
class PlasticBridgeState:
    """Fast/slow/tag/threshold state for a rectangular bidirectional bridge (M, N)."""

    f: NDArray
    s: NDArray
    c: NDArray
    theta: NDArray

    @classmethod
    def zeros(
        cls,
        out_dim: int,
        cortex_dim: int,
        *,
        theta_init: float,
        dtype: np.dtype | type = np.float64,
    ) -> PlasticBridgeState:
        dt = np.dtype(dtype)
        return cls(
            f=np.zeros((out_dim, cortex_dim), dtype=dt),
            s=np.zeros((out_dim, cortex_dim), dtype=dt),
            c=np.zeros((out_dim, cortex_dim), dtype=dt),
            theta=np.full(out_dim, theta_init, dtype=dt),
        )

    def effective(self) -> NDArray:
        return self.f + self.s


@dataclass
class LateralBigramState:
    """Fast/slow/tag state for adjacent-position lateral bigram energy (L-1, V, V)."""

    f: NDArray
    s: NDArray
    c: NDArray

    @classmethod
    def zeros(
        cls,
        seq_len: int,
        vocab_size: int,
        *,
        dtype: np.dtype | type = np.float32,
    ) -> LateralBigramState:
        dt = np.dtype(dtype)
        n_edges = max(seq_len - 1, 0)
        return cls(
            f=np.zeros((n_edges, vocab_size, vocab_size), dtype=dt),
            s=np.zeros((n_edges, vocab_size, vocab_size), dtype=dt),
            c=np.zeros((n_edges, vocab_size, vocab_size), dtype=dt),
        )

    def effective(self) -> NDArray:
        return self.f + self.s


def step_plastic_bridge(
    bridge: PlasticBridgeState,
    pre_x: NDArray,
    err: NDArray,
    *,
    dt: float,
    eta: float,
    c_floor: float,
    adaptive: bool = True,
    params: BridgeParams = BridgeParams(),
) -> None:
    """Strictly local fixed-scale predictive-coding plastic bridge update.

    Avoids dividing by dot(pre_x, pre_x) so cortical activity `x` stays at full
    self-sustaining bipolar Living Attractor amplitude rather than collapsing.
    Each row `d` of `(f, s, c, theta)` depends only on `err[d]` and its own row.
    """
    dtype = bridge.f.dtype
    pre_t = pre_x.astype(dtype, copy=False)
    err_t = err.astype(dtype, copy=False)
    write = dtype.type(eta) * np.outer(err_t, pre_t)
    dt_t = dtype.type(dt)

    if not adaptive:
        bridge.s += dt_t * (write - dtype.type(params.hebb_leak) * bridge.s)
        return

    u_rms = np.sqrt(np.mean(bridge.f * bridge.f, axis=1) + dtype.type(1e-12))
    bridge.theta += dtype.type(dt / params.tau_th) * (u_rms - bridge.theta)
    c0 = dtype.type(params.gamma_c) * bridge.theta[:, None] + dtype.type(c_floor)
    c2 = bridge.c * bridge.c
    c4 = c2 * c2
    c02 = c0 * c0
    c04 = c02 * c02
    phi = c4 / (c4 + c04 + dtype.type(1e-18))
    tr = (phi * dtype.type(1.0 / params.tau_tr)) * bridge.f
    bridge.f += dt_t * (
        write - tr - dtype.type(params.lam) * (dtype.type(1.0) - phi) * bridge.f
    )
    bridge.s += dt_t * tr
    bridge.c += dtype.type(dt / params.tau_c) * (bridge.f - bridge.c)


def step_lateral_bigram(
    lat: LateralBigramState,
    y_obs_2d: NDArray,
    *,
    dt: float,
    adaptive: bool = True,
    params: BridgeParams = BridgeParams(),
) -> None:
    """Strictly local adjacent-position co-occurrence energy update."""
    if lat.f.shape[0] == 0:
        return
    dtype = lat.f.dtype
    y_t = y_obs_2d.astype(dtype, copy=False)
    co = y_t[:-1, :, None] * y_t[1:, None, :]
    dt_t = dtype.type(dt)

    if not adaptive:
        write = dtype.type(params.eta_lat) * (co - lat.s) * co
        lat.s += dt_t * (write - dtype.type(params.hebb_leak) * lat.s)
        return

    write = dtype.type(params.eta_lat) * (co - (lat.s + lat.f)) * co
    c2 = lat.c * lat.c
    c4 = c2 * c2
    c0 = dtype.type(params.c0_lat)
    c04 = c0 * c0 * c0 * c0
    phi = c4 / (c4 + c04 + dtype.type(1e-18))
    tr = (phi * dtype.type(1.0 / params.tau_tr)) * lat.f
    lat.f += dt_t * (
        write - tr - dtype.type(params.lam) * (dtype.type(1.0) - phi) * lat.f
    )
    lat.s += dt_t * tr
    lat.c += dtype.type(dt / params.tau_c) * (lat.f - lat.c)


def encode_text(text: str, c2i: Dict[str, int], l_max: int, vocab_size: int) -> NDArray:
    """Encode variable-length string as (l_max, vocab_size) float32 one-hot padded with <EOS> (0)."""
    y = np.zeros((l_max, vocab_size), dtype=np.float32)
    for pos in range(l_max):
        tok = c2i[text[pos]] if pos < len(text) else 0
        y[pos, tok] = 1.0
    return y


def decode_text(y_scores: NDArray, vocab: Sequence[str]) -> str:
    """Greedy-argmax free character decoding, stopping at first <EOS> (index 0)."""
    idx = np.argmax(y_scores, axis=-1)
    out: List[str] = []
    for k in idx:
        ki = int(k)
        if ki == 0:
            break
        out.append(vocab[ki])
    return "".join(out)


def load_chinese_free_gen_dataset(
    topic_ids: Sequence[int] = CHINESE_TOPIC_IDS,
) -> Dict:
    """Load pure Chinese even topics, build full char vocab + <EOS>, and 0-BP stateless embeddings."""
    raw_by_topic: Dict[int, List[Tuple[str, str]]] = {}
    tid_set = set(int(t) for t in topic_ids)
    with open(CONCEPT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tid = int(row["topic"])
            if tid in tid_set:
                raw_by_topic.setdefault(tid, []).append((row["prompt"], row["answer"]))

    ordered_tids = [int(t) for t in topic_ids]
    answers = [sorted(set(a for _, a in raw_by_topic[tid]))[0] for tid in ordered_tids]
    chars = sorted(set("".join(answers)))
    vocab = [EOS_TOKEN] + chars
    c2i = {c: i for i, c in enumerate(vocab)}
    vocab_size = len(vocab)
    l_max = max(len(a) for a in answers) + 2
    y_targets = [encode_text(a, c2i, l_max, vocab_size) for a in answers]

    model, _ = load_ep_chinese_ebm()
    rt = ZeroBackpropChineseRuntime(model)
    embs_train: List[NDArray] = []
    embs_test: List[NDArray] = []
    for tid in ordered_tids:
        prompts = [p for p, _ in raw_by_topic[tid]]
        emb = rt.encode_numpy(prompts).astype(np.float64)
        # Stateless per-sample centering and unit-RMS scaling: zero cross-world drift.
        emb = emb - emb.mean(axis=1, keepdims=True)
        norms = np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        emb = (emb / norms) * np.sqrt(float(emb.shape[1]))
        split = len(prompts) // 2
        embs_train.append(emb[:split])
        embs_test.append(emb[split:])

    return {
        "topic_ids": ordered_tids,
        "answers": answers,
        "vocab": vocab,
        "c2i": c2i,
        "vocab_size": vocab_size,
        "l_max": l_max,
        "sens_dim": int(embs_train[0].shape[1]),
        "y_targets": y_targets,
        "embs_train": embs_train,
        "embs_test": embs_test,
    }


class BidirectionalLivingCortex:
    """Zero-backprop Living Attractor cortex with co-evolving `P_sens`, `P_gen`, and `J_lat`."""

    def __init__(
        self,
        *,
        seed: int,
        cortex_dim: int,
        sens_dim: int,
        l_max: int,
        vocab_size: int,
        vocab: Optional[Sequence[str]] = None,
        use_pc: bool = True,
        use_adaptive: bool = True,
        hill_release: bool = True,
        density: float = 1.0,
        bridge_params: BridgeParams = BridgeParams(),
        eos_novelty_weight: float = 0.15,
    ) -> None:
        self.seed = seed
        self.n = cortex_dim
        self.d_sens = sens_dim
        self.l_max = l_max
        self.vocab_size = vocab_size
        self.d_gen = l_max * vocab_size
        self.vocab = list(vocab) if vocab is not None else [EOS_TOKEN] + [f"c{i}" for i in range(1, vocab_size)]
        self.use_pc = use_pc
        self.use_adaptive = use_adaptive
        self.hill_release = hill_release
        self.bridge_params = bridge_params

        if hill_release:
            living_params = replace(
                ADAPTIVE_PARAMS,
                k_adapt_rel=5.0,
                tau_q=1.0,
                q0_rel=0.40,
                rel_hill=True,
            )
        else:
            living_params = replace(ADAPTIVE_PARAMS, k_adapt_rel=0.0)

        self.field, self.state = LivingField.random(
            seed,
            size=cortex_dim,
            mode="adaptive_tag",
            density=density,
            params=living_params,
        )

        rng = np.random.default_rng(seed)
        self.b0_v = rng.normal(0.0, 1.0 / np.sqrt(float(sens_dim)), size=(cortex_dim, sens_dim))
        b0_y = rng.normal(0.0, 1.0 / np.sqrt(float(l_max)), size=(cortex_dim, self.d_gen)).astype(np.float32)
        b0_y_3d = b0_y.reshape(cortex_dim, l_max, vocab_size)
        # Downweight shared <EOS> padding in the novelty scaffold and zero-center across vocab
        # so shared <EOS> tails never induce cross-topic overlap.
        b0_y_3d[:, :, 0] *= np.float32(eos_novelty_weight)
        self.b0_y = (b0_y_3d - b0_y_3d.mean(axis=2, keepdims=True)).reshape(cortex_dim, self.d_gen)

        self.p_sens = PlasticBridgeState.zeros(
            sens_dim,
            cortex_dim,
            theta_init=bridge_params.theta_init_sens,
            dtype=np.float64,
        )
        self.p_gen = PlasticBridgeState.zeros(
            self.d_gen,
            cortex_dim,
            theta_init=bridge_params.theta_init_gen,
            dtype=np.float32,
        )
        self.j_lat = LateralBigramState.zeros(l_max, vocab_size, dtype=np.float32)

    def reset_activity(self) -> None:
        """Zero instantaneous activity/adaptation/tension while keeping all learned synapses."""
        st = self.state
        self.state = replace(
            st,
            x=np.zeros_like(st.x),
            a=np.zeros_like(st.a),
            q=np.zeros_like(st.q) if st.q is not None else None,
        )

    def _nov_v(self, e_v: NDArray) -> NDArray:
        r = float(np.sqrt(np.mean(e_v * e_v)))
        z = self.b0_v @ e_v
        z = z - z.mean()
        return (r * r / (r * r + 0.45 * 0.45)) * np.tanh(2.5 * z)

    def _nov_y(self, e_y: NDArray) -> NDArray:
        r = float(np.sqrt(np.sum(e_y * e_y) / float(self.l_max)))
        z = (self.b0_y @ e_y).astype(np.float64)
        z = z - z.mean()
        return (r * r / (r * r + 0.35 * 0.35)) * np.tanh(2.8 * z)

    def step(
        self,
        *,
        v: Optional[NDArray] = None,
        y_obs: Optional[NDArray] = None,
        y_mask: Optional[NDArray] = None,
        dt: float = 0.1,
        learn: bool = True,
        alpha_v: float = 1.5,
        alpha_y: float = 2.0,
        beta_nv: float = 1.2,
        beta_ny: float = 2.2,
    ) -> LivingState:
        """Advance the coupled bidirectional cortex by one step `dt`."""
        p_s = self.p_sens.effective()
        p_g = self.p_gen.effective()
        h_ext = np.zeros(self.n, dtype=np.float64)
        n_f = float(self.n)
        n_f32 = np.float32(self.n)

        if v is not None:
            v64 = np.asarray(v, dtype=np.float64)
            v_hat = (p_s @ self.state.x) / n_f
            e_v = v64 - v_hat
            if self.use_pc:
                h_ext += alpha_v * ((p_s.T @ e_v) / float(self.d_sens)) + beta_nv * self._nov_v(e_v)
            else:
                h_ext += alpha_v * ((p_s.T @ v64) / float(self.d_sens)) + beta_nv * self._nov_v(v64)

        y_flat: Optional[NDArray] = None
        mask_flat: Optional[NDArray] = None
        if y_obs is not None:
            y_flat = np.asarray(y_obs, dtype=np.float32).reshape(self.d_gen)
            x32 = self.state.x.astype(np.float32)
            y_hat = (p_g @ x32) / n_f32
            e_y = y_flat - y_hat
            if y_mask is not None:
                mask_flat = np.asarray(y_mask, dtype=np.float32).reshape(self.d_gen)
                e_y = e_y * mask_flat
                denom = max(float(np.sum(mask_flat)) / float(self.vocab_size), 1.0)
            else:
                denom = max(float(self.l_max), 1.0)

            if self.use_pc:
                h_ext += alpha_y * ((p_g.T @ e_y).astype(np.float64) / denom)
                if beta_ny > 0.0:
                    h_ext += beta_ny * self._nov_y(e_y)
            else:
                y_in = y_flat * mask_flat if mask_flat is not None else y_flat
                h_ext += alpha_y * ((p_g.T @ y_in).astype(np.float64) / denom)
                if beta_ny > 0.0:
                    h_ext += beta_ny * self._nov_y(y_in)

        self.state, _, _ = self.field.advance(self.state, dt, dt=dt, drive=h_ext, learn=learn)

        if learn:
            bp = self.bridge_params
            if v is not None:
                v64 = np.asarray(v, dtype=np.float64)
                err_v = v64 - (p_s @ self.state.x) / n_f
                step_plastic_bridge(
                    self.p_sens,
                    self.state.x,
                    err_v,
                    dt=dt,
                    eta=bp.eta_sens,
                    c_floor=bp.c_floor_sens,
                    adaptive=self.use_adaptive,
                    params=bp,
                )
            if y_flat is not None:
                x32 = self.state.x.astype(np.float32)
                err_y = y_flat - (p_g @ x32) / n_f32
                if mask_flat is not None:
                    err_y = err_y * mask_flat
                step_plastic_bridge(
                    self.p_gen,
                    x32,
                    err_y,
                    dt=dt,
                    eta=bp.eta_gen,
                    c_floor=bp.c_floor_gen,
                    adaptive=self.use_adaptive,
                    params=bp,
                )
                step_lateral_bigram(
                    self.j_lat,
                    y_flat.reshape(self.l_max, self.vocab_size),
                    dt=dt,
                    adaptive=self.use_adaptive,
                    params=bp,
                )

        return self.state

    def lateral_refine(
        self,
        y_hat: NDArray,
        *,
        gain: float = 0.18,
        iters: int = 4,
    ) -> NDArray:
        """Parallel non-ordered bidirectional character-lattice relaxation using `J_lat`."""
        j_eff = self.j_lat.effective().astype(np.float64)
        y_lat = np.asarray(y_hat, dtype=np.float64).copy()
        if j_eff.shape[0] == 0:
            return y_lat
        for _ in range(iters):
            s = 5.0 * (y_lat - y_lat.max(axis=1, keepdims=True))
            prob = np.exp(s)
            prob /= np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
            lat = np.zeros_like(y_lat)
            lat[:-1] += np.einsum("pj,pij->pi", prob[1:], j_eff)
            lat[1:] += np.einsum("pi,pij->pj", prob[:-1], j_eff)
            y_lat = y_hat + gain * lat
        return y_lat

    def readout(self, *, lat_gain: float = 0.18, lat_iters: int = 4) -> Tuple[NDArray, NDArray, NDArray, str]:
        """Read out `(v_hat, y_raw, y_refined, decoded_text)` from current cortical state `x`."""
        p_s = self.p_sens.effective()
        p_g = self.p_gen.effective()
        v_hat = (p_s @ self.state.x) / float(self.n)
        y_raw = (
            (p_g @ self.state.x.astype(np.float32)) / np.float32(self.n)
        ).reshape(self.l_max, self.vocab_size).astype(np.float64)
        y_ref = self.lateral_refine(y_raw, gain=lat_gain, iters=lat_iters)
        return v_hat, y_raw, y_ref, decode_text(y_ref, self.vocab)

    def infer_from_sensory(
        self,
        v: NDArray,
        *,
        steps: int = 45,
        hold_steps: int = 20,
        reset: bool = True,
        alpha_v: float = 2.0,
        beta_nv: float = 0.08,
        dt: float = 0.1,
    ) -> Tuple[NDArray, NDArray, NDArray, NDArray, str]:
        """Infer attractor state from sensory cue `v`, then hold with zero cue."""
        if reset:
            self.reset_activity()
        for _ in range(steps):
            self.step(v=v, dt=dt, learn=False, alpha_v=alpha_v, beta_nv=beta_nv)
        for _ in range(hold_steps):
            self.step(v=None, dt=dt, learn=False)
        v_hat, y_raw, y_ref, text = self.readout()
        return self.state.x.copy(), v_hat, y_raw, y_ref, text

    def infill_from_partial_text(
        self,
        y_obs: NDArray,
        y_mask: NDArray,
        *,
        steps: int = 55,
        hold_steps: int = 15,
        reset: bool = True,
        alpha_y: float = 2.2,
        dt: float = 0.1,
    ) -> Tuple[NDArray, NDArray, NDArray, str]:
        """Non-ordered parallel infilling from partial character observations (e.g. suffix only)."""
        if reset:
            self.reset_activity()
        for _ in range(steps):
            self.step(
                v=None,
                y_obs=y_obs,
                y_mask=y_mask,
                dt=dt,
                learn=False,
                alpha_y=alpha_y,
                beta_ny=0.0,
            )
        for _ in range(hold_steps):
            self.step(v=None, dt=dt, learn=False)
        _, y_raw, y_ref, text = self.readout()
        return self.state.x.copy(), y_raw, y_ref, text


def _cosine(a: NDArray, b: NDArray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_single_seed(
    dataset: Dict,
    *,
    seed: int,
    use_pc: bool,
    use_adaptive: bool,
    hill_release: bool,
    cortex_dim: int = 128,
    dt: float = 0.1,
    collect_samples: bool = False,
) -> Dict:
    """Run the sequential World 1 -> 24 fake shocks -> World 2 benchmark for one arm and seed."""
    rng = np.random.default_rng(seed + 1000)
    topic_ids: List[int] = dataset["topic_ids"]
    answers: List[str] = dataset["answers"]
    vocab: List[str] = dataset["vocab"]
    vocab_size: int = dataset["vocab_size"]
    l_max: int = dataset["l_max"]
    sens_dim: int = dataset["sens_dim"]
    y_targets: List[NDArray] = dataset["y_targets"]
    embs_train: List[NDArray] = dataset["embs_train"]
    embs_test: List[NDArray] = dataset["embs_test"]
    n_topics = len(topic_ids)

    cortex = BidirectionalLivingCortex(
        seed=seed,
        cortex_dim=cortex_dim,
        sens_dim=sens_dim,
        l_max=l_max,
        vocab_size=vocab_size,
        vocab=vocab,
        use_pc=use_pc,
        use_adaptive=use_adaptive,
        hill_release=hill_release,
    )

    # --- WORLD 1: Topics 0, 1, 2 (T00, T02, T04) ---
    for _ in range(2):
        for k in (0, 1, 2):
            y_k = y_targets[k].reshape(-1)
            for idx in range(4):
                v = embs_train[k][idx]
                for _ in range(22):
                    cortex.step(v=v, y_obs=y_k, dt=dt, learn=True)
                for _ in range(6):
                    cortex.step(dt=dt, learn=True)
    for _ in range(25):
        cortex.step(dt=dt, learn=True)

    w1_before = {
        k: cortex.infer_from_sensory(embs_train[k].mean(axis=0), dt=dt)[0]
        for k in (0, 1, 2)
    }

    # --- FAKE SHOCK STORM: 24 brief random sensory cues + random garbage character lattices ---
    for _ in range(24):
        v_fk = rng.normal(0.0, 1.0, size=sens_dim)
        v_fk = (v_fk / max(float(np.linalg.norm(v_fk)), 1e-12)) * np.sqrt(float(sens_dim))
        y_fk = np.zeros((l_max, vocab_size), dtype=np.float32)
        y_fk[np.arange(l_max), rng.integers(0, vocab_size, size=l_max)] = 1.0
        y_fk_flat = y_fk.reshape(-1)
        for _ in range(5):
            cortex.step(v=v_fk, y_obs=y_fk_flat, dt=dt, learn=True)
        for _ in range(12):
            cortex.step(dt=dt, learn=True)

    # --- WORLD 2: Topics 3, 4, 5 (T06, T08, T10) ---
    for _ in range(2):
        for k in (3, 4, 5):
            y_k = y_targets[k].reshape(-1)
            for idx in range(4):
                v = embs_train[k][idx]
                for _ in range(22):
                    cortex.step(v=v, y_obs=y_k, dt=dt, learn=True)
                for _ in range(6):
                    cortex.step(dt=dt, learn=True)
    for _ in range(25):
        cortex.step(dt=dt, learn=True)

    # --- EVALUATION ---
    w1_keep = [
        _cosine(cortex.infer_from_sensory(embs_train[k].mean(axis=0), dt=dt)[0], w1_before[k])
        for k in (0, 1, 2)
    ]

    xs = [cortex.infer_from_sensory(embs_train[k].mean(axis=0), dt=dt)[0] for k in range(n_topics)]
    x_norm_hold = float(np.mean([np.linalg.norm(x) for x in xs]))
    x_mat = np.stack([x / (np.linalg.norm(x) + 1e-12) for x in xs])
    max_attr_ov = float(np.abs(x_mat @ x_mat.T)[~np.eye(n_topics, dtype=bool)].max())
    w_s_norm = float(np.linalg.norm(cortex.state.s))

    char_accs: List[float] = []
    exacts: List[float] = []
    w1_exacts: List[float] = []
    w2_exacts: List[float] = []
    len_matches: List[float] = []
    recon_cos: List[float] = []
    dn_in: List[float] = []
    dn_out: List[float] = []
    lat_raw: List[float] = []
    lat_ref: List[float] = []
    sample_gens: List[Dict] = []

    for k in range(n_topics):
        tgt = answers[k]
        true_ids = np.argmax(y_targets[k], axis=-1)
        n_q = min(4, len(embs_test[k]))
        for idx in range(n_q):
            v = embs_test[k][idx]
            _, v_hat, y_raw, y_ref, gen = cortex.infer_from_sensory(v, dt=dt)
            ok = float(gen == tgt)
            char_accs.append(float(np.mean(np.argmax(y_ref, axis=-1) == true_ids)))
            exacts.append(ok)
            if k < 3:
                w1_exacts.append(ok)
            else:
                w2_exacts.append(ok)
            len_matches.append(float(len(gen) == len(tgt)))
            recon_cos.append(_cosine(v, v_hat))
            if collect_samples and idx == 0:
                sample_gens.append(
                    {"topic": topic_ids[k], "exact": bool(gen == tgt), "target": tgt, "generated": gen}
                )

            v_noisy = v + rng.normal(0.0, 1.4, size=sens_dim)
            dn_in.append(_cosine(v, v_noisy))
            _, v_den, _, _, _ = cortex.infer_from_sensory(v_noisy, dt=dt)
            dn_out.append(_cosine(v, v_den))

            y_corrupt = y_raw + rng.normal(0.0, 0.38, size=y_raw.shape)
            lat_raw.append(float(np.mean(np.argmax(y_corrupt, axis=-1) == true_ids)))
            y_corr_ref = cortex.lateral_refine(y_corrupt, gain=0.45, iters=6)
            lat_ref.append(float(np.mean(np.argmax(y_corr_ref, axis=-1) == true_ids)))

    # Backwards prefix infilling from ONLY suffix characters [mid:], zero sensory cue.
    infill_prefix_accs: List[float] = []
    infill_exacts: List[float] = []
    sample_infills: List[Dict] = []
    for k in range(n_topics):
        tgt = answers[k]
        mid = len(tgt) // 2
        y_mask = np.zeros((l_max, vocab_size), dtype=np.float32)
        y_mask[mid:, :] = 1.0
        _, y_raw, _, gen_inf = cortex.infill_from_partial_text(
            y_targets[k].reshape(-1),
            y_mask.reshape(-1),
            dt=dt,
        )
        true_ids = np.argmax(y_targets[k], axis=-1)
        pred_ids = np.argmax(y_raw, axis=-1)
        infill_prefix_accs.append(float(np.mean(pred_ids[:mid] == true_ids[:mid])))
        infill_exacts.append(float(decode_text(y_raw, vocab) == tgt))
        if collect_samples:
            sample_infills.append(
                {
                    "topic": topic_ids[k],
                    "suffix_cue": tgt[mid:],
                    "exact": bool(decode_text(y_raw, vocab) == tgt),
                    "generated": decode_text(y_raw, vocab),
                }
            )

    # Live mid-generation topic switching & live contradictory 12-char suffix edit (NO reset!).
    sw_ok: List[float] = []
    sw_q_rat: List[float] = []
    ed_ok: List[float] = []
    ed_q_rat: List[float] = []
    sample_edits: List[Dict] = []

    for k in range(n_topics):
        k2 = (k + 3) % n_topics

        # Live switch via moderate unseen cue of topic k2
        cortex.reset_activity()
        for _ in range(35):
            cortex.step(v=embs_test[k][0], dt=dt, learn=False, alpha_v=2.0, beta_nv=0.08)
        for _ in range(15):
            cortex.step(dt=dt, learn=False)
        qb = float(np.mean(cortex.state.q)) if cortex.state.q is not None else 0.0
        qp = qb
        for _ in range(65):
            cortex.step(v=embs_test[k2][0], dt=dt, learn=False, alpha_v=0.85, beta_nv=0.0)
            if cortex.state.q is not None:
                qp = max(qp, float(np.mean(cortex.state.q)))
        for _ in range(15):
            cortex.step(dt=dt, learn=False)
        _, _, _, gen_sw = cortex.readout()
        sw_ok.append(float(gen_sw == answers[k2]))
        sw_q_rat.append(qp / max(qb, 1e-4))

        # Live contradictory 12-char suffix edit (NO sensory cue, NO reset!)
        cortex.reset_activity()
        for _ in range(35):
            cortex.step(v=embs_test[k][0], dt=dt, learn=False, alpha_v=2.0, beta_nv=0.08)
        for _ in range(15):
            cortex.step(dt=dt, learn=False)
        _, _, _, gen_before = cortex.readout()
        qb = float(np.mean(cortex.state.q)) if cortex.state.q is not None else 0.0
        qp = qb
        l2 = len(answers[k2])
        y_mask = np.zeros((l_max, vocab_size), dtype=np.float32)
        y_mask[max(0, l2 - 12) : l2, :] = 1.0
        y_k2 = y_targets[k2].reshape(-1)
        ym_flat = y_mask.reshape(-1)
        for _ in range(65):
            cortex.step(
                v=None,
                y_obs=y_k2,
                y_mask=ym_flat,
                dt=dt,
                learn=False,
                alpha_y=0.85,
                beta_ny=0.0,
            )
            if cortex.state.q is not None:
                qp = max(qp, float(np.mean(cortex.state.q)))
        for _ in range(15):
            cortex.step(dt=dt, learn=False)
        _, _, _, gen_ed = cortex.readout()
        ed_ok.append(float(gen_ed == answers[k2]))
        ed_q_rat.append(qp / max(qb, 1e-4))
        if collect_samples and k in (0, 2):
            sample_edits.append(
                {
                    "from_topic": topic_ids[k],
                    "to_topic": topic_ids[k2],
                    "suffix_edit": answers[k2][max(0, l2 - 12) : l2],
                    "before": gen_before,
                    "after": gen_ed,
                    "exact": bool(gen_ed == answers[k2]),
                    "q_ratio": round(qp / max(qb, 1e-4), 3),
                }
            )

    dn_in_m = float(np.mean(dn_in))
    dn_out_m = float(np.mean(dn_out))
    lat_r_m = float(np.mean(lat_raw))
    lat_f_m = float(np.mean(lat_ref))

    metrics = {
        "x_norm_hold": x_norm_hold,
        "w_s_norm": w_s_norm,
        "w1_keep_cos": float(np.mean(w1_keep)),
        "max_attractor_overlap": max_attr_ov,
        "char_acc": float(np.mean(char_accs)),
        "exact_match": float(np.mean(exacts)),
        "w1_exact": float(np.mean(w1_exacts)),
        "w2_exact": float(np.mean(w2_exacts)),
        "len_match": float(np.mean(len_matches)),
        "sensory_recon_cos": float(np.mean(recon_cos)),
        "denoise_in_cos": dn_in_m,
        "denoise_out_cos": dn_out_m,
        "denoise_gain": dn_out_m - dn_in_m,
        "lat_raw_acc": lat_r_m,
        "lat_refined_acc": lat_f_m,
        "lat_gain": lat_f_m - lat_r_m,
        "infill_prefix_acc": float(np.mean(infill_prefix_accs)),
        "infill_exact": float(np.mean(infill_exacts)),
        "live_switch_exact": float(np.mean(sw_ok)),
        "live_switch_q_ratio": float(np.mean(sw_q_rat)),
        "live_edit_exact": float(np.mean(ed_ok)),
        "live_edit_q_ratio": float(np.mean(ed_q_rat)),
    }
    if collect_samples:
        metrics["samples"] = {
            "free_gen": sample_gens,
            "prefix_infill": sample_infills,
            "live_edits": sample_edits,
        }
    return metrics


def run_benchmark(seeds: Sequence[int] = (0, 1, 2, 3)) -> Dict:
    """Run controlled 4-arm multi-seed benchmark and persist JSON summary."""
    t0 = time.time()
    dataset = load_chinese_free_gen_dataset()
    results_by_arm: Dict[str, Dict] = {}
    samples_seed0: Dict[str, Dict] = {}

    metric_keys = [
        "x_norm_hold",
        "w_s_norm",
        "w1_keep_cos",
        "max_attractor_overlap",
        "char_acc",
        "exact_match",
        "w1_exact",
        "w2_exact",
        "len_match",
        "sensory_recon_cos",
        "denoise_in_cos",
        "denoise_out_cos",
        "denoise_gain",
        "lat_raw_acc",
        "lat_refined_acc",
        "lat_gain",
        "infill_prefix_acc",
        "infill_exact",
        "live_switch_exact",
        "live_switch_q_ratio",
        "live_edit_exact",
        "live_edit_q_ratio",
    ]

    print(
        f"Loaded {len(dataset['topic_ids'])} pure Chinese topics {dataset['topic_ids']} | "
        f"V={dataset['vocab_size']} (incl <EOS>), L_max={dataset['l_max']}, D_sens={dataset['sens_dim']}"
    )

    for arm_name, use_pc, use_adaptive, hill_release in ARMS:
        per_seed: List[Dict] = []
        for s in seeds:
            collect = s == seeds[0] and arm_name == "pc_adaptive_hill"
            m = run_single_seed(
                dataset,
                seed=int(s),
                use_pc=use_pc,
                use_adaptive=use_adaptive,
                hill_release=hill_release,
                collect_samples=collect,
            )
            if collect and "samples" in m:
                samples_seed0[arm_name] = m.pop("samples")
            per_seed.append(m)

        mean_m = {k: float(np.mean([r[k] for r in per_seed])) for k in metric_keys}
        std_m = {k: float(np.std([r[k] for r in per_seed])) for k in metric_keys}
        results_by_arm[arm_name] = {
            "config": {
                "use_pc": use_pc,
                "use_adaptive": use_adaptive,
                "hill_release": hill_release,
            },
            "mean": mean_m,
            "std": std_m,
            "per_seed": per_seed,
        }
        print(
            f"[{arm_name:25s}] "
            f"||x||={mean_m['x_norm_hold']:.1f} W1={mean_m['w1_keep_cos']:.3f} ov={mean_m['max_attractor_overlap']:.2f} | "
            f"ch={mean_m['char_acc']:.3f} ex={mean_m['exact_match']:.3f}±{std_m['exact_match']:.3f} "
            f"(w1={mean_m['w1_exact']:.3f},w2={mean_m['w2_exact']:.3f}) ln={mean_m['len_match']:.3f} | "
            f"rec={mean_m['sensory_recon_cos']:.3f} dn=+{mean_m['denoise_gain']:.3f} | "
            f"lat={mean_m['lat_raw_acc']:.2f}->{mean_m['lat_refined_acc']:.2f} | "
            f"inf={mean_m['infill_prefix_acc']:.3f}/{mean_m['infill_exact']:.3f} | "
            f"sw={mean_m['live_switch_exact']:.3f}({mean_m['live_switch_q_ratio']:.1f}x) | "
            f"ed={mean_m['live_edit_exact']:.3f}({mean_m['live_edit_q_ratio']:.1f}x)"
        )

    elapsed = time.time() - t0
    payload = {
        "seeds": list(seeds),
        "topic_ids": dataset["topic_ids"],
        "vocab_size": dataset["vocab_size"],
        "l_max": dataset["l_max"],
        "sens_dim": dataset["sens_dim"],
        "cortex_dim": 128,
        "bridge_params": asdict(BridgeParams()),
        "arms": results_by_arm,
        "samples_seed0": samples_seed0,
        "elapsed_sec": round(elapsed, 2),
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved results to {OUTPUT} ({elapsed:.2f}s)")
    return payload


if __name__ == "__main__":
    run_benchmark()
