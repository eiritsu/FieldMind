"""Continuous, resumable feedback for the FieldMind multi-body experiment.

One energy-gradient evaluation per step. The feedback loop sees soft marginals,
not time indices, discrete answers, success flags, or a prescribed waveform.
Time constants are in simulation units; dt and the integration budget are external.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from fieldmind.multibody import (
    ALL_EDGES, N_SLOTS, TRIADS, MultiBodyBatch, MultiBodyHopfieldMemory,
    multibody_energy_batch,
)


@dataclass(frozen=True)
class FlowConfig:
    temperature: float = 0.42
    gain: float = 4.0
    trend_weight: float = 0.7
    load_weight: float = 0.25
    tau_logits: float = 1.0
    tau_reference: float = 1.0
    tau_activity: float = 2.0
    tau_load: float = 6.0

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Flow coefficients must be finite")
        if min(self.temperature, self.tau_logits, self.tau_reference,
               self.tau_activity, self.tau_load) <= 0:
            raise ValueError("Temperature and time constants must be positive")
        if not 0 <= self.trend_weight <= 1 or min(self.load_weight, self.gain) < 0:
            raise ValueError("Invalid feedback gain")


@dataclass(frozen=True)
class FlowState:
    logits: Tensor        # [batch, slot, candidate]
    activity: Tensor      # leaky occupancy of each candidate
    reference: Tensor | None  # [batch, slot], initialized from first observation
    load: Tensor          # [batch, 1], the only signal shared across tasks


@dataclass(frozen=True)
class FlowTrace:
    # Time major; probabilities include the initial and final states. Other
    # fields are observations at the *start* of each integration interval.
    probabilities: Tensor
    tension: Tensor
    force: Tensor
    load: Tensor


def _center(x: Tensor) -> Tensor:
    return x - x.mean(dim=-1, keepdim=True)


class ContinuousField:
    """Leaky mean-field inference with local adaptation and a slower context.

    The local driving field is -dE/dp, not -dE/dlogits. Subtracting the
    slot mean is a softmax gauge choice. Dynamics and ablations use the same
    gradient, temperature, initial evidence and relaxation time constants.
    """

    def __init__(self, batch: MultiBodyBatch, config: FlowConfig = FlowConfig(),
                 memory: MultiBodyHopfieldMemory | None = None):
        self.batch = batch
        self.config = config
        self.memory = memory
        incidence = batch.h.new_tensor([[float(i in e) for i in range(N_SLOTS)]
                                        for e in ALL_EDGES + TRIADS])
        self.incidence = incidence / incidence.sum(dim=0)

    def start(self, *, prior: Tensor | None = None, load: Tensor | None = None) -> FlowState:
        """Fresh task. Sharing a slow context requires explicit row-wise pairing."""
        u = 1.4 * self.batch.h.detach()
        if prior is not None:
            if prior.shape != u.shape:
                raise ValueError("Prior must have the same shape as the logits")
            u = u + prior.detach()
        if load is None:
            load = u.new_zeros((u.size(0), 1))
        elif load.shape != (u.size(0), 1):
            raise ValueError("Expected one context scalar per batch row")
        return FlowState(u, torch.zeros_like(u), None, load.detach().clone())

    def probabilities(self, state: FlowState) -> Tensor:
        return (state.logits / self.config.temperature).softmax(dim=-1)

    def _observe(self, p: Tensor) -> tuple[Tensor, Tensor]:
        # Autograd only differentiates the instantaneous energy w.r.t. p.
        # No parameter optimization or differentiation through the trajectory.
        b = self.batch
        with torch.enable_grad():
            q = p.detach().requires_grad_(True)
            energy, edges, triples = multibody_energy_batch(q, b)
            if self.memory is not None:
                energy = energy + 18.0 * self.memory.hopfield_energy(q, b.h)
            (gradient,) = torch.autograd.grad(energy.sum(), q)
        gaps = torch.cat((edges.detach() - b.W_min, triples.detach() - b.T_min), dim=1)
        return -_center(gradient), gaps.clamp_min(0) @ self.incidence

    def feedback(self, state: FlowState, tension: Tensor) -> Tensor:
        """Smooth inhibition of occupied alternatives, weaker during progress."""
        c = self.config
        reference = tension if state.reference is None else state.reference
        trend = torch.tanh(2.0 * (reference - tension))
        gain = c.gain * tension * (1 - c.trend_weight * trend) * (1 + c.load_weight * state.load)
        return -gain.unsqueeze(-1) * _center(state.activity)

    @torch.no_grad()
    def run(self, steps: int = 96, dt: float = 0.125, *, state: FlowState | None = None,
            record: bool = False, replay: Tensor | None = None) -> tuple[FlowState, FlowTrace | None]:
        """Advance a task without mutating its starting state. Replay is an
        offline control that substitutes a pre-recorded force for feedback.
        """
        if not isinstance(steps, int) or steps < 1 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Expected positive steps and finite positive dt")
        s = self.start() if state is None else state
        if s.logits.shape != self.batch.h.shape or s.activity.shape != s.logits.shape:
            raise ValueError("Incompatible state shape")
        if replay is not None and replay.shape != (steps, *s.logits.shape):
            raise ValueError("Expected force replay of shape [time, batch, slot, candidate]")
        c = self.config
        # Exact exponential decay for each leak with its source held fixed.
        du, da, dr, dl = (-math.expm1(-dt / tau) for tau in (
            c.tau_logits, c.tau_activity, c.tau_reference, c.tau_load
        ))
        probs, tensions, forces, loads = [], [], [], []
        for i in range(steps):
            p = self.probabilities(s)
            drive, tension = self._observe(p)
            force = self.feedback(s, tension) if replay is None else replay[i]
            if record:
                probs.append(p)
                tensions.append(tension)
                forces.append(force)
                loads.append(s.load)
            ref = tension if s.reference is None else s.reference
            s = FlowState(
                s.logits.lerp(drive + force, du),
                s.activity.lerp(p, da),
                ref.lerp(tension, dr),
                s.load.lerp(0.5 * tension.mean(dim=1, keepdim=True), dl),
            )
        if not record:
            return s, None
        probs.append(self.probabilities(s))
        trace = FlowTrace(torch.stack(probs), torch.stack(tensions),
                          torch.stack(forces), torch.stack(loads))
        return s, trace
