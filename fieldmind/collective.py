"""Unlabelled FieldMind dynamics. Units see only their own state, incident
edges and a continuous drive. No task, target, phase, clock or readout in the ODE.
The equations and learning rules are designed; the resulting groups are not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Dynamics:
    self_gain: float = 1.4
    coupling: float = 1.0
    adaptation: float = 1.15
    tau_trace: float = 4.0
    tau_edge: float = 16.0
    edge_gain: float = 2.4
    gain_rate: float = 0.08
    gain_span: float = 0.7

    def __post_init__(self):
        if not all(math.isfinite(x) for x in vars(self).values()):
            raise ValueError("Coefficients must be finite")
        if min(self.tau_trace, self.tau_edge) <= 0 or self.gain_rate < 0:
            raise ValueError("Invalid time scale")


@dataclass(frozen=True)
class State:
    x: Vector       # instantaneous activity
    a: Vector       # local leaky trace
    w: Vector       # slow edge coefficients
    b: Vector       # local feedback parameters


@dataclass(frozen=True)
class Network:
    base: Vector    # signed fixed contacts, row = receiving unit
    contacts: Vector  # normalized sparse support; no diagonal
    law: Dynamics = Dynamics()

    @classmethod
    def random(cls, seed: int, size: int = 32, density: float = 0.25) -> tuple[Network, State]:
        """Independent random connections and biases of the initial state only.
        No spatial layout, planted block or grouping; disconnected graphs are allowed.
        """
        if size < 2 or not 0 < density <= 1:
            raise ValueError("Invalid size or density")
        rng = np.random.default_rng(seed)
        upper = np.triu(rng.random((size, size)) < density, 1)
        mask = upper | upper.T
        degree = np.maximum(mask.sum(1), 1)
        signed = np.triu(rng.normal(size=mask.shape), 1)
        base = 0.48 * (signed + signed.T) * mask / np.sqrt(np.outer(degree, degree))
        net = cls(base, mask / degree[:, None])
        initial = State(rng.normal(0, 0.12, size), np.zeros(size), np.zeros_like(base), np.zeros(size))
        return net, initial

    def feedback_gain(self, s: State) -> Vector:
        return self.law.adaptation * (1.0 + self.law.gain_span * np.tanh(s.b))

    def rate(self, s: State, drive: Vector, learn_edges: bool = True,
             learn_gain: bool = True) -> State:
        """A local signed Hebbian trace and a local least-squares update.
        b learns to predict x from a. Its bounded transform scales negative
        feedback. Disabling learning freezes the coefficients, not their action.
        """
        c = self.law
        x, a = s.x, s.a
        recur = self.base @ x + c.edge_gain * (s.w @ x)
        field = c.self_gain * x + c.coupling * recur - self.feedback_gain(s) * a + drive
        dx = np.tanh(field) - x
        da = (x - a) / c.tau_trace
        dw = ((self.contacts * np.outer(x, x) - s.w) / c.tau_edge
              if learn_edges else np.zeros_like(s.w))
        db = (c.gain_rate * a * (x - s.b * a) if learn_gain else np.zeros_like(s.b))
        return State(dx, da, dw, db)

    def advance(self, start: State, duration: float, *, dt: float, drive: Vector | None = None,
                learn_edges: bool = True, learn_gain: bool = True) -> tuple[State, Vector]:
        """Explicit midpoint integration. No mutation of start. The returned
        activity series includes both endpoints; pulses are piecewise constant.
        """
        if not (math.isfinite(dt) and math.isfinite(duration) and dt > 0 and duration > 0):
            raise ValueError("Positive finite duration and step required")
        steps = round(duration / dt)
        if steps < 1 or not math.isclose(steps * dt, duration, rel_tol=1e-10):
            raise ValueError("Step must divide duration")
        if drive is None:
            drive = np.zeros_like(start.x)
        if drive.shape != start.x.shape or not np.isfinite(drive).all():
            raise ValueError("One finite input per node required")
        activity = np.empty((steps + 1, start.x.size))
        s = start
        activity[0] = s.x
        for k in range(steps):
            half = _shift(s, self.rate(s, drive, learn_edges, learn_gain), dt / 2)
            s = _shift(s, self.rate(half, drive, learn_edges, learn_gain), dt)
            activity[k + 1] = s.x
        if not all(np.isfinite(v).all() for v in (activity, s.a, s.w, s.b)):
            raise FloatingPointError("Divergent field")
        return s, activity


def _shift(s: State, ds: State, h: float) -> State:
    return State(s.x + h * ds.x, s.a + h * ds.a, s.w + h * ds.w, s.b + h * ds.b)
