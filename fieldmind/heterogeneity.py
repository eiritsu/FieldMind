"""Continuous unit traits on the existing unlabelled collective dynamics.
No input port, readout position or functional class is part of a unit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fieldmind.collective import Network, State, Vector


@dataclass(frozen=True)
class Traits:
    response: Vector     # time multiplier for x
    recovery: Vector     # time multiplier for the local trace a
    plasticity: Vector   # rate multiplier for incoming edges and local gain

    @classmethod
    def draw(cls, n: int, seed: int, width: float = 0.4) -> Traits:
        """Independent draws; center each trait at 1, with no assigned types."""
        if n < 2 or not 0 <= width < 1:
            raise ValueError("Need at least two units and a width in [0, 1)")
        z = np.random.default_rng(seed).uniform(-1, 1, (3, n))
        z -= z.mean(axis=1, keepdims=True)
        z /= np.maximum(np.abs(z).max(axis=1, keepdims=True), 1e-12)
        return cls(*(1.0 + width * z))


@dataclass(frozen=True, kw_only=True)
class VariableNetwork(Network):
    traits: Traits

    @classmethod
    def random(cls, seed: int, size: int = 32, density: float = 0.25, *,
               width: float = 0.4) -> tuple[VariableNetwork, State]:
        """Use the same graph and activity as the homogeneous model for pairing."""
        base, start = Network.random(seed, size, density)
        return cls(base.base, base.contacts, traits=Traits.draw(size, seed + 200000, width)), start

    def __post_init__(self):
        for v in vars(self.traits).values():
            if v.shape != (len(self.base),) or not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError("One positive finite multiplier per unit required")

    def rate(self, s: State, drive: Vector, learn_edges: bool = True,
             learn_gain: bool = True) -> State:
        # Retain the original local laws. Only the rates of change vary.
        d = super().rate(s, drive, learn_edges, learn_gain)
        t = self.traits
        return State(d.x / t.response, d.a / t.recovery,
                     d.w * t.plasticity[:, None], d.b * t.plasticity)

    def probe(self, s: State, signals: Vector, emit: Vector, dt: float, *,
              live: bool = False) -> Vector:
        """Batch replicas of the same frozen slow state with different output cuts.

        A one-unit pulse followed by five unforced units of simulation time.
        Return [cut, time, signal, node] responses, sampled after each step.
        At rest the zero-input twin remains zero exactly. For a live start
        explicitly subtract a no-pulse trajectory for each intervention.
        """
        n = len(self.base)
        if not np.isfinite(dt) or dt <= 0 or not np.isclose(round(1/dt)*dt, 1, rtol=1e-10, atol=0):
            raise ValueError("dt must divide one time unit")
        if signals.ndim != 2 or signals.shape[1] != n or not np.isfinite(signals).all():
            raise ValueError("Expected finite probes with shape [signals, units]")
        if emit.ndim != 2 or emit.shape[1] != n or not np.isin(emit, (0, 1)).all():
            raise ValueError("Expected binary outgoing masks [cuts, units]")
        c, t = self.law, self.traits
        adjacency = c.coupling * (self.base + c.edge_gain * s.w)
        gain = self.feedback_gain(s)
        count, steps = len(signals), round(1 / dt)
        if live:
            signals = np.vstack((signals, np.zeros(n)))
        shape = (len(emit), len(signals), n)
        x = np.broadcast_to(s.x, shape) if live else np.zeros(shape)
        a = np.broadcast_to(s.a, shape) if live else np.zeros(shape)
        out = np.empty((len(emit), 6 * steps, count, n))

        # Vectorized specialization of rate() + Network.advance for fixed w,b.
        # The mask changes only sender columns; cells still receive input.
        def drift(x, a, drive):
            recurrent = (x * emit[:, None, :]) @ adjacency.T
            field = c.self_gain * x + recurrent - gain * a + drive
            return (np.tanh(field) - x) / t.response, (x - a) / (c.tau_trace * t.recovery)

        for k in range(6 * steps):
            drive = signals if k < steps else 0.0
            dx, da = drift(x, a, drive)
            dx, da = drift(x + 0.5 * dt * dx, a + 0.5 * dt * da, drive)
            x, a = x + dt * dx, a + dt * da
            out[:, k] = x[:, :-1] - x[:, -1:] if live else x
        if not np.isfinite(out).all():
            raise FloatingPointError("Unstable probe trajectory")
        return out
