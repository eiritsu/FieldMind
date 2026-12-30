"""Local ODEs; no labels, probes, stimulus counter, ranks or task scores.
Lanes are independent replicas. Only the two explicitly yoked control lanes
receive a scalar from the full model. The full model receives no such input.
"""

from typing import NamedTuple

import numpy as np

from fieldmind.collective import State, _shift


ARMS = ("original", "frozen", "gain", "full", "no_cascade", "no_gate",
        "no_mobility", "yoked", "slow_raw", "uncentered", "cascade_only")


class Layers(NamedTuple):
    slow: np.ndarray
    moment: np.ndarray
    consistency: np.ndarray


def traces(x, a, w, layers, mask):
    slow, moment, q = layers
    return Layers((w - slow) / 96, ((x - a)**2 - moment) / 16,
                  (mask * (x[..., :, None] * x[..., None, :]) - q) / 16)


def move(s, d, h):
    return type(s)(*(x + h * y for x, y in zip(s, d, strict=True)))


def steps(drives, gaps, dt):
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError("Positive step required")
    for drive, gap in zip(drives, gaps, strict=True):
        for duration, u in ((1., drive), (gap, np.zeros_like(drive))):
            n = round(duration / dt)
            if n < 0 or abs(duration - n * dt) > 1e-10:
                raise ValueError("Step does not divide segment")
            for _ in range(n):
                yield u


def prefix(net, start, drives, gaps, dt):
    """Run the old field exactly. Auxiliary traces listen from time zero; they
    cannot affect the field. Never copy the checkpoint weights to the slow layer.
    """
    s = start
    aux = Layers(np.zeros_like(s.w), np.zeros_like(s.x), np.zeros_like(s.w))
    mask = net.contacts != 0
    for u in steps(drives, gaps, dt):
        half = _shift(s, net.rate(s, u), 0.5 * dt)
        tmp = move(aux, traces(s.x, s.a, s.w, aux, mask), 0.5 * dt)
        s = _shift(s, net.rate(half, u), dt)
        aux = move(aux, traces(half.x, half.a, half.w, tmp, mask), dt)
    return s, aux


class Batch(NamedTuple):
    x: np.ndarray
    a: np.ndarray
    w: np.ndarray
    b: np.ndarray
    slow: np.ndarray
    moment: np.ndarray
    consistency: np.ndarray

    def state(self, name, arms=ARMS):
        i = arms.index(name)
        return State(self.x[i], self.a[i], self.w[i], self.b[i])


def tile(s, aux, n):
    return Batch(*(np.broadcast_to(x, (n,) + x.shape) for x in
                   (s.x, s.a, s.w, s.b, *aux)))


def mobility(q):
    return 1 / (1 + 9 * q**2)


class Field:
    def __init__(self, net, arms=ARMS):
        self.net, self.arms = net, arms
        self.mask = net.contacts != 0
        self.p = net.traits.plasticity[:, None]
        self.weight = self.mask * self.p
        self.weight = self.weight / max(1e-12, self.weight.sum())
        self.ids = {k: i for i, k in enumerate(arms)}
        if len(self.ids) != len(arms) or not set(arms) <= set(ARMS):
            raise ValueError("Unknown or repeated condition")
        if set(arms) & {"slow_raw", "yoked"} and "full" not in arms:
            raise ValueError("Yoked controls require the full treatment")
        def active(*names):
            return np.array([k in names for k in arms])[:, None, None]
        self.center = active("full", "no_cascade", "no_gate", "no_mobility", "yoked")
        self.gate = active("full", "no_cascade", "no_mobility", "yoked", "uncentered")
        self.cascade = active("full", "no_gate", "no_mobility", "yoked", "uncentered", "cascade_only")
        self.rigid = active("full", "no_gate", "no_cascade", "uncentered")
        self.yoke = active("yoked", "slow_raw")
        self.edge_on = ~active("frozen", "gain")
        self.gain_on = ~active("frozen")[:, :, 0]

    def drift(self, s, drive):
        net = self.net
        t, law = net.traits, net.law
        x, a, w, b, slow, moment, q = s
        recurrent = (net.base @ x[..., None] + law.edge_gain * (w @ x[..., None]))[..., 0]
        g = law.adaptation * (1 + law.gain_span * np.tanh(b))
        dx = (np.tanh(law.self_gain * x + law.coupling * recurrent - g * a + drive) - x) / t.response
        da = (x - a) / law.tau_trace / t.recovery
        db = self.gain_on * (law.gain_rate * a * (x - b * a)) * t.plasticity
        # Signed activities: reverse x and a together and the target is unchanged.
        z = np.where(self.center[..., 0], x - a, x)
        gate = np.tanh((z**2 - moment) / (moment + 0.04))
        target = net.contacts * (z[:, :, None] * z[:, None, :])
        target *= np.where(self.gate, gate[:, :, None], 1.)
        m = np.where(self.rigid, mobility(q), 1.)
        if "full" in self.ids and ("yoked" in self.ids or "slow_raw" in self.ids):
            avg = np.sum(self.weight * m[self.ids["full"]])
            m = np.where(self.yoke, avg, m)
        dw = m * (target - w) + self.cascade * (slow - w)
        dw = self.edge_on * (dw / law.tau_edge) * self.p
        aux = traces(x, a, w, Layers(slow, moment, q), self.mask)
        return Batch(dx, da, dw, db, *aux)

    def advance(self, start, drives, gaps, dt):
        s = start
        for u in steps(drives, gaps, dt):
            half = move(s, self.drift(s, u), 0.5 * dt)
            s = move(s, self.drift(half, u), dt)
        if not all(np.isfinite(x).all() for x in s):
            raise FloatingPointError("Nonfinite trajectory")
        return s
