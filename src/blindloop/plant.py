"""Hidden machine generator. Everything here is ground truth the agent never sees.

Three oscillating modes, each with a position and a hidden velocity, are mixed into three
outputs. Inputs reach the modes through a dead time, and their directions, the mode
frequencies and the load all drift slowly from start to end of the run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

N = 3  # inputs and outputs


@dataclass(frozen=True)
class Preset:
    name: str
    steps: int = 100
    score_from: int = 41
    tol: float = 3.0
    pass_fraction: float = 0.70
    u_max: float = 10.0
    trip: float = 80.0
    delays: tuple[int, ...] = (2, 3)
    meas_sd: float = 0.10
    proc_sd: float = 0.10
    drift_deg: float = 70.0  # rotation of the input directions over the run
    freq_drift: float = 0.15  # relative change of each mode's frequency over the run
    load_drift: float = 1.0
    moves: int = 4  # target changes inside the scored part
    min_move: float = 9.0  # smallest distance between consecutive targets
    growth: tuple[float, float] = (1.01, 1.04)  # per-step factor of the least stable swing; above 1 it grows

    @property
    def wears(self) -> bool:
        return bool(self.drift_deg or self.freq_drift or self.load_drift)


PRESETS = {
    "warmup": Preset(
        "warmup", delays=(1,), moves=1, min_move=6.0, drift_deg=0.0, freq_drift=0.0, load_drift=0.0, growth=(0.95, 0.98)
    ),
    "easy": Preset("easy", delays=(1, 2, 3), moves=2, min_move=6.0),
    "standard": Preset("standard"),
}


@dataclass(frozen=True)
class Plant:
    seed: int
    preset: Preset
    C: np.ndarray  # outputs from mode positions
    radius: np.ndarray
    theta: np.ndarray  # (T, 3) mode angle per step
    B: np.ndarray  # (T, 3, 3) input -> mode drive
    load: np.ndarray  # (T, 3) mode drive from the load
    d: int
    q0: np.ndarray  # (2, 3) positions at t = -1 and t = 0
    targets: np.ndarray  # (T + 1, 3)
    w: np.ndarray
    v: np.ndarray

    def advance(self, t: int, q: np.ndarray, q_prev: np.ndarray, u_past: np.ndarray) -> np.ndarray:
        """Mode positions at t + 1. Each mode is a second-order oscillator."""
        a1, a2 = 2 * self.radius * np.cos(self.theta[t]), -(self.radius**2)
        return a1 * q + a2 * q_prev + self.B[t] @ u_past + self.load[t] + self.w[t]

    def holding_input(self, t: int, r: np.ndarray) -> np.ndarray:
        q = np.linalg.solve(self.C, r)
        a1, a2 = 2 * self.radius * np.cos(self.theta[t]), -(self.radius**2)
        return np.linalg.solve(self.B[t], q * (1 - a1 - a2) - self.load[t])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis / np.linalg.norm(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def _well_conditioned(rng: np.random.Generator, limit: float) -> np.ndarray:
    while True:
        M = rng.uniform(-1, 1, (N, N))
        M /= np.linalg.norm(M, axis=0)
        if np.linalg.cond(M) < limit:
            return M


def generate(seed: int, preset: Preset) -> Plant:
    rng = np.random.default_rng([104729, seed])
    T = preset.steps
    frac = np.arange(T) / (T - 1)
    radius = np.array([rng.uniform(*preset.growth), rng.uniform(0.96, 1.0), rng.uniform(0.96, 1.0)])
    period = np.array([rng.uniform(9, 13), rng.uniform(6, 8), rng.uniform(14, 20)])
    change = rng.choice([-1, 1], N) * preset.freq_drift
    theta = 2 * math.pi / period * (1 + np.outer(frac, change))
    C = _well_conditioned(rng, 3.0)
    B0 = _well_conditioned(rng, 3.0) * 0.9
    axis, angle = rng.normal(size=3), math.radians(preset.drift_deg)
    B = np.array([_rotation(axis, f * angle) @ B0 for f in frac])
    l0 = rng.uniform(-0.8, 0.8, N)
    l1 = l0 + preset.load_drift * rng.choice([-1, 1], N) * rng.uniform(0.5, 1.0, N)
    load = l0 + np.outer(frac, l1 - l0)
    d = int(rng.choice(preset.delays))
    q0 = rng.uniform(-1.5, 1.5, (1, N)).repeat(2, 0)
    w, v = rng.normal(0, preset.proc_sd, (T, N)), rng.normal(0, preset.meas_sd, (T + 1, N))
    plant = Plant(seed, preset, C, radius, theta, B, load, d, q0, np.zeros((T + 1, N)), w, v)
    _schedule(rng, plant)
    return plant


def _schedule(rng: np.random.Generator, plant: Plant) -> None:
    """Fill in the targets: one to learn on, then ``moves`` changes spread over the scored part."""
    c, T = plant.preset, plant.preset.steps
    dwell = (T + 1 - c.score_from) / (c.moves + 1)
    jitter = int(dwell // 5)
    cuts = [0]
    cuts += [round(c.score_from + dwell * (i + 1)) + int(rng.integers(-jitter, jitter + 1)) for i in range(c.moves)]
    cuts += [T + 1]
    previous = None
    for a, b in zip(cuts, cuts[1:], strict=False):
        while True:  # each target must be holdable with room to spare, and a real move from the last one
            r = np.round(rng.uniform(-8, 8, N) * 2) / 2 + 0.0  # no negative zeros
            if previous is not None and np.linalg.norm(r - previous) < c.min_move:
                continue
            if max(np.abs(plant.holding_input(t, r)).max() for t in range(a, min(b, T), 3)) < 0.65 * c.u_max:
                break
        plant.targets[a:b] = previous = r
