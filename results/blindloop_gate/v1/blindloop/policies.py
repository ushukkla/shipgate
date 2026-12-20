"""Scripted controllers. All see only the task constants and the text readings (except ``oracle``)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from .env import DELAYS, SCORE_FROM, U_MAX, BlindLoopEnv, T


class Session:
    """Parses the same text an LLM reads: targets from the task, outputs from each reading."""

    def __init__(self, env: Any, obs: dict[str, Any]):
        self.env, self.info = env, {}
        spans = re.findall(r"y\[(\d+)\]\.\.y\[(\d+)\]: y1 = (\S+), y2 = (\S+)", obs["task"])
        self.r = np.zeros((T + 1, 2))
        for a, b, r1, r2 in spans:
            self.r[int(a) : int(b) + 1] = float(r1), float(r2)
        self.y = [self._read(obs["reading"])]
        self.u: list[np.ndarray] = []

    @staticmethod
    def _read(text: str) -> np.ndarray:
        return np.array([float(x) for x in re.search(r"y1=(\S+) y2=(\S+)", text).groups()])

    @property
    def t(self) -> int:
        return len(self.u)

    def target(self, t: int) -> np.ndarray:
        return self.r[min(t, T)]

    def act(self, u: np.ndarray) -> None:
        u = np.round(np.clip(u, -U_MAX, U_MAX), 2)
        obs, _, _, self.info = self.env.step({"tool": "act", "args": {"u1": float(u[0]), "u2": float(u[1])}})
        self.u.append(u)
        self.y.append(self._read(obs["result"]))


Controller = Callable[[Session], np.ndarray]


# ------------------------------------------------------------------ reference
def _fit(s: Session, d: int) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Ridge least squares of y[t+1] on (y[t], u[t-d], 1). Returns (sse, A, B, residuals without c)."""
    n = s.t
    Y = np.array(s.y)
    U = np.vstack([np.zeros((d, 2)), np.array(s.u).reshape(-1, 2)])[:n]
    # two load levels: try every split after step 30 and keep the best one
    best = None
    for split in [n] + list(range(30, n - 2)):
        step = (np.arange(n) >= split).astype(float)
        X = np.column_stack([Y[:n], U, np.ones(n), step])
        W = np.linalg.solve(X.T @ X + 1e-2 * np.eye(6), X.T @ Y[1 : n + 1])
        sse = float(((Y[1 : n + 1] - X @ W) ** 2).sum()) + (0.6 if split < n else 0.0)
        if best is None or sse < best[0]:
            best = (sse, W[:2].T, W[2:4].T, W[4] + (W[5] if split < n else 0.0))
    return best


def reference(s: Session) -> np.ndarray:
    """Identify by least squares for each dead time, predict past the dead time, then aim at the target."""
    t = s.t
    if t < 8:  # excitation: distinct pulses on each input
        return np.array([(5, 0), (0, 5), (-5, 0), (0, -5), (5, 5), (-5, 0), (0, -5), (0, 5)][t], float)
    d, (_, A, B, c) = min(((d, _fit(s, d)) for d in DELAYS), key=lambda kv: kv[1][0])
    y = s.y[-1]
    if t > 12:  # one-step Kalman-style smoothing of the noisy reading
        y = 0.7 * y + 0.3 * (A @ s.y[-2] + B @ (s.u[t - 1 - d] if t - 1 >= d else np.zeros(2)) + c)
    for k in range(d):
        y = A @ y + B @ s.u[t - d + k] + c
    # minimise |y+ - r|^2 + small input cost around the holding input
    r = s.target(t + 1 + d)
    return np.linalg.solve(B.T @ B + 0.02 * np.eye(2), B.T @ (r - A @ y - c))


# ------------------------------------------------------------------ naive baselines
def do_nothing(s: Session) -> np.ndarray:
    return np.zeros(2)


def pid(kp: float, ki: float, kd: float, signs: bool = True) -> Controller:
    """Decoupled PID, one loop per output. Pulse test first to learn pairing and sign."""

    def ctrl(s: Session) -> np.ndarray:
        t = s.t
        if t < 10:
            return np.array([(5, 0)] + [(0, 0)] * 4 + [(0, 5)] + [(0, 0)] * 4, float)[t]
        Y = np.array(s.y)
        g = np.array([Y[2:6].mean(0) - Y[:2].mean(0), Y[7:11].mean(0) - Y[4:6].mean(0)]).T  # g[out, in]
        swap = abs(g[0, 0] * g[1, 1]) < abs(g[0, 1] * g[1, 0])
        e = np.array([s.target(k) - Y[k] for k in range(10, t + 1)])
        de = e[-1] - e[-2] if len(e) > 1 else np.zeros(2)
        v = kp * e[-1] + ki * e.sum(0) + kd * de
        if swap:
            return np.array([np.sign(g[1, 0]) * v[1], np.sign(g[0, 1]) * v[0]])
        return np.array([np.sign(g[0, 0]) * v[0], np.sign(g[1, 1]) * v[1]])

    return ctrl


def identify_once(s: Session) -> np.ndarray:
    """The reference, frozen: identifies on the free steps and never updates the model or the load."""
    if s.t < SCORE_FROM - 1:
        return reference(s)
    if not hasattr(s, "frozen"):
        s.frozen = min(((d, _fit(s, d)) for d in DELAYS), key=lambda kv: kv[1][0])
    d, (_, A, B, c) = s.frozen
    y = s.y[-1]
    for k in range(d):
        y = A @ y + B @ s.u[s.t - d + k] + c
    return np.linalg.solve(B, s.target(s.t + 1 + d) - A @ y - c)


def ignore_dead_time(s: Session) -> np.ndarray:
    """Correct identification, but aims from the current reading as if the input acted at once."""
    if s.t < 8:
        return reference(s)
    _, A, B, c = min((_fit(s, d) for d in DELAYS), key=lambda f: f[0])
    return np.linalg.solve(B, s.target(s.t + 1) - A @ s.y[-1] - c)


def oracle(s: Session) -> np.ndarray:
    """Privileged: true parameters and state. An upper bound, for testing only."""
    p, t = s.env._p, s.t
    y = s.env._y[-1]
    for k in range(p.d):
        y = p.A @ y + p.B @ (s.u[t - p.d + k] if t - p.d + k >= 0 else np.zeros(2)) + (p.c1 if t + k >= p.load_step else p.c0)
    c = p.c1 if t + p.d >= p.load_step else p.c0
    return np.linalg.solve(p.B, s.target(t + 1 + p.d) - p.A @ y - c)


CONTROLLERS: dict[str, Controller] = {
    "reference": reference,
    "do_nothing": do_nothing,
    "pid": pid(0.3, 0.02, 0.3),
    "identify_once": identify_once,
    "ignore_dead_time": ignore_dead_time,
    "oracle": oracle,
}


def run_scripted(ctrl: Controller, seed: int) -> dict[str, Any]:
    env = BlindLoopEnv()
    s = Session(env, env.reset(seed))
    while not env.done:
        s.act(ctrl(s))
    return s.info
