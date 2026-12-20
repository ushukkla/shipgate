"""Scripted controllers. All read only the task text and the readings, except ``oracle``."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from .env import KEYS, BlindLoopEnv
from .plant import N


class Session:
    """Parses the same text an LLM reads: constants and targets from the task, outputs from readings."""

    def __init__(self, env: Any, obs: dict[str, Any]):
        self.env, self.info = env, {}
        text = obs["task"]
        self.T = int(re.search(r"There are (\d+) steps", text)[1])
        lo, hi = re.search(r"dead time of (\d+)(?: to (\d+))? step", text).groups()
        self.delays = range(int(lo), int(hi or lo) + 1)
        self.u_max = float(re.search(r"Inputs must lie in \[-([\d.]+)", text)[1])
        self.score_from = int(re.search(r"Outputs y\[(\d+)\] to", text)[1])
        self.r = np.zeros((self.T + 1, N))
        for a, b, r in re.findall(r"y\[(\d+)\]\.\.y\[(\d+)\]: (.*)", text):
            self.r[int(a) : int(b) + 1] = [float(x) for x in re.findall(r"= (\S+?)(?:,|$)", r)]
        self.y = [self._read(obs["reading"])]
        self.u: list[np.ndarray] = []
        self.memo: dict[str, Any] = {}

    @staticmethod
    def _read(text: str) -> np.ndarray:
        return np.array([float(x) for x in re.findall(r"y\d=(\S+)", text)])

    @property
    def t(self) -> int:
        return len(self.u)

    def target(self, t: int) -> np.ndarray:
        return self.r[min(t, self.T)]

    def u_at(self, t: int) -> np.ndarray:
        return self.u[t] if 0 <= t < len(self.u) else np.zeros(N)

    def act(self, u: np.ndarray) -> None:
        u = np.round(np.clip(u, -self.u_max, self.u_max), 2)
        obs, _, _, self.info = self.env.step({"tool": "act", "args": dict(zip(KEYS, map(float, u), strict=True))})
        self.u.append(u)
        self.y.append(self._read(obs["result"]))


Controller = Callable[[Session], np.ndarray]


# ------------------------------------------------------------------ model-based control
def _features(s: Session, t: int, d: int, order: int) -> np.ndarray:
    ys = [s.y[max(t - k, 0)] for k in range(order)]
    us = [s.u_at(t - d - k) for k in range(order)]
    return np.concatenate([*ys, *us, [1.0]])


def _fit(s: Session, d: int, order: int, forget: float, trend: float | None) -> tuple[float, np.ndarray]:
    """Weighted ridge least squares for y[t+1], returning the coefficients as of now.

    The task says the machine wears slowly and steadily, so with ``trend`` set every
    coefficient may also change linearly in time, at a ridge-penalised rate.
    """
    n = s.t
    X = np.array([_features(s, t, d, order) for t in range(order - 1, n)])
    Y = np.array(s.y[order : n + 1])
    k = X.shape[1]
    ridge = np.full(k, 0.02)
    if trend is not None:
        age = (np.arange(order - 1, n) - n) / s.T  # zero now, negative in the past
        X, ridge = np.hstack([X, X * age[:, None]]), np.concatenate([ridge, np.full(k, trend)])
    w = forget ** np.arange(len(X))[::-1]
    W = np.linalg.solve(X.T @ (X * w[:, None]) + np.diag(ridge), X.T @ (Y * w[:, None]))
    return float((w[:, None] * (Y - X @ W) ** 2).sum()), W[:k]


def _dead_time(s: Session, order: int) -> int:
    """Pick the dead time that explains all data so far, then keep it once the evidence is in."""
    if "d" in s.memo:
        return s.memo["d"]
    d = min(s.delays, key=lambda d: _fit(s, d, order, 0.98, None)[0])
    if s.t >= 35:
        s.memo["d"] = d
    return d


def _aim(s: Session, W: np.ndarray, d: int, order: int, horizon: int, effort: float) -> np.ndarray:
    """Roll the model through the inputs already in the pipe, then plan ``horizon`` inputs by least squares."""
    H = d + horizon
    ny, nu = order * N, order * N
    # state = stacked past outputs; propagate (constant part, part linear in planned inputs)
    Yc = [s.y[max(s.t - k, 0)] for k in range(order)]
    Yl = [np.zeros((N, N * horizon)) for _ in range(order)]
    rows, rhs = [], []
    for k in range(H):
        t = s.t + k
        c, L = W[ny + nu].copy(), np.zeros((N, N * horizon))
        for i in range(order):
            Ai, Bi = W[i * N : (i + 1) * N].T, W[ny + i * N : ny + (i + 1) * N].T
            c += Ai @ Yc[i]
            L += Ai @ Yl[i]
            j = t - d - i  # time at which this input was or will be set
            if j < s.t:
                c += Bi @ s.u_at(j)
            else:
                L[:, (j - s.t) * N : (j - s.t + 1) * N] += Bi
        Yc, Yl = [c, *Yc[:-1]], [L, *Yl[:-1]]
        if k >= d:
            rows.append(L)
            rhs.append(s.target(t + 1) - c)
    D = np.eye(N * horizon) - np.eye(N * horizon, k=-N)  # input moves, to damp chatter
    last = np.zeros(N * horizon)
    last[:N] = s.u_at(s.t - 1)
    A = np.vstack([*rows, effort * D])
    U = np.linalg.lstsq(A, np.concatenate([*rhs, effort * last]), rcond=None)[0]
    return U[:N]


def model_based(order: int = 2, forget: float = 0.985, trend: float | None = 0.3) -> Controller:
    def ctrl(s: Session) -> np.ndarray:
        t = s.t
        if t < PROBE:  # excitation: a fixed pseudo-random pulse pattern
            return np.random.default_rng(12345 + t).choice([-4.0, 0.0, 4.0], N)
        d = _dead_time(s, order)
        u = _aim(s, _fit(s, d, order, forget, trend)[1], d, order, HORIZON, EFFORT)
        if t < s.score_from - 8:  # keep learning while steps are free
            u = u + np.random.default_rng(999 + t).choice([-1.5, 1.5], N)
        return u

    return ctrl


PROBE, HORIZON, EFFORT = 14, 6, 0.1
reference = model_based()


# ------------------------------------------------------------------ naive baselines
def do_nothing(s: Session) -> np.ndarray:
    return np.zeros(N)


def identify_once(s: Session) -> np.ndarray:
    """The reference without adaptation: the model is frozen when scoring starts."""
    if s.t < s.score_from - 1:
        return reference(s)
    if "W" not in s.memo:
        d = _dead_time(s, 2)
        s.memo["W"], s.memo["d"] = _fit(s, d, 2, 0.985, 0.3)[1], d
    return _aim(s, s.memo["W"], s.memo["d"], 2, HORIZON, EFFORT)


def ignore_dead_time(s: Session) -> np.ndarray:
    """The reference's model, but each input is aimed as if it acted on the very next reading."""
    if s.t < PROBE:
        return reference(s)
    W = _fit(s, _dead_time(s, 2), 2, 0.985, 0.3)[1]
    coast = np.concatenate([s.y[-1], s.y[-2], np.zeros(2 * N), [1.0]]) @ W
    return np.linalg.lstsq(W[2 * N : 3 * N].T, s.target(s.t + 1) - coast, rcond=0.05)[0]


def pid(kp: float, ki: float, kd: float) -> Controller:
    """PID on each output, decoupled through an input-effect matrix measured with one pulse per input."""

    def ctrl(s: Session) -> np.ndarray:
        t = s.t
        if t < 15:
            return 5.0 * np.eye(N)[t // 5] if t % 5 == 0 else np.zeros(N)
        Y = np.array(s.y)
        G = np.array([Y[5 * i + 2 : 5 * i + 6].mean(0) - Y[5 * i : 5 * i + 2].mean(0) for i in range(N)]).T / 5
        e = s.r[15 : t + 1] - Y[15:]
        de = e[-1] - e[-2] if len(e) > 1 else np.zeros(N)
        return np.linalg.pinv(G, rcond=0.1) @ (kp * e[-1] + ki * e.sum(0) + kd * de)

    return ctrl


def oracle(s: Session) -> np.ndarray:
    """Privileged: true parameters and state. An upper bound, for testing only."""
    p, t = s.env._p, s.t
    q, qp = s.env._q[-1], s.env._q[-2]
    for k in range(p.d):
        if t + k < s.T:
            q, qp = p.advance(t + k, q, qp, s.u_at(t + k - p.d)) - p.w[t + k], q
    j = min(t + p.d, s.T - 1)
    base = p.advance(j, q, qp, np.zeros(N)) - p.w[j]
    return np.linalg.solve(p.B[j], np.linalg.solve(p.C, s.target(j + 1)) - base)


CONTROLLERS: dict[str, Controller] = {
    "reference": reference,
    "forget_only": model_based(forget=0.96, trend=None),  # adapts, but does not model the steady wear
    "first_order": model_based(order=1),  # one-step memory: misses the hidden speeds
    "identify_once": identify_once,
    "ignore_dead_time": ignore_dead_time,
    "pid": pid(0.1, 0.0, 0.3),
    "do_nothing": do_nothing,
    "oracle": oracle,
}


def play(ctrl: Controller, env: Any, obs: dict[str, Any]) -> dict[str, Any]:
    """Drive an already reset env to the end and return the privileged episode info."""
    s = Session(env, obs)
    while not env.done:
        s.act(ctrl(s))
    return s.info


def run_scripted(ctrl: Controller, seed: int, preset: Any = "standard") -> dict[str, Any]:
    env = BlindLoopEnv(preset)
    return play(ctrl, env, env.reset(seed))
