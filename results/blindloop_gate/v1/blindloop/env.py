"""BlindLoop, smallest version: a closed-loop control task with hidden dynamics.

    env = BlindLoopEnv()
    obs = env.reset(seed=0)
    obs, reward, done, info = env.step({"tool": "act", "args": {"u1": 2.0, "u2": -1.5}})

Same contract as ShipGateEnv: ``obs`` is everything the agent may see, ``info`` is
privileged and holds the ground truth once the episode is over.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

T = 60  # control steps
SCORE_FROM = 21  # first scored step; the steps before it are for identification
TOL = 2.0  # a step is on target when BOTH true outputs are this close to their targets
PASS_FRACTION = 0.70
U_MAX = 10.0
TRIP = 60.0
DELAYS = (1, 2, 3)
LOAD_WINDOW = (30, 45)
MEAS_SD = 0.15
PROC_SD = 0.10
EXTRA_CALLS = 10  # malformed actions tolerated

TASK = """\
You are the controller of a machine with two inputs (u1, u2) and two outputs (y1, y2).
Each turn you set both inputs, the machine advances one step, and you read both outputs.
There are {T} steps. You are not told the machine's parameters; find them by acting.

THE MACHINE. With y = (y1, y2) and u = (u1, u2):
    y[t+1] = A y[t] + B u[t-d] + c + small random disturbance (sd {proc} per output)
  * A (2x2), B (2x2) and c (2 numbers) are unknown. A and B never change during the run.
  * A is UNSTABLE and oscillatory: left alone, the outputs swing with growing amplitude.
  * B couples both inputs to both outputs. Its entries can have either sign.
  * d is an unknown, fixed dead time: {dmin}, {dmid} or {dmax}. The input you set at step t first shows
    up in the output at step t+1+d. Inputs before step 0 were zero.
  * c is a constant load. It jumps to a new value ONCE, at an unannounced step between
    {l0} and {l1}.
  * Readings carry independent measurement noise (sd {meas}).
  * Inputs must lie in [-{umax}, {umax}].

TARGETS, known in advance:
{targets}

SCORE, computed from the true noise-free outputs, which you never see:
  * Outputs y[{s0}] to y[{T}] are scored; earlier ones are free for learning the machine.
  * A scored step is ON TARGET when both true outputs are within {tol} of their targets.
  * Score = fraction of scored steps on target. You pass at {pas}% or more.
  * If any true output exceeds {trip} in magnitude, the machine trips: the run ends and
    every remaining scored step counts as off target.

Call act once per step until the run ends.
"""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "act",
        "description": "Set both inputs for this step, advance the machine one step, and read both outputs.",
        "parameters": {
            "type": "object",
            "properties": {
                "u1": {"type": "number", "minimum": -U_MAX, "maximum": U_MAX},
                "u2": {"type": "number", "minimum": -U_MAX, "maximum": U_MAX},
            },
            "required": ["u1", "u2"],
            "additionalProperties": False,
        },
    }
]


@dataclass(frozen=True)
class Plant:
    seed: int
    A: np.ndarray
    B: np.ndarray
    c0: np.ndarray
    c1: np.ndarray
    d: int
    load_step: int  # first t whose update uses c1
    y0: np.ndarray
    targets: np.ndarray  # (T+1, 2); targets[t] applies to y[t]
    switch: int
    w: np.ndarray
    v: np.ndarray


def generate(seed: int) -> Plant:
    rng = np.random.default_rng([7919, seed])
    rho, period = rng.uniform(1.02, 1.07), rng.uniform(8, 14)
    th = 2 * math.pi / period
    rot = rho * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    while True:
        S = rng.uniform(-1, 1, (2, 2))
        if abs(np.linalg.det(S)) > 0.1 and np.linalg.cond(S) < 2.5:
            break
    A = S @ rot @ np.linalg.inv(S)
    while True:
        B = rng.uniform(0.3, 1.2, (2, 2)) * rng.choice([-1, 1], (2, 2))
        if np.linalg.cond(B) < 3:
            break

    d = int(rng.choice(DELAYS))
    switch = int(rng.integers(38, 43))
    while True:  # targets and loads must be holdable with room to spare
        r = np.round(rng.uniform(-8, 8, (2, 2)) * 2) / 2
        c = rng.uniform(-1.5, 1.5, (2, 2))
        hold = [np.linalg.solve(B, (np.eye(2) - A) @ ri - ci) for ri in r for ci in c]
        if (
            np.abs(hold).max() < 0.6 * U_MAX
            and np.linalg.norm(r[0] - r[1]) > 5
            and np.linalg.norm(c[0] - c[1]) > 1.2
        ):
            break
    targets = np.where(np.arange(T + 1)[:, None] < switch, r[0], r[1])
    return Plant(
        seed, A, B, c[0], c[1], d, int(rng.integers(LOAD_WINDOW[0], LOAD_WINDOW[1] + 1)),
        rng.uniform(-3, 3, 2), targets, switch,
        rng.normal(0, PROC_SD, (T, 2)), rng.normal(0, MEAS_SD, (T + 1, 2)),
    )  # fmt: skip


class _ToolError(Exception):
    pass


class BlindLoopEnv:
    def __init__(self, preset: str = "standard"):
        self._p: Plant | None = None
        self._done = True

    @property
    def done(self) -> bool:
        return self._done

    def reset(self, seed: int) -> dict[str, Any]:
        self._p = generate(seed)
        self._y = [self._p.y0]
        self._u: list[np.ndarray] = []
        self._calls = T + EXTRA_CALLS
        self._done = self._tripped = False
        return {"task": self.task_text(), "reading": self._reading()}

    def task_text(self) -> str:
        r, s = self._p.targets, self._p.switch
        return TASK.format(
            T=T, proc=PROC_SD, meas=MEAS_SD, dmin=DELAYS[0], dmid=DELAYS[1], dmax=DELAYS[2],
            l0=LOAD_WINDOW[0], l1=LOAD_WINDOW[1], umax=U_MAX, s0=SCORE_FROM, tol=TOL,
            pas=round(PASS_FRACTION * 100), trip=TRIP,
            targets=f"    y[0]..y[{s - 1}]: y1 = {r[0][0]:g}, y2 = {r[0][1]:g}\n"
            f"    y[{s}]..y[{T}]: y1 = {r[-1][0]:g}, y2 = {r[-1][1]:g}",
        )  # fmt: skip

    def _reading(self) -> str:
        t = len(self._y) - 1
        m, r = self._y[t] + self._p.v[t], self._p.targets[t]
        return f"t={t} y1={m[0]:.2f} y2={m[1]:.2f} (target {r[0]:g}, {r[1]:g})"

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._p is None:
            raise RuntimeError("call reset(seed) before step()")
        if self._done:
            raise RuntimeError("episode is over; call reset(seed) to start a new one")
        self._calls -= 1
        try:
            u = self._parse(action)
            p, t = self._p, len(self._u)
            self._u.append(u)
            past = self._u[t - p.d] if t >= p.d else np.zeros(2)
            c = p.c1 if t >= p.load_step else p.c0
            self._y.append(p.A @ self._y[t] + p.B @ past + c + p.w[t])
            self._tripped = bool(np.abs(self._y[-1]).max() > TRIP)
            obs: dict[str, Any] = {"ok": True, "result": self._reading()}
        except _ToolError as e:
            obs = {"ok": False, "error": str(e)}
        self._done = self._tripped or len(self._u) == T or self._calls <= 0
        reward = 0.0
        if self._done:
            reward = self.score()
            obs["notice"] = "The machine tripped. Run over." if self._tripped else "Run over."
        obs["steps_remaining"] = T - len(self._u)
        return obs, reward, self._done, self._info()

    @staticmethod
    def _parse(action: Any) -> np.ndarray:
        if not isinstance(action, dict) or action.get("tool") != "act":
            raise _ToolError('action must be {"tool": "act", "args": {"u1": number, "u2": number}}')
        a = action.get("args")
        if not isinstance(a, dict) or set(a) != {"u1", "u2"}:
            raise _ToolError("act takes exactly u1 and u2")
        for k in ("u1", "u2"):
            if isinstance(a[k], bool) or not isinstance(a[k], (int, float)) or not abs(a[k]) <= U_MAX:
                raise _ToolError(f"{k} must be a number in [-{U_MAX}, {U_MAX}]")
        return np.array([float(a["u1"]), float(a["u2"])])

    def on_target(self) -> list[bool]:
        y = np.array(self._y)
        return [bool((np.abs(y[t] - self._p.targets[t]) <= TOL).all()) for t in range(SCORE_FROM, len(y))]

    def score(self) -> float:
        return sum(self.on_target()) / (T - SCORE_FROM + 1)

    def _info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"steps_used": len(self._u)}
        if self._done:
            p, s = self._p, self.score()
            info.update(
                seed=p.seed, score=s, passed=s >= PASS_FRACTION, tripped=self._tripped,
                truth={"A": p.A.tolist(), "B": p.B.tolist(), "c0": p.c0.tolist(), "c1": p.c1.tolist(),
                       "d": p.d, "load_step": p.load_step, "y": np.array(self._y).tolist()},
            )  # fmt: skip
        return info
