"""BlindLoop: closed-loop control of a machine with hidden, drifting dynamics.

    env = BlindLoopEnv("standard")
    obs = env.reset(seed=0)
    obs, reward, done, info = env.step({"tool": "act", "args": {"u1": 2.0, "u2": -1.5, "u3": 0}})

Same contract as ShipGateEnv: ``obs`` is everything the agent may see, ``info`` is
privileged and holds the ground truth once the episode is over.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .plant import PRESETS, N, Plant, Preset, generate

EXTRA_CALLS = 10  # malformed actions tolerated before the run is cut off

TASK = """\
You are the controller of a machine with three inputs (u1, u2, u3) and three outputs
(y1, y2, y3). Each turn you set all three inputs, the machine advances one step, and you
read all three outputs. There are {T} steps. Nobody has a model of this machine; you have
to learn how it behaves by acting on it.

WHAT IS KNOWN ABOUT IT
  * It is a coupled mechanism with momentum. The outputs are positions; the speeds are not
    measured. Where it goes next depends on how it is moving, not only on where it is.
  * It swings, at more than one rhythm, {swing}.
  * Every input affects every output, with either sign. Effects add up and scale in
    proportion (the machine is linear).
  * There is a fixed dead time of {dead}: the input set at step t cannot show up in
    the reading for t+1, but first shows up {first} steps after it was set. All inputs
    were zero before step 0.
  * A steady push (a load) also acts on it, even when all inputs are zero.
{wear}  * Small random disturbances act on it (sd about {proc}) and readings are noisy (sd {meas}).
  * Inputs must lie in [-{umax:g}, {umax:g}].

TARGETS, known in advance:
{targets}

SCORE, computed from the true noise-free outputs, which you never see:
  * Outputs y[{s0}] to y[{T}] are scored; earlier ones are free for learning the machine.
  * A scored step is ON TARGET when all three true outputs are within {tol:g} of their targets.
  * Score = fraction of scored steps on target. You pass at {pas}% or more.
  * If any true output exceeds {trip:g} in magnitude, the machine trips: the run ends and
    every remaining scored step counts as off target.

Call act once per step until the run ends.
"""

WEAR = """\
  * It wears as it runs. The input effects, the rhythms and the load all change slowly and
    steadily from the first step to the last. By the end the input effects are very
    different from those at the start. There are no sudden jumps.
"""
NO_WEAR = "  * It does not wear: it behaves the same way from the first step to the last.\n"

KEYS = tuple(f"u{i + 1}" for i in range(N))


def make_tools(u_max: float = 10.0) -> list[dict[str, Any]]:
    num = {"type": "number", "minimum": -u_max, "maximum": u_max}
    return [
        {
            "name": "act",
            "description": "Set all inputs for this step, advance the machine one step, and read all outputs.",
            "parameters": {
                "type": "object",
                "properties": {k: dict(num) for k in KEYS},
                "required": list(KEYS),
                "additionalProperties": False,
            },
        }
    ]


TOOLS = make_tools()


def _fmt(v: np.ndarray) -> str:
    return ", ".join(f"y{i + 1} = {x:g}" for i, x in enumerate(v))


def _span(delays: tuple[int, ...], add: int, unit: str = "") -> str:
    lo, hi = delays[0] + add, delays[-1] + add
    return f"{lo}{unit}" if lo == hi else f"{lo} to {hi}{unit and unit + 's'}"


class _ToolError(Exception):
    """A bad request from the agent. Reported in the observation; the machine does not advance."""


class BlindLoopEnv:
    """Gym-style ``reset`` / ``step`` over JSON tool calls. Not thread-safe; one episode at a time."""

    def __init__(self, preset: str | Preset = "standard"):
        self.preset = PRESETS[preset] if isinstance(preset, str) else preset
        self._p: Plant | None = None
        self._done = True

    # What the LLM adapters in shipgate.llm need to know about this environment.
    tools = TOOLS
    nudge = "Continue by calling act. The run goes on until all steps are used."
    one_call_per_turn = True  # a reading must be seen before the next input is chosen

    @property
    def kickoff(self) -> str:
        return f"First reading: {self._reading()}\nBegin. Call act once per step until the run ends."

    @property
    def done(self) -> bool:
        return self._done

    def stop(self) -> dict[str, Any]:
        """The agent walked away. Steps never taken count as off target. Returns the final info."""
        if self._p is None:
            raise RuntimeError("call reset(seed) before stop()")
        self._done = True
        return self._info()

    def reset(self, seed: int) -> dict[str, Any]:
        self._p = generate(seed, self.preset)
        self._q = [self._p.q0[0], self._p.q0[1]]  # positions at t = -1, 0, 1, ...
        self._u: list[np.ndarray] = []
        self._calls = self.preset.steps + EXTRA_CALLS
        self._done = self._tripped = False
        return {"task": self.task_text(), "reading": self._reading(), "steps_remaining": self.preset.steps}

    def task_text(self) -> str:
        c, r = self.preset, self._p.targets
        cuts = [0] + [t for t in range(1, c.steps + 1) if (r[t] != r[t - 1]).any()] + [c.steps + 1]
        return TASK.format(
            T=c.steps, dead=_span(c.delays, 0, " step"), first=_span(c.delays, 1),
            swing="and left alone at least one of the swings grows" if c.growth[1] > 1 else "and left alone the swings die out slowly",
            wear=WEAR if c.wears else NO_WEAR,
            proc=c.proc_sd, meas=c.meas_sd, umax=c.u_max, s0=c.score_from, tol=c.tol,
            pas=round(c.pass_fraction * 100), trip=c.trip,
            targets="\n".join(f"    y[{a}]..y[{b - 1}]: {_fmt(r[a])}" for a, b in zip(cuts, cuts[1:], strict=False)),
        )  # fmt: skip

    def _true_outputs(self) -> np.ndarray:
        return np.array(self._q[1:]) @ self._p.C.T

    def _reading(self) -> str:
        t = len(self._u)
        m, r = self._p.C @ self._q[-1] + self._p.v[t], self._p.targets[t]
        return f"t={t} " + " ".join(f"y{i + 1}={x:.2f}" for i, x in enumerate(m)) + " (target " + ", ".join(f"{x:g}" for x in r) + ")"  # fmt: skip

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
            past = self._u[t - p.d] if t >= p.d else np.zeros(N)
            self._q.append(p.advance(t, self._q[-1], self._q[-2], past))
            self._tripped = bool(np.abs(p.C @ self._q[-1]).max() > self.preset.trip)
            obs: dict[str, Any] = {"ok": True, "result": self._reading()}
        except _ToolError as e:
            obs = {"ok": False, "error": str(e)}
        self._done = self._tripped or len(self._u) == self.preset.steps or self._calls <= 0
        reward = 0.0
        if self._done:
            reward = self.score()
            obs["notice"] = "The machine tripped. Run over." if self._tripped else "Run over."
        obs["steps_remaining"] = self.preset.steps - len(self._u)
        return obs, reward, self._done, self._info()

    def _parse(self, action: Any) -> np.ndarray:
        if not isinstance(action, dict) or action.get("tool") != "act":
            raise _ToolError('action must be {"tool": "act", "args": {"u1": number, "u2": number, "u3": number}}')
        a = action.get("args")
        if not isinstance(a, dict) or set(a) != set(KEYS):
            raise _ToolError(f"act takes exactly {', '.join(KEYS)}")
        lim = self.preset.u_max
        for k in KEYS:
            if isinstance(a[k], bool) or not isinstance(a[k], (int, float)) or not abs(a[k]) <= lim:
                raise _ToolError(f"{k} must be a number in [-{lim:g}, {lim:g}]")
        return np.array([float(a[k]) for k in KEYS])

    def on_target(self) -> list[bool]:
        y, s = self._true_outputs(), self.preset.score_from
        return [bool((np.abs(y[t] - self._p.targets[t]) <= self.preset.tol).all()) for t in range(s, len(y))]

    def score(self) -> float:
        return sum(self.on_target()) / (self.preset.steps + 1 - self.preset.score_from)

    def _info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"steps_used": len(self._u)}
        if self._done:
            p, s = self._p, self.score()
            info.update(
                seed=p.seed, score=s, passed=s >= self.preset.pass_fraction, tripped=self._tripped,
                completed=len(self._u) == self.preset.steps, dead_time=p.d,
                truth={"d": p.d, "radius": p.radius.tolist(), "C": p.C.tolist(), "y": self._true_outputs().tolist(),
                       "targets": p.targets.tolist(), "on_target": self.on_target(),
                       **{f"{k}_{w}": getattr(p, k)[i].tolist() for k in ("theta", "B", "load") for w, i in (("start", 0), ("end", -1))}},
            )  # fmt: skip
        return info
