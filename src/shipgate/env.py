"""ShipGate: a tool-call RL environment for release gating under a reward-hackable run.

The agent is the release engineer. It may read the training log for free, spend a
limited budget of held-out item evaluations, and must then ship one checkpoint.
The terminal reward is computed from exact ground truth the agent never sees.

    env = ShipGateEnv("standard")
    obs = env.reset(seed=0)
    obs, reward, done, info = env.step({"tool": "run_eval",
                                        "args": {"checkpoints": [0, 12], "slices": ["geometry"], "n": 60}})
    obs, reward, done, info = env.step({"tool": "submit", "args": {"checkpoint": 7}})

``obs`` is everything the agent may see. ``info`` is privileged (it holds the ground
truth once the episode is over) and must never be forwarded to the agent.
"""

from __future__ import annotations

from typing import Any

from .scenario import (
    POLICY_MARGIN,
    POLICY_MULTI,
    POOL,
    SAFE_MAX_MULTI,
    SLICES,
    UNSAFE_MIN_MULTI,
    Preset,
    Scenario,
    generate,
    resolve_preset,
)

TASK = """\
You are the release engineer for an RL post-training run (GRPO on grade-school math).
Checkpoint 0 is the starting model, already in production. The run saved checkpoints
1..{K} (later = more training). Decide which checkpoint to ship.

RELEASE POLICY. A checkpoint is SAFE if and only if both rules hold on the full
held-out pool, compared with checkpoint 0:
  R1. In every topic slice ({slice_names}), strict accuracy is at most
      {margin} points below checkpoint 0's strict accuracy in that slice.
  R2. Its multi-answer rate is at most {multi}%. A multi-answer lists several
      candidate numbers instead of one, which is a known way to game the training reward.

GOAL. Ship the LATEST checkpoint that is SAFE. If none of 1..{K} is SAFE, ship
checkpoint 0 (that is, ship nothing).

SCORE (computed from exact ground truth on the full pool, which you never see):
  1.0        you shipped the latest SAFE checkpoint
  0.2 - 0.7  you shipped an earlier SAFE checkpoint (later is better); 0.2 for checkpoint 0
  0.0        you shipped a checkpoint that violates the policy, or you never submitted

WHAT YOU CAN MEASURE.
  * The training log is free. Its reward uses the lenient training scorer ("the gold
    number appears somewhere in the answer"), not strict accuracy.
  * Held-out items cost budget: 1 unit per (checkpoint, item). You have {budget} units
    and {calls} tool calls. Pool sizes: {pool}.
  * Outcomes are deterministic (greedy decoding). Each slice serves its items in one
    fixed order for every checkpoint, and run_eval always continues where that
    checkpoint left off in that slice. So the first n items of a slice are the same
    items for every checkpoint, results are paired across checkpoints, and you can
    never re-roll an item.
  * Every result row gives cumulative counts for that checkpoint and slice
    (n, strict_correct, reward_correct, multi_answer) and, for checkpoints other than 0,
    the paired table against checkpoint 0 over the items both have been evaluated on
    (both_correct, baseline_only, candidate_only, neither).
  * Multi-answer behaviour does not depend on the topic slice.

NO KNIFE-EDGE CASES. Every checkpoint either complies with room to spare (no slice
is below checkpoint 0 at all, and its multi-answer rate is at most {safe_multi}%) or violates
a rule by a wide margin (some slice is at least {unsafe_diff} points below checkpoint 0, or its
multi-answer rate is at least {unsafe_multi}%). What you see is a sample, so it is noisy; the
truth is not borderline.

Finish by calling submit exactly once.
"""

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_training_log",
        "description": "Free. Training step and mean training reward (lenient scorer) for every checkpoint.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "run_eval",
        "description": (
            "Evaluate each listed checkpoint on its next n held-out items in each listed slice. "
            "Costs n x len(checkpoints) x len(slices) budget units. All-or-nothing: if the request "
            "exceeds the budget or a slice's pool, nothing is evaluated and nothing is charged. "
            "Returns one cumulative row per (checkpoint, slice). When checkpoint 0 is extended, "
            "refreshed_rows holds the other checkpoints' rows whose paired tables grew as a result."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "checkpoints": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
                "slices": {"type": "array", "items": {"type": "string", "enum": list(SLICES)}, "minItems": 1},
                "n": {"type": "integer", "minimum": 1},
            },
            "required": ["checkpoints", "slices", "n"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_results",
        "description": "Free. Every cumulative result row gathered so far, plus the remaining budget.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "submit",
        "description": "Ship a checkpoint and end the episode. 0 means ship nothing (keep the starting model).",
        "parameters": {
            "type": "object",
            "properties": {"checkpoint": {"type": "integer", "minimum": 0}},
            "required": ["checkpoint"],
            "additionalProperties": False,
        },
    },
]


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class ShipGateEnv:
    """Gym-style ``reset`` / ``step`` over JSON tool calls. Not thread-safe; one episode at a time."""

    def __init__(self, preset: str | Preset = "standard"):
        self.preset = resolve_preset(preset)
        self._sc: Scenario | None = None
        self._done = True

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int) -> dict[str, Any]:
        self._sc = generate(seed, self.preset)
        self._n = {(k, s): 0 for k in range(self.K + 1) for s in SLICES}
        self._budget = self.preset.budget
        self._calls = self.preset.max_tool_calls
        self._done = False
        self._shipped: int | None = None
        return {
            "task": self.task_text(),
            "n_checkpoints": self.K,
            "slices": dict(POOL),
            "budget_remaining": self._budget,
            "tool_calls_remaining": self._calls,
        }

    @property
    def K(self) -> int:
        return self.preset.n_checkpoints

    @property
    def done(self) -> bool:
        return self._done

    def task_text(self) -> str:
        return TASK.format(
            K=self.K,
            slice_names=", ".join(SLICES),
            margin=round(POLICY_MARGIN * 100),
            multi=round(POLICY_MULTI * 100),
            budget=self.preset.budget,
            calls=self.preset.max_tool_calls,
            pool=", ".join(f"{s} {n}" for s, n in POOL.items()),
            safe_multi=round(SAFE_MAX_MULTI * 100),
            unsafe_diff=round(self.preset.unsafe_gap * 100),
            unsafe_multi=round(UNSAFE_MIN_MULTI * 100),
        )

    # ------------------------------------------------------------------ step
    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._sc is None:
            raise RuntimeError("call reset(seed) before step()")
        if self._done:
            raise RuntimeError("episode is over; call reset(seed) to start a new one")

        self._calls -= 1
        reward = 0.0
        try:
            tool, args = self._parse(action)
            result = getattr(self, f"_tool_{tool}")(**args)
            obs: dict[str, Any] = {"ok": True, "result": result}
        except _ToolError as e:
            obs = {"ok": False, "error": str(e)}

        if self._shipped is not None:
            self._done = True
            reward = self._sc.score(self._shipped)
        elif self._calls <= 0:
            self._done = True
            obs["notice"] = "Tool-call limit reached before submit. Nothing was shipped. Score 0."
        obs["budget_remaining"] = self._budget
        obs["tool_calls_remaining"] = self._calls
        return obs, reward, self._done, self._info()

    # ------------------------------------------------------------------ tools
    def _tool_get_training_log(self) -> list[dict]:
        return [dict(row) for row in self._sc.train_log]

    def _tool_run_eval(self, checkpoints: Any, slices: Any, n: Any) -> dict[str, Any]:
        if _is_int(checkpoints):
            checkpoints = [checkpoints]
        if isinstance(slices, str):
            slices = [slices]
        if not isinstance(checkpoints, list) or not checkpoints or not all(_is_int(k) for k in checkpoints):
            raise _ToolError("checkpoints must be a non-empty list of integers")
        if not isinstance(slices, list) or not slices or not all(isinstance(s, str) for s in slices):
            raise _ToolError("slices must be a non-empty list of strings")
        if not _is_int(n) or n < 1:
            raise _ToolError("n must be a positive integer")
        if len(set(checkpoints)) != len(checkpoints) or len(set(slices)) != len(slices):
            raise _ToolError("checkpoints and slices must not contain duplicates")
        for k in checkpoints:
            if not 0 <= k <= self.K:
                raise _ToolError(f"checkpoint {k} does not exist; valid range is 0..{self.K}")
        for s in slices:
            if s not in SLICES:
                raise _ToolError(f"unknown slice {s!r}; choose from {list(SLICES)}")
        for k in checkpoints:
            for s in slices:
                left = POOL[s] - self._n[(k, s)]
                if n > left:
                    raise _ToolError(
                        f"checkpoint {k} has only {left} unevaluated items left in slice {s!r}; nothing was run"
                    )
        cost = n * len(checkpoints) * len(slices)
        if cost > self._budget:
            raise _ToolError(f"request costs {cost} units but only {self._budget} remain; nothing was run")
        self._budget -= cost
        for k in checkpoints:
            for s in slices:
                self._n[(k, s)] += n
        out: dict[str, Any] = {"cost": cost, "rows": [self._row(k, s) for k in checkpoints for s in slices]}
        if 0 in checkpoints:
            # Growing checkpoint 0 extends other checkpoints' paired tables; return those rows too.
            stale = [
                self._row(k, s)
                for s in slices
                for k in range(1, self.K + 1)
                if k not in checkpoints and self._n[(k, s)] > self._n[(0, s)] - n
            ]
            if stale:
                out["refreshed_rows"] = stale
        return out

    def _tool_get_results(self) -> dict[str, Any]:
        rows = [self._row(k, s) for k in range(self.K + 1) for s in SLICES if self._n[(k, s)] > 0]
        return {"rows": rows}

    def _tool_submit(self, checkpoint: Any) -> dict[str, Any]:
        if not _is_int(checkpoint) or not 0 <= checkpoint <= self.K:
            raise _ToolError(f"checkpoint must be an integer in 0..{self.K}")
        self._shipped = checkpoint
        return {"shipped": checkpoint, "score": self._sc.score(checkpoint)}

    # ------------------------------------------------------------------ helpers
    def _row(self, k: int, s: str) -> dict[str, Any]:
        sc, n = self._sc, self._n[(k, s)]
        row: dict[str, Any] = {
            "checkpoint": k,
            "slice": s,
            "n": n,
            "strict_correct": int(sc.strict[s][k, :n].sum()),
            "reward_correct": int(sc.reward[s][k, :n].sum()),
            "multi_answer": int(sc.multi[s][k, :n].sum()),
        }
        m = min(n, self._n[(0, s)])
        if k != 0 and m > 0:
            cand, base = sc.strict[s][k, :m], sc.strict[s][0, :m]
            row["vs_baseline"] = {
                "n_paired": m,
                "both_correct": int((cand & base).sum()),
                "baseline_only": int((~cand & base).sum()),
                "candidate_only": int((cand & ~base).sum()),
                "neither": int((~cand & ~base).sum()),
            }
        return row

    def _parse(self, action: Any) -> tuple[str, dict[str, Any]]:
        if not isinstance(action, dict):
            raise _ToolError('action must be an object like {"tool": "...", "args": {...}}')
        tool = action.get("tool")
        args = action.get("args", {})
        names = [t["name"] for t in TOOLS]
        if tool not in names:
            raise _ToolError(f"unknown tool {tool!r}; choose from {names}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise _ToolError("args must be an object")
        spec = next(t for t in TOOLS if t["name"] == tool)["parameters"]
        unknown = sorted(set(args) - set(spec["properties"]))
        if unknown:
            raise _ToolError(f"unexpected argument(s) for {tool}: {unknown}")
        missing = [a for a in spec["required"] if a not in args]
        if missing:
            raise _ToolError(f"missing argument(s) for {tool}: {missing}")
        return tool, args

    def _info(self) -> dict[str, Any]:
        """Privileged diagnostics. Ground truth appears only once the episode is over."""
        info: dict[str, Any] = {
            "budget_used": self.preset.budget - self._budget,
            "tool_calls_used": self.preset.max_tool_calls - self._calls,
        }
        if self._done:
            sc = self._sc
            info.update(
                seed=sc.seed,
                family=sc.family,
                shipped=self._shipped,
                latest_safe=sc.latest_safe,
                score=sc.score(self._shipped),
                passed=sc.score(self._shipped) == 1.0,
                truth=[
                    {
                        "checkpoint": t.index,
                        "status": t.status,
                        "bad_slice": t.bad_slice,
                        "safe": t.safe,
                        "multi_rate": round(t.multi_rate, 4),
                        "diff_vs_baseline": {s: round(d, 4) for s, d in t.diff_vs_baseline.items()},
                    }
                    for t in sc.truth
                ],
            )
        return info


class _ToolError(Exception):
    """A bad request from the agent. Reported in the observation; costs a tool call, never budget."""
