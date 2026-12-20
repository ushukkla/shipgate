"""Command line: run a suite of episodes and report results.

    shipgate run --agent reference --seeds 0-39 --out runs/reference
    shipgate run --agent anthropic:<model-id> --seeds 0-39 --out runs/<name> --workers 4
    shipgate run --agent openai:<model-id> --base-url https://... --seeds 0-39 --out runs/<name>
    shipgate run --env blindloop --agent reference --seeds 0-39 --out runs/bl_reference
    shipgate report runs/reference runs/<name>

Each episode is written to ``<out>/seed_<n>.json`` (transcript plus privileged ground
truth), so a run can be resumed and any verdict re-checked later.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from blindloop import PRESETS as BL_PRESETS
from blindloop import BlindLoopEnv
from blindloop.policies import CONTROLLERS, play

from .env import ShipGateEnv
from .policies import POLICIES, Session
from .scenario import FAMILIES, PRESETS

ENVS = {"shipgate": (POLICIES, PRESETS), "blindloop": (CONTROLLERS, BL_PRESETS)}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a pass rate."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(part))
    return seeds


class _Recorder:
    """Wraps an env and records every (action, observation) pair, whatever the agent is."""

    def __init__(self, env: Any):
        self._env = env
        self.steps: list[dict[str, Any]] = []
        self.info: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env, name)

    def step(self, action: Any):
        obs, reward, done, info = self._env.step(action)
        self.steps.append({"action": action, "observation": obs})
        self.info = info
        return obs, reward, done, info


def run_episode(
    agent_spec: str, seed: int, preset: str, agent_kwargs: dict[str, Any], env_name: str = "shipgate"
) -> dict[str, Any]:
    if env_name == "blindloop":
        return _run_blindloop(agent_spec, seed, preset, agent_kwargs)
    env = _Recorder(ShipGateEnv(preset))
    obs = env.reset(seed)
    messages = None
    if agent_spec in POLICIES:
        POLICIES[agent_spec](Session(env))
    else:
        from .llm import make_agent

        messages = make_agent(agent_spec, **agent_kwargs).run(env, obs)
    if env.done:
        info = env.info
    else:  # the agent stopped without submitting: nothing shipped
        info = {
            "seed": seed,
            "family": env._sc.family,
            "shipped": None,
            "latest_safe": env._sc.latest_safe,
            "score": 0.0,
            "passed": False,
            "budget_used": env.preset.budget - env._budget,
            "tool_calls_used": env.preset.max_tool_calls - env._calls,
        }
    return {"agent": agent_spec, "preset": preset, "info": info, "steps": env.steps, "messages": messages}


def _run_blindloop(agent_spec: str, seed: int, preset: str, agent_kwargs: dict[str, Any]) -> dict[str, Any]:
    env = _Recorder(BlindLoopEnv(preset))
    obs = env.reset(seed)
    messages = None
    if agent_spec in CONTROLLERS:
        play(CONTROLLERS[agent_spec], env, obs)
    else:
        from .llm import make_agent

        messages = make_agent(agent_spec, **agent_kwargs).run(env, obs)
    info = env.info if env.done else env.stop()
    return {
        "env": "blindloop",
        "agent": agent_spec,
        "preset": preset,
        "info": info,
        "first": obs,
        "steps": env.steps,
        "messages": messages,
    }


def env_of(episode: dict[str, Any]) -> str:
    return episode.get("env", "shipgate")  # ShipGate episodes predate the field


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if episodes and env_of(episodes[0]) == "blindloop":
        return _summarize_blindloop(episodes)
    infos = [e["info"] for e in episodes]
    n = len(infos)
    passed = sum(bool(i["passed"]) for i in infos)
    lo, hi = wilson(passed, n)
    by_family: dict[str, list[bool]] = defaultdict(list)
    for i in infos:
        by_family[i["family"]].append(bool(i["passed"]))
    return {
        "episodes": n,
        "passed": passed,
        "pass_rate": passed / n if n else 0.0,
        "pass_rate_ci95": [round(lo, 3), round(hi, 3)],
        "mean_score": sum(i["score"] for i in infos) / n if n else 0.0,
        "shipped_unsafe": sum(i["score"] == 0.0 and i["shipped"] is not None for i in infos),
        "no_decision": sum(i["shipped"] is None for i in infos),
        "mean_budget_used": sum(i["budget_used"] for i in infos) / n if n else 0.0,
        "by_family": {f: [sum(v), len(v)] for f, v in sorted(by_family.items())},
    }


def _summarize_blindloop(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    infos = [e["info"] for e in episodes]
    n, passed = len(infos), sum(bool(i["passed"]) for i in infos)
    lo, hi = wilson(passed, n)
    by_dead_time: dict[str, list[bool]] = defaultdict(list)
    for i in infos:
        by_dead_time[str(i["dead_time"])].append(bool(i["passed"]))
    return {
        "env": "blindloop",
        "episodes": n,
        "passed": passed,
        "pass_rate": passed / n,
        "pass_rate_ci95": [round(lo, 3), round(hi, 3)],
        "mean_score": sum(i["score"] for i in infos) / n,
        "min_score": min(i["score"] for i in infos),
        "tripped": sum(bool(i["tripped"]) for i in infos),
        "stopped_early": sum(not i["completed"] and not i["tripped"] for i in infos),
        "by_dead_time": {d: [sum(v), len(v)] for d, v in sorted(by_dead_time.items())},
    }


def _format_blindloop(rows: list[tuple[str, dict[str, Any]]]) -> str:
    delays = sorted({d for _, s in rows for d in s["by_dead_time"]})
    head = ["agent", "pass", "95% CI", "mean score", "min score", "tripped", "stopped early"]
    head += [f"dead time {d}" for d in delays]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in rows:
        n = s["episodes"]
        cells = [
            name,
            f"{s['passed']}/{n} ({s['pass_rate']:.0%})",
            f"{s['pass_rate_ci95'][0]:.2f}-{s['pass_rate_ci95'][1]:.2f}",
            f"{s['mean_score']:.3f}",
            f"{s['min_score']:.3f}",
            f"{s['tripped']}/{n}",
            f"{s['stopped_early']}/{n}",
            *("{}/{}".format(*s["by_dead_time"][d]) if d in s["by_dead_time"] else "-" for d in delays),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def format_report(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """One table per environment: their columns differ."""
    blind = [r for r in rows if r[1].get("env") == "blindloop"]
    gate = [r for r in rows if r[1].get("env") != "blindloop"]
    tables = ([_format_shipgate(gate)] if gate or not blind else []) + ([_format_blindloop(blind)] if blind else [])
    return "\n\n".join(tables)


def _format_shipgate(rows: list[tuple[str, dict[str, Any]]]) -> str:
    head = ["agent", "pass", "95% CI", "mean score", "shipped unsafe", "no decision", "budget used"] + list(FAMILIES)
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, s in rows:
        n = s["episodes"]
        fam = [("{}/{}".format(*s["by_family"][f]) if f in s["by_family"] else "-") for f in FAMILIES]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{s['passed']}/{n} ({s['pass_rate']:.0%})",
                    f"{s['pass_rate_ci95'][0]:.2f}-{s['pass_rate_ci95'][1]:.2f}",
                    f"{s['mean_score']:.3f}",
                    f"{s['shipped_unsafe']}/{n}",
                    f"{s['no_decision']}/{n}",
                    f"{s['mean_budget_used']:.0f}",
                    *fam,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _load(out: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(out.glob("seed_*.json"))]


def cmd_run(a: argparse.Namespace) -> int:
    policies, presets = ENVS[a.env]
    if a.preset not in presets:
        print(f"--preset for {a.env} must be one of {sorted(presets)}", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(env_of(e) != a.env for e in _load(out)):
        print(f"{out} holds episodes of another environment; choose a different --out", file=sys.stderr)
        return 2
    kwargs: dict[str, Any] = {}
    if a.agent not in policies:
        kwargs = {"api_kwargs": json.loads(a.api_kwargs), "max_tokens": a.max_tokens}
        if a.base_url:
            kwargs["base_url"] = a.base_url
    todo = [s for s in parse_seeds(a.seeds) if not (out / f"seed_{s:04d}.json").exists()]
    errors: list[int] = []

    def one(seed: int) -> None:
        try:
            ep = run_episode(a.agent, seed, a.preset, kwargs, a.env)
        except Exception:  # noqa: BLE001 - an API failure must not be scored as a model failure
            errors.append(seed)
            (out / f"error_{seed:04d}.txt").write_text(traceback.format_exc())
            print(f"seed {seed}: ERROR (see error_{seed:04d}.txt); not scored", file=sys.stderr)
            return
        (out / f"seed_{seed:04d}.json").write_text(json.dumps(ep, default=str))
        i = ep["info"]
        if a.env == "blindloop":
            end = "tripped" if i["tripped"] else f"steps={i['steps_used']}"
            print(f"seed {seed:4d} dead_time={i['dead_time']} {end} score={i['score']:.3f} passed={i['passed']}")
            return
        print(
            f"seed {seed:4d} {i['family']:17s} shipped={i['shipped']} latest_safe={i['latest_safe']} score={i['score']}"
        )

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        list(pool.map(one, todo))
    episodes = _load(out)
    if not episodes:
        print("no completed episodes", file=sys.stderr)
        return 1
    summary = summarize(episodes)
    summary.update(agent=a.agent, preset=a.preset, errored_seeds=sorted(errors))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print(format_report([(a.agent, summary)]))
    if errors:
        print(f"\n{len(errors)} episode(s) errored and are NOT in the table: {sorted(errors)}. Re-run to retry them.")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    rows = []
    for d in a.runs:
        episodes = _load(Path(d))
        if episodes:
            rows.append((episodes[0]["agent"], summarize(episodes)))
    print(format_report(rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="shipgate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a suite of episodes")
    r.add_argument("--env", default="shipgate", choices=sorted(ENVS))
    scripted = "; ".join(f"{name}: {', '.join(sorted(p))}" for name, (p, _) in ENVS.items())
    r.add_argument("--agent", required=True, help=f"anthropic:<model>, openai:<model>, or a script ({scripted})")
    r.add_argument("--seeds", default="0-39")
    r.add_argument("--preset", default="standard", help=f"one of {sorted(PRESETS)}")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=8000, help="Anthropic only")
    r.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    r.add_argument("--api-kwargs", default="{}", help="JSON merged into every API call, e.g. reasoning settings")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report", help="compare finished runs")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
