"""Re-check recorded episodes and reproduce the numbers in BLINDLOOP.md.

    python -m blindloop.analysis results/blindloop_gate/v3/opus results/blindloop_haiku55
    python -m blindloop.analysis --plot docs/blindloop_seed9.png --seed 9 <opus dir> <haiku dir>

For every episode it replays the recorded actions, then runs the **takeover test**: replay
the model's first 40 steps, hand the machine to the reference controller, and let it finish
with only the readings the model collected. If the reference then does well, the model had
the information it needed and did not use it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .env import KEYS, BlindLoopEnv
from .policies import Session, do_nothing, reference, run_scripted

Episode = dict[str, Any]


def load(folder: Path) -> list[Episode]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("seed_*.json"))]


def actions(ep: Episode) -> np.ndarray:
    """The inputs that actually ran, one row per step."""
    return np.array([[s["action"]["args"][k] for k in KEYS] for s in ep["steps"] if s["observation"]["ok"]], float)


def replays(ep: Episode) -> bool:
    """The recorded actions still give the recorded readings and score."""
    env = BlindLoopEnv(ep["preset"])
    same = env.reset(ep["info"]["seed"]) == ep["first"]
    reward = 0.0
    for s in ep["steps"]:
        obs, reward, _, _ = env.step(s["action"])
        same &= obs == s["observation"]
    return same and reward == ep["info"]["score"]


def transcript_matches(ep: Episode) -> bool:
    """Anthropic transcripts only: what the model sent and received is what the environment logged."""
    steps, messages = iter(ep["steps"]), ep["messages"]
    for m, reply in zip(messages, messages[1:], strict=False):
        calls = [b for b in m["content"] if b["type"] == "tool_use"] if m["role"] == "assistant" else []
        if calls:
            s = next(steps)
            if (
                calls[0]["input"] != s["action"]["args"]
                or json.loads(reply["content"][0]["content"]) != s["observation"]
            ):
                return False
    return next(steps, None) is None


def takeover(ep: Episode, k: int = 40) -> dict[str, Any] | None:
    """Let the reference finish the model's episode from step ``k``. None if the machine had already tripped."""
    U = actions(ep)
    if len(U) <= k:
        return None
    env = BlindLoopEnv(ep["preset"])
    s = Session(env, env.reset(ep["info"]["seed"]))
    for u in U[:k]:
        s.act(u)
    while not env.done:
        s.act(reference(s))
    return s.info


def report(folder: Path) -> str:
    eps = load(folder)
    seeds = [e["info"]["seed"] for e in eps]
    ref = [run_scripted(reference, s, e["preset"]) for s, e in zip(seeds, eps, strict=True)]
    over = [takeover(e) for e in eps]
    lines = [
        f"## {folder} ({eps[0]['agent']}, {eps[0]['preset']})",
        "| seed | dead time | model | steps used | reference | reference takes over at step 40 |",
        "|---|---|---|---|---|---|",
    ]
    for e, r, o in zip(eps, ref, over, strict=True):
        i = e["info"]
        end = f"{i['steps_used']}{' (trip)' if i['tripped'] else ''}"
        late = f"{o['score']:.3f}" if o else "-"
        lines.append(f"| {i['seed']} | {i['dead_time']} | {i['score']:.3f} | {end} | {r['score']:.3f} | {late} |")
    reached = [(e["info"], o) for e, o in zip(eps, over, strict=True) if o]
    acts = [actions(e) for e in eps]
    idle = np.mean([(np.abs(u[:30]).max(1) == 0).mean() for u in acts])
    hard = np.mean([(np.abs(u[-15:]).max(1) >= 9.5).mean() for u in acts])
    idle_trips = sum(run_scripted(do_nothing, s, e["preset"])["tripped"] for s, e in zip(seeds, eps, strict=True))
    n = len(eps)
    lines += [
        "",
        f"* Passed: model {sum(e['info']['passed'] for e in eps)}/{n}, reference {sum(r['passed'] for r in ref)}/{n}",
        f"* Mean score: model {np.mean([e['info']['score'] for e in eps]):.3f}, reference {np.mean([r['score'] for r in ref]):.3f}",
        f"* Tripped: model {sum(e['info']['tripped'] for e in eps)}/{n}, doing nothing {idle_trips}/{n}",
        f"* Takeover at step 40, {len(reached)} episodes: model {np.mean([i['score'] for i, _ in reached]):.3f}, "
        f"reference on the model's data {np.mean([o['score'] for _, o in reached]):.3f}, {sum(o['passed'] for _, o in reached)} passes",
        f"* All-zero actions in the first 30 steps: {idle:.0%}",
        f"* Actions with an input at its limit in the last 15 steps: {hard:.0%}",
        f"* Recorded actions replay exactly: {sum(map(replays, eps))}/{n}",
    ]
    if all(m.get("usage") for e in eps for m in e["messages"] or [{}] if m.get("role") == "assistant" or not m):
        turns = [m for e in eps for m in e["messages"] if m["role"] == "assistant"]
        stops = sorted({str(m["stop_reason"]) for m in turns})
        extra = sum(sum(b["type"] == "tool_use" for b in m["content"]) > 1 for m in turns)
        lines += [
            f"* Transcript matches the environment log: {sum(map(transcript_matches, eps))}/{n}",
            f"* {len(turns):,} model turns, stop reasons {', '.join(stops)}, {extra} turns with more than one action",
            f"* {sum(m['usage']['output_tokens'] for m in turns):,} output tokens",
        ]
    return "\n".join(lines)


def plot(out: Path, seed: int, folders: list[Path]) -> None:
    """One row per output, one column per controller, all on the same machine."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    eps = [next(e for e in load(f) if e["info"]["seed"] == seed) for f in folders]
    runs = [("Reference (classical)", run_scripted(reference, seed, eps[0]["preset"]))]
    runs += [(e["agent"].split(":")[-1], e["info"]) for e in eps]
    ink, muted, line, band = "#191919", "#666666", "#257de0", "#dcdcdc"
    tol, start, lim = 3, 41, 30
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": ink, "axes.labelcolor": muted})
    fig, axes = plt.subplots(3, len(runs), figsize=(11, 6.2), sharex=True, sharey=True, facecolor="#ffffff")
    for c, (name, info) in enumerate(runs):
        y, r = np.array(info["truth"]["y"]), np.array(info["truth"]["targets"])
        verdict = f"tripped at step {info['steps_used']}" if info["tripped"] else ("pass" if info["passed"] else "fail")
        axes[0, c].set_title(f"{name}\nscore {info['score']:.2f}, {verdict}", loc="left", fontsize=11, color=ink)
        for k in range(3):
            ax, t = axes[k, c], np.arange(len(r))
            ax.set_facecolor("#ffffff")
            ax.fill_between(t, r[:, k] - tol, r[:, k] + tol, step="mid", color=band, lw=0)
            ax.axvline(start - 0.5, color=muted, lw=0.8, ls=(0, (3, 3)))
            ax.plot(np.arange(len(y)), y[:, k], color=line, lw=1.8, solid_capstyle="round")
            if info["tripped"]:
                ax.axvline(len(y) - 1, color=ink, lw=1.2)
                if k == 1:
                    ax.text(len(y) + 1, 22, "machine trips", fontsize=9, color=muted)
            ax.set(xlim=(0, 100), ylim=(-lim, lim), yticks=[-20, 0, 20])
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#c4c4c4")
            ax.tick_params(colors=muted, length=0, labelsize=9)
            if c == 0:
                ax.set_ylabel(f"y{k + 1}", rotation=0, labelpad=12)
    axes[0, 0].text(start + 1, 24, "scoring starts", fontsize=9, color=muted)
    for ax in axes[-1]:
        ax.set_xlabel("step")
    fig.text(0.01, 0.005, "Blue: true output, hidden from the controller. Grey: target ± 3.", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--plot", type=Path, help="draw one seed instead of printing the report (needs matplotlib)")
    ap.add_argument("--seed", type=int, default=9)
    a = ap.parse_args(argv)
    if a.plot:
        plot(a.plot, a.seed, a.folders)
    else:
        print("\n\n".join(report(f) for f in a.folders))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
