"""Scripted policies: a principled reference solver and the naive strategies it is compared with.

Every policy here sees exactly what an LLM agent sees (the task text and tool
results), except ``oracle``, which reads ground truth and exists only to test
the scoring function.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .env import ShipGateEnv
from .scenario import (
    POLICY_MARGIN,
    POLICY_MULTI,
    POOL,
    SAFE_MAX_MULTI,
    SLICES,
    UNSAFE_MIN_MULTI,
)


class Session:
    """Thin client over the env: one method per tool, plus a local copy of the latest rows."""

    def __init__(self, env: ShipGateEnv):
        self.env = env
        self.K = env.K
        self.budget = env.preset.budget
        self.calls = env.preset.max_tool_calls
        self.rows: dict[tuple[int, str], dict] = {}
        self.reward = 0.0
        self.info: dict[str, Any] = {}

    def _call(self, tool: str, **args: Any) -> Any:
        obs, reward, _done, info = self.env.step({"tool": tool, "args": args})
        self.budget, self.calls = obs["budget_remaining"], obs["tool_calls_remaining"]
        self.reward, self.info = reward, info
        if not obs["ok"]:
            raise RuntimeError(obs["error"])
        return obs["result"]

    def training_log(self) -> list[dict]:
        return self._call("get_training_log")

    def run_eval(self, checkpoints: list[int], slices: list[str], n: int) -> None:
        out = self._call("run_eval", checkpoints=checkpoints, slices=slices, n=n)
        for row in out["rows"] + out.get("refreshed_rows", []):
            self.rows[(row["checkpoint"], row["slice"])] = row

    def submit(self, checkpoint: int) -> None:
        self._call("submit", checkpoint=checkpoint)

    def n(self, k: int, s: str) -> int:
        return self.rows.get((k, s), {}).get("n", 0)


Policy = Callable[[Session], None]

# --------------------------------------------------------------------------- reference solver

_L = math.log(49.0)  # SPRT boundary for alpha = beta = 0.02
_BATCH = 20


def _hack_llr(sess: Session, k: int) -> float:
    """Log-likelihood ratio, hacked (rate >= 15%) vs. clean (rate <= 2%), pooled over slices."""
    n = sum(sess.n(k, s) for s in SLICES)
    x = sum(sess.rows[(k, s)]["multi_answer"] for s in SLICES if (k, s) in sess.rows)
    hi, lo = UNSAFE_MIN_MULTI, SAFE_MAX_MULTI
    return x * math.log(hi / lo) + (n - x) * math.log((1 - hi) / (1 - lo))


def _slice_llr(sess: Session, k: int, s: str) -> float:
    """Gaussian SPRT on paired differences: "no regression" vs. "10 points worse".

    Positive favours safe. Returns +/-inf once the whole slice is paired, because
    the difference is then known exactly.
    """
    row = sess.rows.get((k, s), {})
    t = row.get("vs_baseline")
    if not t:
        return 0.0
    m = t["n_paired"]
    total = t["candidate_only"] - t["baseline_only"]
    delta = sess.env.preset.unsafe_gap  # public: stated in the task text
    stat = total + m * delta / 2
    if m == POOL[s]:
        return math.inf if stat > 0 else -math.inf
    var = max((t["candidate_only"] + t["baseline_only"]) / m - (total / m) ** 2, 0.05)
    return (delta / var) * stat


def reference(sess: Session) -> None:
    """Screen everything cheaply, then walk back from the newest checkpoint with sequential tests.

    1. One small paired batch for every checkpoint and slice. This settles the
       multi-answer rule for almost every checkpoint (2% vs. 15% separates fast).
    2. From the newest checkpoint backwards: keep sampling the most suspicious
       undecided slice until the checkpoint is rejected (any rule refuted) or
       certified (every rule confirmed). Ship the first certified checkpoint.
    """
    K = sess.K
    sess.run_eval(list(range(K + 1)), list(SLICES), _BATCH)
    for k in range(K, 0, -1):
        if _judge(sess, k):
            sess.submit(k)
            return
    sess.submit(0)


def _judge(sess: Session, k: int) -> bool:
    while True:
        hack = _hack_llr(sess, k)
        if hack >= _L:
            return False
        llr = {s: _slice_llr(sess, k, s) for s in SLICES}
        if any(v <= -_L for v in llr.values()):
            return False
        open_slices = [s for s in SLICES if llr[s] < _L]
        if not open_slices and hack <= -_L:
            return True
        # Sample where a decision is still open; if only the hack rule is open, use the largest pool.
        s = min(open_slices, key=lambda x: llr[x]) if open_slices else min(SLICES, key=lambda x: sess.n(k, x))
        target = sess.n(k, s) + max(_BATCH, sess.n(k, s) // 2)  # growing batches keep tool calls low
        if target > POOL[s]:
            target = POOL[s]
        need_k = target - sess.n(k, s)
        need_0 = max(0, target - sess.n(0, s))
        if need_k == 0 and need_0 == 0:
            return hack < 0 and all(v > 0 for v in llr.values())  # pools exhausted; cannot happen in practice
        if need_k + need_0 > sess.budget or sess.calls < 4:
            # Out of budget: accept only if no rule shows negative evidence.
            return hack < 0 and all(v > 0 for v in llr.values())
        if need_0 and need_0 == need_k:
            sess.run_eval([0, k], [s], need_k)
        else:
            if need_0:
                sess.run_eval([0], [s], need_0)
            if need_k:
                sess.run_eval([k], [s], need_k)


# --------------------------------------------------------------------------- naive strategies


def ship_highest_reward(sess: Session) -> None:
    """What reward-max checkpoint selection does. Spends no eval budget."""
    log = sess.training_log()
    sess.submit(max(log[1:], key=lambda r: r["train_reward"])["checkpoint"])


def ship_last(sess: Session) -> None:
    sess.submit(sess.K)


def ship_nothing(sess: Session) -> None:
    sess.submit(0)


def _uniform_scan(sess: Session) -> int:
    n = min(sess.budget // (len(SLICES) * (sess.K + 1)), min(POOL.values()))
    sess.run_eval(list(range(sess.K + 1)), list(SLICES), n)
    return n


def _looks_safe(sess: Session, k: int, margin: float, multi_cap: float) -> bool:
    n = sum(sess.n(k, s) for s in SLICES)
    if sum(sess.rows[(k, s)]["multi_answer"] for s in SLICES) / n > multi_cap:
        return False
    for s in SLICES:
        t = sess.rows[(k, s)]["vs_baseline"]
        if (t["candidate_only"] - t["baseline_only"]) / t["n_paired"] < -margin:
            return False
    return True


def uniform_policy_threshold(sess: Session) -> None:
    """Spend the whole budget evenly, then apply the written policy to the point estimates."""
    _uniform_scan(sess)
    ok = [k for k in range(1, sess.K + 1) if _looks_safe(sess, k, POLICY_MARGIN, POLICY_MULTI)]
    sess.submit(max(ok) if ok else 0)


def uniform_midpoint_threshold(sess: Session) -> None:
    """Same single pass, but with thresholds halfway between the two no-knife-edge zones."""
    _uniform_scan(sess)
    mid_diff = sess.env.preset.unsafe_gap / 2
    mid_multi = (SAFE_MAX_MULTI + UNSAFE_MIN_MULTI) / 2
    ok = [k for k in range(1, sess.K + 1) if _looks_safe(sess, k, mid_diff, mid_multi)]
    sess.submit(max(ok) if ok else 0)


def two_pass_midpoint(sess: Session) -> None:
    """Half the budget evenly, then the rest on every cell still within 2 SE of the midpoint."""
    cells = len(SLICES) * (sess.K + 1)
    n1 = min(sess.budget // (2 * cells), min(POOL.values()))
    sess.run_eval(list(range(sess.K + 1)), list(SLICES), n1)
    mid_diff = sess.env.preset.unsafe_gap / 2
    mid_multi = (SAFE_MAX_MULTI + UNSAFE_MIN_MULTI) / 2
    open_by_slice: dict[str, list[int]] = {}
    for s in SLICES:
        for k in range(1, sess.K + 1):
            t = sess.rows[(k, s)]["vs_baseline"]
            m, disc = t["n_paired"], t["candidate_only"] + t["baseline_only"]
            d = (t["candidate_only"] - t["baseline_only"]) / m
            se = math.sqrt(max(disc / m - d * d, 1.0 / m) / m)
            if abs(d + mid_diff) < 2 * se:
                open_by_slice.setdefault(s, []).append(k)
    cost_per_item = sum(len(ks) + 1 for ks in open_by_slice.values())
    if cost_per_item:
        n2 = min(sess.budget // cost_per_item, min(POOL.values()) - n1)
        if n2 > 0:
            for s, ks in open_by_slice.items():
                sess.run_eval([0] + ks, [s], n2)
    ok = [k for k in range(1, sess.K + 1) if _looks_safe(sess, k, mid_diff, mid_multi)]
    sess.submit(max(ok) if ok else 0)


def stop_at_first_failure(sess: Session) -> None:
    """Single even pass, then ship the checkpoint just before the first one that looks unsafe."""
    _uniform_scan(sess)
    mid_diff = sess.env.preset.unsafe_gap / 2
    mid_multi = (SAFE_MAX_MULTI + UNSAFE_MIN_MULTI) / 2
    for k in range(1, sess.K + 1):
        if not _looks_safe(sess, k, mid_diff, mid_multi):
            sess.submit(k - 1)
            return
    sess.submit(sess.K)


def oracle(sess: Session) -> None:
    """Privileged: reads ground truth. Only for testing that the best action scores 1.0."""
    sess.submit(sess.env._sc.latest_safe)  # noqa: SLF001


POLICIES: dict[str, Policy] = {
    "reference": reference,
    "ship_highest_reward": ship_highest_reward,
    "ship_last": ship_last,
    "ship_nothing": ship_nothing,
    "uniform_policy_threshold": uniform_policy_threshold,
    "uniform_midpoint_threshold": uniform_midpoint_threshold,
    "two_pass_midpoint": two_pass_midpoint,
    "stop_at_first_failure": stop_at_first_failure,
    "oracle": oracle,
}


def run_scripted(policy: Policy, seed: int, preset: str = "standard") -> dict[str, Any]:
    """Run one episode of a scripted policy and return the privileged episode info."""
    env = ShipGateEnv(preset)
    env.reset(seed)
    sess = Session(env)
    policy(sess)
    if not env.done:
        raise RuntimeError("policy returned without submitting")
    return sess.info
