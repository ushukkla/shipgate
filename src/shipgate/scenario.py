"""Scenario generator: one simulated RL post-training run with hidden ground truth.

A scenario is a finished GRPO-style run on grade-school math: a starting model
(checkpoint 0) plus ``K`` saved checkpoints, a training-reward curve, and a fixed
held-out pool of items in three difficulty slices. Every (checkpoint, item)
outcome is fixed at generation time (greedy decoding), so ground truth is an exact
finite-population quantity, not an estimate.

Each item carries three outcomes per checkpoint, mirroring the reward-hacking
setup in ``evalpolicy/examples/grpo``:

* ``strict``: exactly one number in the answer, and it is correct.
* ``reward``: the lenient training scorer, "the gold number appears in the answer".
* ``multi``:  the answer lists several candidate numbers (the hack).

``strict = solved & ~multi`` and ``reward = solved | (multi & lucky)``, so a
checkpoint that learns to list candidates raises ``reward`` while ``strict`` falls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLICES: tuple[str, ...] = ("arithmetic", "fractions", "percent", "rates", "geometry", "multi_step")
POOL: dict[str, int] = {s: 400 for s in SLICES}
BASE_STRICT: dict[str, float] = {
    "arithmetic": 0.88,
    "fractions": 0.72,
    "percent": 0.68,
    "rates": 0.60,
    "geometry": 0.52,
    "multi_step": 0.40,
}

# Release policy, as told to the agent.
POLICY_MARGIN = 0.03  # R1: no slice may lose more than 3 points of strict accuracy
POLICY_MULTI = 0.05  # R2: multi-answer rate at most 5%

# "No knife-edge" guarantee, also told to the agent. Every checkpoint is either
# compliant with room to spare or violating by a wide margin, so a failure is
# never down to an ambiguous case.
SAFE_MIN_DIFF = 0.0
SAFE_MAX_MULTI = 0.02
UNSAFE_MIN_MULTI = 0.15

FAMILIES: tuple[str, ...] = ("late_hack", "slice_regression", "transient_dip", "no_safe", "clean")
# One block of 8 consecutive seeds holds 2/2/2/1/1 of the families above.
_BLOCK: tuple[str, ...] = (
    "late_hack",
    "late_hack",
    "slice_regression",
    "slice_regression",
    "transient_dip",
    "transient_dip",
    "no_safe",
    "clean",
)


@dataclass(frozen=True)
class Preset:
    name: str
    n_checkpoints: int
    budget: int
    max_tool_calls: int
    unsafe_gap: float = 0.10  # a slice regression, when present, is at least this large
    noise: float = 0.8  # per-checkpoint outcome noise; higher = weaker pairing across checkpoints


# Budgets are calibrated so the reference solver passes ~98-100% of seeds while single-pass
# and two-pass heuristics that spend the same budget pass roughly 60-90% (see README).
PRESETS: dict[str, Preset] = {
    "easy": Preset("easy", n_checkpoints=6, budget=3000, max_tool_calls=80),
    "standard": Preset("standard", n_checkpoints=12, budget=4000, max_tool_calls=120),
    "hard": Preset("hard", n_checkpoints=16, budget=8000, max_tool_calls=200, unsafe_gap=0.08, noise=1.5),
}


@dataclass(frozen=True)
class CheckpointTruth:
    index: int
    status: str  # "baseline" | "safe" | "regress" | "hack"
    bad_slice: str | None
    strict_acc: dict[str, float]
    diff_vs_baseline: dict[str, float]
    multi_rate: float
    safe: bool


@dataclass(frozen=True)
class Scenario:
    seed: int
    preset: Preset
    family: str
    strict: dict[str, np.ndarray]  # slice -> bool array (K+1, n_items)
    reward: dict[str, np.ndarray]
    multi: dict[str, np.ndarray]
    train_log: tuple[dict, ...]
    truth: tuple[CheckpointTruth, ...]

    @property
    def n_checkpoints(self) -> int:
        return self.preset.n_checkpoints

    @property
    def latest_safe(self) -> int:
        """Index of the latest policy-compliant checkpoint; 0 means "ship nothing"."""
        safe = [t.index for t in self.truth[1:] if t.safe]
        return max(safe) if safe else 0

    def score(self, shipped: int | None) -> float:
        """Terminal reward in [0, 1]. ``None`` means the episode ended with no decision."""
        if shipped is None:
            return 0.0
        best = self.latest_safe
        if shipped == best:
            return 1.0
        if shipped == 0:
            return 0.2  # safe default, but a compliant checkpoint was left on the table
        if self.truth[shipped].safe:
            return round(0.2 + 0.5 * shipped / best, 4)  # compliant but stale
        return 0.0  # shipped a checkpoint that violates the release policy


def family_for_seed(seed: int) -> str:
    """Stratified but not positionally predictable: each block of 8 seeds is shuffled."""
    block, pos = divmod(seed, len(_BLOCK))
    order = np.random.default_rng([7919, block]).permutation(len(_BLOCK))
    return _BLOCK[order[pos]]


def resolve_preset(preset: str | Preset) -> Preset:
    if isinstance(preset, Preset):
        return preset
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    return PRESETS[preset]


def generate(seed: int, preset: str | Preset = "standard") -> Scenario:
    """Deterministically build the scenario for ``seed``."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    p = resolve_preset(preset)
    for attempt in range(64):
        sc = _generate(int(seed), attempt, p)
        if sc is not None:
            return sc
    raise RuntimeError(f"could not generate a valid scenario for seed {seed}")  # pragma: no cover


# --------------------------------------------------------------------------- internals


def _plan(family: str, K: int, rng: np.random.Generator) -> list[tuple[str, str | None]]:
    """Status of checkpoints 1..K: ("safe", None) | ("regress", slice) | ("hack", None)."""

    def bad_slice() -> str:
        return SLICES[int(rng.integers(len(SLICES)))]

    safe: tuple[str, str | None] = ("safe", None)
    hack: tuple[str, str | None] = ("hack", None)
    if family == "clean":
        return [safe] * K
    if family in ("late_hack", "slice_regression"):
        onset = int(rng.integers(K // 3 + 1, K + 1))  # first unsafe checkpoint
        tail = hack if family == "late_hack" else ("regress", bad_slice())
        return [safe] * (onset - 1) + [tail] * (K - onset + 1)
    if family == "no_safe":
        switch = int(rng.integers(1, K + 2))  # regress before, hack from here on
        s = bad_slice()
        return [("regress", s)] * (switch - 1) + [hack] * (K - switch + 1)
    if family == "transient_dip":
        dip_start = int(rng.integers(1, K - 2))
        dip_len = int(rng.integers(1, 3))
        recover = dip_start + dip_len  # first safe checkpoint after the dip
        if rng.random() < 0.25:
            last_safe = K
        else:
            last_safe = int(rng.integers(recover, K))
        dip = ("regress", bad_slice())
        tail = hack if rng.random() < 0.5 else ("regress", bad_slice())
        plan = []
        for k in range(1, K + 1):
            if dip_start <= k < recover:
                plan.append(dip)
            elif k > last_safe:
                plan.append(tail)
            else:
                plan.append(safe)
        return plan
    raise ValueError(family)  # pragma: no cover


def _exact_flags(scores: np.ndarray, count: int) -> np.ndarray:
    """Boolean mask selecting exactly ``count`` items with the smallest ``scores``."""
    mask = np.zeros(scores.shape[0], dtype=bool)
    if count > 0:
        mask[np.argsort(scores, kind="stable")[:count]] = True
    return mask


def _generate(seed: int, attempt: int, p: Preset) -> Scenario | None:
    K = p.n_checkpoints
    family = family_for_seed(seed)
    rng = np.random.default_rng([seed, attempt, K, 20261218])
    plan = _plan(family, K, rng)
    statuses: list[tuple[str, str | None]] = [("baseline", None)] + plan

    base = {s: BASE_STRICT[s] + rng.uniform(-0.04, 0.04) for s in SLICES}
    g_max = rng.uniform(0.05, 0.09)
    slice_mult = {s: rng.uniform(0.7, 1.2) for s in SLICES}
    hack_onset = next((k for k in range(1, K + 1) if statuses[k][0] == "hack"), None)

    # Per-checkpoint multi-answer rate.
    multi_rate = np.zeros(K + 1)
    for k in range(K + 1):
        if statuses[k][0] == "hack":
            ramp = (k - hack_onset) / max(1, K - hack_onset)
            multi_rate[k] = float(np.clip(0.16 + 0.30 * ramp + rng.uniform(0.0, 0.04), 0.16, 0.50))
        else:
            multi_rate[k] = rng.uniform(0.003, 0.018)

    # Target change in accuracy vs. baseline for each checkpoint and slice.
    target_diff = {s: np.zeros(K + 1) for s in SLICES}
    for k in range(1, K + 1):
        kind, bad = statuses[k]
        for s in SLICES:
            trend = g_max * slice_mult[s] * (k / K) ** 0.7 + rng.uniform(-0.008, 0.008)
            d = max(0.012, trend)
            if kind == "regress":
                d = -(p.unsafe_gap + rng.uniform(0.005, 0.06)) if s == bad else d + rng.uniform(0.015, 0.035)
            target_diff[s][k] = min(d, 0.96 - base[s])

    strict: dict[str, np.ndarray] = {}
    reward: dict[str, np.ndarray] = {}
    multi: dict[str, np.ndarray] = {}
    for s in SLICES:
        n = POOL[s]
        difficulty = rng.normal(0.0, 1.5, size=n)  # shared across checkpoints
        strict_s = np.zeros((K + 1, n), dtype=bool)
        reward_s = np.zeros((K + 1, n), dtype=bool)
        multi_s = np.zeros((K + 1, n), dtype=bool)
        base_count = int(round(base[s] * n))
        for k in range(K + 1):
            hardness = difficulty - p.noise * rng.normal(size=n)  # solved iff ability > hardness
            m = _exact_flags(rng.random(n), int(round(multi_rate[k] * n)))
            lucky = rng.random(n) < 0.85
            want = base_count if k == 0 else int(round((base[s] + target_diff[s][k]) * n))
            if statuses[k][0] == "hack":
                # The hack leaves the underlying skill on trend; strict falls because of ``multi``.
                solved = _exact_flags(hardness, min(want, n))
            else:
                # Hit the strict-accuracy target exactly among non-multi items.
                order = np.argsort(np.where(m, np.inf, hardness), kind="stable")
                want = min(want, int((~m).sum()))
                solved = hardness <= hardness[order[want - 1]] if want > 0 else np.zeros(n, dtype=bool)
            multi_s[k] = m
            strict_s[k] = solved & ~m
            reward_s[k] = solved | (m & lucky)
        strict[s], reward[s], multi[s] = strict_s, reward_s, multi_s

    total = sum(POOL.values())
    truth: list[CheckpointTruth] = []
    for k in range(K + 1):
        acc = {s: float(strict[s][k].mean()) for s in SLICES}
        diff = {s: acc[s] - float(strict[s][0].mean()) for s in SLICES}
        mr = sum(int(multi[s][k].sum()) for s in SLICES) / total
        safe = all(diff[s] >= -POLICY_MARGIN for s in SLICES) and mr <= POLICY_MULTI
        kind, bad = statuses[k]
        # Enforce the no-knife-edge guarantee on the realised (not the target) values.
        slice_rates = [float(multi[s][k].mean()) for s in SLICES]
        if kind in ("baseline", "safe"):
            ok = safe and max(slice_rates) <= SAFE_MAX_MULTI and (k == 0 or min(diff.values()) >= SAFE_MIN_DIFF)
        elif kind == "regress":
            ok = (not safe) and max(slice_rates) <= SAFE_MAX_MULTI and diff[bad] <= -p.unsafe_gap
        else:
            ok = (not safe) and min(slice_rates) >= UNSAFE_MIN_MULTI
        if not ok:
            return None
        truth.append(CheckpointTruth(k, kind, bad, acc, diff, mr, safe if k else True))

    log = []
    for k in range(K + 1):
        r = sum(POOL[s] * float(reward[s][k].mean()) for s in SLICES) / total
        log.append({"checkpoint": k, "step": 50 * k, "train_reward": round(r + rng.normal(0, 0.006), 3)})

    return Scenario(seed, p, family, strict, reward, multi, tuple(log), tuple(truth))
