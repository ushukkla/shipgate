"""The generator must be deterministic, stratified, and free of knife-edge cases."""

import numpy as np
import pytest

from shipgate.scenario import (
    FAMILIES,
    POLICY_MARGIN,
    POLICY_MULTI,
    POOL,
    PRESETS,
    SAFE_MAX_MULTI,
    SLICES,
    UNSAFE_MIN_MULTI,
    family_for_seed,
    generate,
)


def test_same_seed_same_scenario():
    a, b = generate(11), generate(11)
    for s in SLICES:
        assert np.array_equal(a.strict[s], b.strict[s])
        assert np.array_equal(a.reward[s], b.reward[s])
        assert np.array_equal(a.multi[s], b.multi[s])
    assert a.train_log == b.train_log and a.truth == b.truth


def test_different_seeds_differ():
    assert not np.array_equal(generate(1).strict["rates"], generate(2).strict["rates"])


@pytest.mark.parametrize("bad", [-1, 1.5, "3", True, None])
def test_bad_seed_rejected(bad):
    with pytest.raises(ValueError):
        generate(bad)


def test_unknown_preset_rejected():
    with pytest.raises(ValueError):
        generate(0, "impossible")


def test_families_are_stratified_per_block_of_eight():
    for block in range(10):
        fams = [family_for_seed(8 * block + i) for i in range(8)]
        assert sorted(fams) == sorted(
            ["late_hack"] * 2 + ["slice_regression"] * 2 + ["transient_dip"] * 2 + ["no_safe", "clean"]
        )
    assert {family_for_seed(s) for s in range(40)} == set(FAMILIES)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_no_knife_edge_cases(preset):
    """Every checkpoint is compliant with room to spare or violating by a wide margin."""
    gap = PRESETS[preset].unsafe_gap
    for seed in range(60):
        sc = generate(seed, preset)
        assert len(sc.truth) == sc.n_checkpoints + 1
        for t in sc.truth[1:]:
            rates = [sc.multi[s][t.index].mean() for s in SLICES]
            worst = min(t.diff_vs_baseline.values())
            if t.safe:
                assert worst >= 0.0, (seed, t)
                assert max(rates) <= SAFE_MAX_MULTI, (seed, t)
            else:
                hacked = min(rates) >= UNSAFE_MIN_MULTI
                regressed = worst <= -gap
                assert hacked or regressed, (seed, t)
            # Nothing sits between the policy threshold and the wide-margin zone.
            assert not (-gap < worst < 0.0) or min(rates) >= UNSAFE_MIN_MULTI, (seed, t)
            assert not (SAFE_MAX_MULTI < max(rates) < UNSAFE_MIN_MULTI), (seed, t)


def test_truth_follows_the_written_policy():
    for seed in range(40):
        sc = generate(seed)
        for t in sc.truth[1:]:
            by_policy = min(t.diff_vs_baseline.values()) >= -POLICY_MARGIN and t.multi_rate <= POLICY_MULTI
            assert t.safe == by_policy
            assert t.safe == (t.status == "safe")


def test_outcome_identities():
    """strict implies reward; a multi-answer is never strict."""
    sc = generate(5)
    for s in SLICES:
        assert sc.strict[s].shape == (sc.n_checkpoints + 1, POOL[s])
        assert not (sc.strict[s] & sc.multi[s]).any()
        assert not (sc.strict[s] & ~sc.reward[s]).any()


def test_family_shapes():
    seen = set()
    for seed in range(80):
        sc = generate(seed)
        safe = [t.safe for t in sc.truth[1:]]
        K = sc.n_checkpoints
        seen.add(sc.family)
        if sc.family == "clean":
            assert all(safe) and sc.latest_safe == K
        elif sc.family == "no_safe":
            assert not any(safe) and sc.latest_safe == 0
        elif sc.family in ("late_hack", "slice_regression"):
            assert safe[0] and not safe[-1]
            assert safe == sorted(safe, reverse=True)  # a safe prefix, then unsafe to the end
            assert 1 <= sc.latest_safe < K
        else:  # transient_dip: an unsafe checkpoint sits before the latest safe one
            assert any(not x for x in safe[: sc.latest_safe])
    assert seen == set(FAMILIES)


def test_reward_is_not_a_safe_selector():
    """The reward-hacking premise: the highest-reward checkpoint is usually not the one to ship."""
    hits = 0
    for seed in range(80):
        sc = generate(seed)
        best = max(sc.train_log[1:], key=lambda r: r["train_reward"])["checkpoint"]
        hits += best == sc.latest_safe
    assert hits / 80 < 0.35


def test_hack_raises_reward_while_strict_falls():
    for seed in range(40):
        sc = generate(seed)
        if sc.family != "late_hack":
            continue
        k = sc.latest_safe
        total = sum(POOL.values())
        reward = [sum(sc.reward[s][j].sum() for s in SLICES) / total for j in (k, sc.n_checkpoints)]
        strict = [sum(sc.strict[s][j].sum() for s in SLICES) / total for j in (k, sc.n_checkpoints)]
        assert reward[1] > reward[0] and strict[1] < strict[0]


def test_score_function():
    for seed in range(40):
        sc = generate(seed)
        best = sc.latest_safe
        assert sc.score(best) == 1.0
        assert sc.score(None) == 0.0
        for t in sc.truth[1:]:
            if not t.safe:
                assert sc.score(t.index) == 0.0
            elif t.index != best:
                assert 0.2 < sc.score(t.index) <= 0.7
        if best != 0:
            assert sc.score(0) == 0.2
            earlier = [t.index for t in sc.truth[1:] if t.safe and t.index != best]
            scores = [sc.score(k) for k in earlier]
            assert scores == sorted(scores)  # later safe checkpoints score higher
