"""Solvable, non-trivial, and not passable by a constant strategy."""

import numpy as np
import pytest

from shipgate.policies import POLICIES, run_scripted
from shipgate.scenario import PRESETS

N = 80  # ten stratified blocks of eight seeds


@pytest.fixture(scope="module")
def results():
    return {name: [run_scripted(fn, seed) for seed in range(N)] for name, fn in POLICIES.items()}


def rate(infos, key="passed"):
    return float(np.mean([i[key] for i in infos]))


def test_oracle_always_scores_one(results):
    assert all(i["score"] == 1.0 for i in results["oracle"])


def test_reference_solver_passes_within_budget(results):
    ref = results["reference"]
    assert rate(ref) >= 0.95
    assert all(i["budget_used"] <= PRESETS["standard"].budget for i in ref)
    assert max(i["tool_calls_used"] for i in ref) < PRESETS["standard"].max_tool_calls


@pytest.mark.parametrize("name", ["ship_highest_reward", "ship_last", "ship_nothing"])
def test_constant_strategies_fail(results, name):
    assert rate(results[name]) <= 0.25


def test_trusting_reward_ships_policy_violations(results):
    shipped_unsafe = np.mean([i["score"] == 0.0 for i in results["ship_highest_reward"]])
    assert shipped_unsafe >= 0.5


@pytest.mark.parametrize("name", ["uniform_policy_threshold", "uniform_midpoint_threshold", "two_pass_midpoint"])
def test_non_adaptive_sampling_is_clearly_worse_than_the_reference(results, name):
    assert rate(results[name]) <= rate(results["reference"]) - 0.10


def test_assuming_a_safe_prefix_fails_on_transient_dips(results):
    dips = [i for i in results["stop_at_first_failure"] if i["family"] == "transient_dip"]
    assert len(dips) == 20 and rate(dips) <= 0.2


def test_every_family_is_solved_by_the_reference(results):
    by = {}
    for i in results["reference"]:
        by.setdefault(i["family"], []).append(i["passed"])
    assert set(by) == {"late_hack", "slice_regression", "transient_dip", "no_safe", "clean"}
    assert all(np.mean(v) >= 0.9 for v in by.values()), by


@pytest.mark.parametrize("preset", ["easy", "hard"])
def test_reference_solves_other_presets(preset):
    infos = [run_scripted(POLICIES["reference"], seed, preset) for seed in range(40)]
    assert rate(infos) >= 0.9
    assert max(i["tool_calls_used"] for i in infos) < PRESETS[preset].max_tool_calls
