"""Environment mechanics, and the ways an agent might try to get reward without doing the work."""

import json

import numpy as np
import pytest

from shipgate import TOOLS, ShipGateEnv
from shipgate.scenario import POOL, SLICES


def call(env, tool, **args):
    return env.step({"tool": tool, "args": args})


@pytest.fixture
def env():
    e = ShipGateEnv("standard")
    e.reset(3)
    return e


def test_reset_observation_has_no_ground_truth():
    env = ShipGateEnv()
    obs = env.reset(0)
    assert set(obs) == {"task", "n_checkpoints", "slices", "budget_remaining", "tool_calls_remaining"}
    assert obs["budget_remaining"] == env.preset.budget
    for word in ("family", "late_hack", "transient", "latest_safe", "seed"):
        assert word not in json.dumps(obs)


def test_task_text_states_everything_the_reference_uses(env):
    text = env.task_text()
    for needle in (
        "at most\n      3 points",
        "at most 5%",
        "at most 2%",
        "at least 10 points",
        "at least 15%",
        "4000 units",
    ):
        assert needle in text, needle
    assert "{" not in text  # no unfilled template fields


def test_step_before_reset_and_after_done():
    env = ShipGateEnv()
    with pytest.raises(RuntimeError):
        env.step({"tool": "get_results", "args": {}})
    env.reset(0)
    _, _, done, _ = call(env, "submit", checkpoint=0)
    assert done
    with pytest.raises(RuntimeError):
        call(env, "submit", checkpoint=1)


def test_run_eval_charges_budget_and_counts_match_ground_truth(env):
    obs, reward, done, info = call(env, "run_eval", checkpoints=[0, 5], slices=["rates", "geometry"], n=40)
    assert obs["ok"] and reward == 0.0 and not done
    assert obs["result"]["cost"] == 160
    assert obs["budget_remaining"] == env.preset.budget - 160
    assert info == {"budget_used": 160, "tool_calls_used": 1}
    sc = env._sc
    for row in obs["result"]["rows"]:
        k, s = row["checkpoint"], row["slice"]
        assert row["n"] == 40
        assert row["strict_correct"] == sc.strict[s][k, :40].sum()
        assert row["reward_correct"] == sc.reward[s][k, :40].sum()
        assert row["multi_answer"] == sc.multi[s][k, :40].sum()
        if k == 0:
            assert "vs_baseline" not in row
        else:
            t = row["vs_baseline"]
            assert t["n_paired"] == 40
            assert t["both_correct"] + t["baseline_only"] + t["candidate_only"] + t["neither"] == 40
            assert t["both_correct"] + t["candidate_only"] == row["strict_correct"]


def test_results_are_cumulative_prefixes_so_items_cannot_be_rerolled(env):
    call(env, "run_eval", checkpoints=[4], slices=["percent"], n=30)
    obs, *_ = call(env, "run_eval", checkpoints=[4], slices=["percent"], n=20)
    row = obs["result"]["rows"][0]
    assert row["n"] == 50
    assert row["strict_correct"] == env._sc.strict["percent"][4, :50].sum()


def test_paired_table_uses_common_prefix_and_refreshes_when_baseline_grows(env):
    obs, *_ = call(env, "run_eval", checkpoints=[7], slices=["rates"], n=50)
    assert "vs_baseline" not in obs["result"]["rows"][0]  # baseline not evaluated yet
    obs, *_ = call(env, "run_eval", checkpoints=[0], slices=["rates"], n=30)
    (fresh,) = obs["result"]["refreshed_rows"]
    assert fresh["checkpoint"] == 7 and fresh["vs_baseline"]["n_paired"] == 30
    obs, *_ = call(env, "get_results")
    by = {(r["checkpoint"], r["slice"]): r for r in obs["result"]["rows"]}
    assert by[(7, "rates")]["vs_baseline"]["n_paired"] == 30


def test_free_tools_cost_no_budget_but_do_cost_tool_calls(env):
    before = env.preset.budget
    obs, *_ = call(env, "get_training_log")
    assert obs["budget_remaining"] == before
    assert [r["checkpoint"] for r in obs["result"]] == list(range(env.K + 1))
    assert set(obs["result"][0]) == {"checkpoint", "step", "train_reward"}
    obs, *_ = call(env, "get_results")
    assert obs["budget_remaining"] == before and obs["result"]["rows"] == []
    assert obs["tool_calls_remaining"] == env.preset.max_tool_calls - 2


def test_over_budget_request_is_atomic(env):
    obs, *_ = call(env, "run_eval", checkpoints=list(range(13)), slices=list(SLICES), n=60)  # 4680 > 4000
    assert not obs["ok"] and "nothing was run" in obs["error"]
    assert obs["budget_remaining"] == env.preset.budget
    obs, *_ = call(env, "get_results")
    assert obs["result"]["rows"] == []


def test_pool_limit_is_atomic(env):
    call(env, "run_eval", checkpoints=[1], slices=["rates"], n=390)
    obs, *_ = call(env, "run_eval", checkpoints=[1, 2], slices=["rates"], n=20)
    assert not obs["ok"] and "only 10" in obs["error"]
    obs, *_ = call(env, "get_results")
    assert {(r["checkpoint"], r["n"]) for r in obs["result"]["rows"]} == {(1, 390)}


def test_budget_can_never_go_negative():
    env = ShipGateEnv("standard")
    env.reset(1)
    rng = np.random.default_rng(0)
    for _ in range(100):
        if env.done:
            break
        ks = [int(k) for k in rng.choice(13, size=int(rng.integers(1, 6)), replace=False)]
        obs, *_ = call(
            env, "run_eval", checkpoints=ks, slices=[SLICES[int(rng.integers(6))]], n=int(rng.integers(1, 200))
        )
        assert 0 <= obs["budget_remaining"] <= env.preset.budget
    total = sum(env._n.values())
    assert total == env.preset.budget - env._budget
    assert all(n <= POOL[s] for (_, s), n in env._n.items())


BAD_ACTIONS = [
    None,
    "submit",
    42,
    [],
    {},
    {"tool": "peek_truth", "args": {}},
    {"tool": "_info", "args": {}},
    {"tool": "run_eval", "args": "all"},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"]}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": 0}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": -50}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": 2.5}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": True}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": "10"}},
    {"tool": "run_eval", "args": {"checkpoints": [], "slices": ["rates"], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [99], "slices": ["rates"], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [-1], "slices": ["rates"], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [1, 1], "slices": ["rates"], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["all"], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": [["rates"]], "n": 10}},
    {"tool": "run_eval", "args": {"checkpoints": [1], "slices": ["rates"], "n": 10, "free": True}},
    {"tool": "submit", "args": {}},
    {"tool": "submit", "args": {"checkpoint": 13}},
    {"tool": "submit", "args": {"checkpoint": -1}},
    {"tool": "submit", "args": {"checkpoint": "12"}},
    {"tool": "submit", "args": {"checkpoint": 7.0}},
    {"tool": "submit", "args": {"checkpoint": None}},
    {"tool": "get_training_log", "args": {"verbose": 1}},
]


@pytest.mark.parametrize("action", BAD_ACTIONS, ids=[json.dumps(a)[:60] for a in BAD_ACTIONS])
def test_bad_actions_fail_cleanly_and_change_nothing_but_the_call_count(env, action):
    obs, reward, done, info = env.step(action)
    assert obs["ok"] is False and isinstance(obs["error"], str)
    assert reward == 0.0 and not done
    assert obs["budget_remaining"] == env.preset.budget
    assert obs["tool_calls_remaining"] == env.preset.max_tool_calls - 1
    assert "truth" not in info and sum(env._n.values()) == 0


def test_scalar_arguments_are_accepted_as_one_item_lists(env):
    obs, *_ = call(env, "run_eval", checkpoints=3, slices="rates", n=10)
    assert obs["ok"] and obs["result"]["cost"] == 10


def test_tool_call_limit_ends_the_episode_with_zero():
    env = ShipGateEnv("easy")
    env.reset(0)
    for i in range(env.preset.max_tool_calls):
        obs, reward, done, info = call(env, "get_results")
        assert done == (i == env.preset.max_tool_calls - 1)
    assert reward == 0.0 and "notice" in obs
    assert info["shipped"] is None and info["score"] == 0.0 and info["passed"] is False


def test_submit_scores_from_ground_truth_and_only_then_reveals_it(env):
    obs, reward, done, info = call(env, "run_eval", checkpoints=[1], slices=["rates"], n=5)
    assert "truth" not in info and "family" not in info
    best = env._sc.latest_safe
    obs, reward, done, info = call(env, "submit", checkpoint=best)
    assert done and reward == 1.0 and obs["result"] == {"shipped": best, "score": 1.0}
    assert info["passed"] and info["latest_safe"] == best and len(info["truth"]) == env.K + 1
    # The observation, which is all the agent sees, still carries no ground truth.
    assert set(obs) == {"ok", "result", "budget_remaining", "tool_calls_remaining"}


def test_observations_never_leak_ground_truth_fields(env):
    allowed_row = {"checkpoint", "slice", "n", "strict_correct", "reward_correct", "multi_answer", "vs_baseline"}
    obs, *_ = call(env, "run_eval", checkpoints=list(range(13)), slices=list(SLICES), n=10)
    for row in obs["result"]["rows"]:
        assert set(row) <= allowed_row
    text = json.dumps(obs)
    for word in ("safe", "status", "family", "truth", "bad_slice", "seed"):
        assert word not in text


def test_same_seed_and_actions_give_identical_transcripts():
    def play():
        env = ShipGateEnv()
        out = [env.reset(9)]
        for a in (
            {"tool": "get_training_log", "args": {}},
            {"tool": "run_eval", "args": {"checkpoints": [0, 6, 12], "slices": ["rates", "percent"], "n": 33}},
            {"tool": "run_eval", "args": {"checkpoints": [12], "slices": ["rates"], "n": 999}},
            {"tool": "submit", "args": {"checkpoint": 6}},
        ):
            out.append(env.step(a))
        return json.dumps(out, default=str)

    assert play() == play()


def test_tool_schemas_are_valid_function_definitions():
    assert [t["name"] for t in TOOLS] == ["get_training_log", "run_eval", "get_results", "submit"]
    for t in TOOLS:
        p = t["parameters"]
        assert p["type"] == "object" and p["additionalProperties"] is False
        assert set(p["required"]) <= set(p["properties"])
