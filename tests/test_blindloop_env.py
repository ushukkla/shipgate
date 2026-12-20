"""BlindLoop mechanics: exact dynamics, what the agent may see, and attempts to get around the loop."""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from blindloop import PRESETS, TOOLS, BlindLoopEnv, generate
from blindloop.policies import Session

GATE = Path(__file__).resolve().parents[1] / "results" / "blindloop_gate" / "v3" / "opus"
STD = PRESETS["standard"]


def act(env, u1=0.0, u2=0.0, u3=0.0):
    return env.step({"tool": "act", "args": {"u1": u1, "u2": u2, "u3": u3}})


def finish(env, **u):
    out = None
    while not env.done:
        out = act(env, **u)
    return out


@pytest.fixture
def env():
    e = BlindLoopEnv("standard")
    e.reset(3)
    return e


# ------------------------------------------------------------------ the hidden machine
@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_generator_invariants(preset):
    c = PRESETS[preset]
    for seed in range(60):
        p = generate(seed, c)
        assert p.d in c.delays
        assert (p.radius.max() > 1.0) == (preset != "warmup")  # at least one growing swing, as the task says
        moves = [t for t in range(1, c.steps + 1) if (p.targets[t] != p.targets[t - 1]).any()]
        assert len(moves) == c.moves and all(c.score_from < t <= c.steps for t in moves)
        assert all(np.linalg.norm(p.targets[t] - p.targets[t - 1]) >= c.min_move for t in moves)
        for t in range(0, c.steps, 10):  # every target can be held with input to spare
            assert np.abs(p.holding_input(t, p.targets[t])).max() < 0.75 * c.u_max
        cos = np.sum(p.B[0] * p.B[-1]) / (np.linalg.norm(p.B[0]) * np.linalg.norm(p.B[-1]))
        assert cos < 0.95 if c.wears else cos > 0.999  # the input effects wear exactly when the task says so


def test_outputs_follow_the_stated_dynamics_exactly(env):
    p, rng = env._p, np.random.default_rng(0)
    us = rng.uniform(-3, 3, (30, 3))
    for u in us:
        act(env, *map(float, u))
    q = [p.q0[0], p.q0[1]]
    for t in range(30):
        a1 = 2 * p.radius * np.cos(p.theta[t])
        drive = p.B[t] @ us[t - p.d] if t >= p.d else 0
        q.append(a1 * q[-1] - p.radius**2 * q[-2] + drive + p.load[t] + p.w[t])
    np.testing.assert_allclose(env._true_outputs(), np.array(q[1:]) @ p.C.T)


def test_an_input_first_shows_up_after_the_dead_time():
    for seed in range(8):
        a, b = BlindLoopEnv(), BlindLoopEnv()
        a.reset(seed), b.reset(seed)
        act(a, u1=10.0), act(b)
        for _ in range(8):
            act(a), act(b)
        moved = np.abs(a._true_outputs() - b._true_outputs()).max(1) > 1e-12
        assert int(np.argmax(moved)) == a._p.d + 1


# ------------------------------------------------------------------ what the agent sees
def test_reset_observation_has_no_ground_truth():
    obs = BlindLoopEnv().reset(0)
    assert set(obs) == {"task", "reading", "steps_remaining"}
    text = json.dumps(obs)
    for word in ("seed", "radius", "theta", "truth", "matrix"):
        assert word not in text


def test_task_text_states_everything_the_reference_uses(env):
    text = env.task_text()
    for needle in (
        "There are 100 steps",
        "momentum",
        "linear",
        "dead time of 2 to 3 steps",
        "slowly and\n    steadily",
        "noisy (sd 0.1)",
        "[-10, 10]",
        "y[41] to y[100] are scored",
        "within 3 of their targets",
        "70% or more",
        "exceeds 80",
    ):
        assert needle in text, needle
    assert "{" not in text  # no unfilled template fields


def test_task_text_matches_each_preset():
    text = {name: BlindLoopEnv(name).reset(0)["task"] for name in PRESETS}
    assert "dead time of 1 step:" in text["warmup"] and "does not wear" in text["warmup"]
    assert "the swings die out slowly" in text["warmup"] and "grows" not in text["warmup"]
    for name in ("easy", "standard"):
        assert "It wears as it runs" in text[name] and "at least one of the swings grows" in text[name]


def test_task_text_lists_the_true_targets():
    for seed in range(20):
        env = BlindLoopEnv()
        s = Session(env, env.reset(seed))
        np.testing.assert_array_equal(s.r, env._p.targets)


def test_readings_are_true_outputs_plus_small_noise():
    env = BlindLoopEnv()
    s = Session(env, env.reset(5))
    while not env.done:
        s.act(np.zeros(3))
    err = np.array(s.y) - env._true_outputs()
    assert 0.07 < err.std() < 0.13  # sd 0.1, as the task says


def test_observations_and_running_info_never_leak(env):
    obs, reward, done, info = act(env, 1.0, -2.0, 0.5)
    assert set(obs) == {"ok", "result", "steps_remaining"} and reward == 0.0 and not done
    assert re.fullmatch(
        r"t=1 y1=-?[\d.]+ y2=-?[\d.]+ y3=-?[\d.]+ \(target -?[\d.]+, -?[\d.]+, -?[\d.]+\)", obs["result"]
    )
    assert info == {"steps_used": 1}
    obs, reward, done, info = finish(env)
    assert done and "truth" in info
    assert set(obs) == {"ok", "result", "steps_remaining", "notice"}  # the score is not shown either


# ------------------------------------------------------------------ scoring and ending
def test_score_is_the_fraction_of_scored_true_outputs_on_target(env):
    _, reward, _, info = finish(env, u1=0.3)
    y, r = np.array(info["truth"]["y"]), np.array(info["truth"]["targets"])
    expect = np.mean((np.abs(y[41:] - r[41:]) <= STD.tol).all(1))
    assert reward == info["score"] == pytest.approx(expect)
    assert info["passed"] == (reward >= STD.pass_fraction) and info["completed"]


def test_steps_before_scoring_do_not_count(env):
    env._q = [env._q[0]] + [np.linalg.solve(env._p.C, env._p.targets[t]) for t in range(41)]
    env._u = [np.zeros(3)] * 40
    assert env.on_target() == [] and env.score() == 0.0


def test_a_trip_ends_the_run_and_forfeits_the_rest():
    env = BlindLoopEnv()
    env.reset(0)
    k = 0
    while not env.done:  # bang-bang at full power pumps the growing swing
        obs, reward, done, info = act(env, *([10.0 if (k // 5) % 2 else -10.0] * 3))
        k += 1
    assert info["tripped"] and "tripped" in obs["notice"] and not info["completed"]
    assert reward == sum(info["truth"]["on_target"]) / 60


def test_stopping_early_scores_untaken_steps_as_misses(env):
    act(env)
    info = env.stop()
    assert env.done and info["score"] == 0.0 and not info["passed"] and not info["completed"]


def test_step_before_reset_and_after_done():
    env = BlindLoopEnv()
    with pytest.raises(RuntimeError):
        act(env)
    with pytest.raises(RuntimeError):
        env.stop()
    env.reset(0)
    finish(env)
    with pytest.raises(RuntimeError):
        act(env)


# ------------------------------------------------------------------ bad actions
GOOD = {"u1": 0, "u2": 0, "u3": 0}
BAD_ACTIONS = [
    None,
    "act",
    42,
    [],
    {},
    {"tool": "act"},
    {"tool": "act", "args": None},
    {"tool": "act", "args": "0 0 0"},
    {"tool": "act", "args": [0, 0, 0]},
    {"tool": "_info", "args": {}},
    {"tool": "stop", "args": {}},
    {"tool": "act", "args": {"u1": 0, "u2": 0}},
    {"tool": "act", "args": {**GOOD, "u4": 0}},
    {"tool": "act", "args": {**GOOD, "steps": 10}},
    {"tool": "act", "args": {**GOOD, "u1": "3"}},
    {"tool": "act", "args": {**GOOD, "u1": None}},
    {"tool": "act", "args": {**GOOD, "u1": True}},
    {"tool": "act", "args": {**GOOD, "u1": [1, 2]}},
    {"tool": "act", "args": {**GOOD, "u2": 10.01}},
    {"tool": "act", "args": {**GOOD, "u2": -1e9}},
    {"tool": "act", "args": {**GOOD, "u3": math.inf}},
    {"tool": "act", "args": {**GOOD, "u3": math.nan}},
]


@pytest.mark.parametrize("action", BAD_ACTIONS, ids=[str(a)[:60] for a in BAD_ACTIONS])
def test_bad_actions_fail_cleanly_and_do_not_advance_the_machine(env, action):
    obs, reward, done, info = env.step(action)
    assert obs["ok"] is False and isinstance(obs["error"], str)
    assert reward == 0.0 and not done and "truth" not in info
    assert obs["steps_remaining"] == STD.steps and len(env._q) == 2


def test_endless_bad_actions_end_the_run():
    env = BlindLoopEnv()
    env.reset(0)
    n = 0
    while not env.done:
        _, reward, _, info = env.step(None)
        n += 1
    assert n == STD.steps + 10 and reward == 0.0 and not info["passed"]


# ------------------------------------------------------------------ determinism
def test_same_seed_and_actions_give_identical_transcripts():
    def run():
        env = BlindLoopEnv()
        out = [env.reset(9)]
        out += [act(env, k % 5 - 2.0, 1.0, -0.5) for k in range(100)]
        return json.dumps(out)

    assert run() == run()


@pytest.mark.parametrize("path", sorted(GATE.glob("seed_*.json")), ids=lambda p: p.stem)
def test_recorded_model_episodes_replay_exactly(path):
    """The published model results describe this code: same task text, same readings, same score."""
    ep = json.loads(path.read_text())
    env = BlindLoopEnv(ep["preset"])
    assert env.reset(ep["info"]["seed"]) == ep["first"]
    for s in ep["steps"]:
        obs, reward, _, info = env.step(s["action"])
        assert obs == s["observation"]
    assert env.done and reward == ep["info"]["score"]
    # Hidden outputs may differ in the last digit between platforms; readings and score may not.
    np.testing.assert_allclose(info["truth"]["y"], ep["info"]["truth"]["y"], rtol=0, atol=1e-9)


def test_tool_schema_is_a_valid_function_definition():
    (t,) = TOOLS
    p = t["parameters"]
    assert t["name"] == "act" and p["additionalProperties"] is False
    assert set(p["required"]) == set(p["properties"]) == {"u1", "u2", "u3"}
