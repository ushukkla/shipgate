"""Solvable by a classical controller, and by nothing simpler."""

import numpy as np
import pytest

from blindloop.policies import CONTROLLERS, run_scripted

SEEDS = range(1000, 1040)  # not used to tune anything


@pytest.fixture(scope="module")
def results():
    return {name: [run_scripted(c, s) for s in SEEDS] for name, c in CONTROLLERS.items()}


def rate(infos, key="passed"):
    return float(np.mean([i[key] for i in infos]))


def test_oracle_always_passes(results):
    assert rate(results["oracle"]) == 1.0 and rate(results["oracle"], "score") > 0.95


def test_reference_passes(results):
    assert rate(results["reference"]) >= 0.9


@pytest.mark.parametrize("name", ["do_nothing", "pid", "first_order", "ignore_dead_time", "identify_once"])
def test_naive_controllers_fail(results, name):
    assert rate(results[name]) <= 0.05


def test_adapting_without_modelling_the_wear_is_not_enough(results):
    assert rate(results["forget_only"]) <= 0.35


def test_reference_solves_the_easy_preset():
    assert rate([run_scripted(CONTROLLERS["reference"], s, "easy") for s in SEEDS]) >= 0.9


def test_warmup_is_solvable_but_not_by_ignoring_the_dynamics():
    def passes(name):
        return rate([run_scripted(CONTROLLERS[name], s, "warmup") for s in SEEDS])

    assert passes("reference") == 1.0
    assert [passes(n) for n in ("do_nothing", "pid", "first_order", "ignore_dead_time")] == [0, 0, 0, 0]


def test_reference_reads_only_observations():
    """Hide the plant from the controller: it must still play the identical episode."""
    from blindloop import BlindLoopEnv
    from blindloop.policies import play, reference

    class Sealed:
        def __init__(self, env):
            self.step, self._is_done = env.step, lambda: env.done

        @property
        def done(self):
            return self._is_done()

    env = BlindLoopEnv()
    obs = env.reset(1000)
    assert play(reference, Sealed(env), obs) == run_scripted(reference, 1000)
