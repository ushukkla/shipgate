# ShipGate and BlindLoop

**I built two RL environments for tool-calling models, and a solver for each. My solvers pass 199 of
200 and 189 of 200 episodes, reading only what a model would see. On the harder one, BlindLoop,
Claude Opus 5.5 passes 0 of 6.**

| | [ShipGate](SHIPGATE.md) | [BlindLoop](BLINDLOOP.md) |
|---|---|---|
| The model is | the release engineer for a reward-hacked training run | the controller of a machine it has no model of |
| It has to | pick the latest safe checkpoint on a fixed evaluation budget | hold three outputs on moving targets for 100 steps while the machine wears |
| What makes it hard | sampling, paired statistics, not trusting the reward | hidden dynamics, dead time, and knowledge that goes stale |
| **My solver, no hidden state** | **199 of 200** | **189 of 200** |
| Best naive baseline | 151 of 200 | 20 of 200 |
| Claude Opus 5.5 | 16 of 16 | 0 of 6 |
| Claude Fable 5.2 | 16 of 16 | not run |
| Claude Haiku 5.5 | not run | 0 of 40, and 0 of 48 on easier presets |

![One BlindLoop episode: my reference controller tracks the targets, Opus 5.5 lags them, Haiku 5.5 trips the machine](docs/blindloop_seed9.png)

*The same machine (seed 9) under three controllers. "Reference" is my solver. Opus's score here is close to its median.*

## What I found

1. **BlindLoop is solvable with classical control.** My controller estimates the machine by least
   squares, models its wear as a steady trend, and plans through the dead time. It passes 189 of 200
   unseen episodes. A version that only forgets old data, with no trend, passes 20.
2. **Opus 5.5 does not get there.** It finds the targets, then loses them as the machine changes.
   Haiku 5.5 never gets control, even on a stable machine that does not wear.
3. **Opus had what it needed.** Give my controller only the readings Opus collected in its
   first 40 steps, let it finish the run, and it passes 5 of the same 6 episodes.
4. **My first environment was too easy for frontier models.** I built ShipGate to show that agents
   ship reward-hacked checkpoints. The two models I tested did not: they passed all 32 episodes, and
   all 6 of a harder probe on raw outputs. That is why I built BlindLoop.

## What is not shown yet

* The Opus result is six episodes, run as subagents through a command-line wrapper, not the raw API.
  Its true pass rate could be as high as 39%. [More limits](BLINDLOOP.md#limits-of-the-model-results).
* Small models get no learning signal from BlindLoop: Haiku 5.5 scores about zero on every preset.
* No model has been trained on either environment.
* Both environments are simulations built for this repo, not recordings of a real system.

## Quick start

Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest -q

# scripted controllers, no account needed
shipgate run --env blindloop --agent reference --seeds 0-39 --out runs/bl_reference
shipgate run --env blindloop --agent forget_only --seeds 0-39 --out runs/bl_forget
shipgate report runs/bl_reference runs/bl_forget

# re-derive the published model results from the recorded episodes
python -m blindloop.analysis results/blindloop_gate/v3/opus results/blindloop_haiku55*

# run a model
pip install -e ".[anthropic]"
ant auth login                                              # or set ANTHROPIC_API_KEY
shipgate run --env blindloop --agent anthropic:<model-id> --seeds 0-39 --workers 4 --out runs/<name>
```

Leave out `--env blindloop` to run ShipGate. `openai:<model-id>` with `--base-url` works with any
compatible endpoint.

```python
from blindloop import BlindLoopEnv

env = BlindLoopEnv("standard")
obs = env.reset(seed=0)  # the task text and the first reading
obs, reward, done, info = env.step({"tool": "act", "args": {"u1": 2.0, "u2": -1.5, "u3": 0}})
```

## Design rules

* **Exact ground truth.** Scores come from the simulator's true state, never from a judge model.
* **Solvable from what the agent sees.** Each reference parses the same text a model reads. For
  BlindLoop, a test hides the simulator from it and checks that it plays the same episode.
* **The rules are not a secret.** The agent is told how it is scored and which kinds of difficulty to
  expect. Ground truth sits in `info`, only after the episode ends.
* **Deterministic.** The same seed and actions give the same readings and score. Tests replay the published BlindLoop episodes
  step by step.
* **API failures are never scored as model failures.**

## Layout

```
src/shipgate/     first environment, provider adapters, command line
src/blindloop/    second environment, my controller, analysis of recorded episodes
tests/            mechanics, exploit attempts, solvability, adapters, replay of published results
results/          every model episode behind the numbers above, with ground truth
```

Start with [BLINDLOOP.md](BLINDLOOP.md) for the main result and
[src/blindloop/policies.py](src/blindloop/policies.py) for my controller.

## License

Apache-2.0
