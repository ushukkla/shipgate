# BlindLoop

**The model is the controller of a machine whose dynamics are hidden and slowly changing.**

[ShipGate](SHIPGATE.md) showed that frontier models solve tasks that come down to careful reading, counting
and sampling. BlindLoop asks for something else: act on a machine, work out how it behaves
from noisy readings, and keep that picture up to date for 100 steps while it wears.

I built a classical controller that solves it: 189 of 200 unseen episodes, from the same text a
model reads. Claude Opus 5.5 passes 0 of 6.

```
 reset(seed) ──▶ task text + first reading
 act(u1, u2, u3) ──▶ one step, one new reading of y1, y2, y3        (x 100)
 end ──▶ reward = share of steps 41-100 with all true outputs within 3 of target
```

## Quick start

```bash
shipgate run --env blindloop --agent reference --seeds 0-39 --out runs/bl_reference
ant auth login                                              # or set ANTHROPIC_API_KEY
shipgate run --env blindloop --agent anthropic:<model-id> --seeds 0-39 --workers 4 --out runs/<name>
shipgate report runs/bl_reference runs/<name>
```

The runner, resume behaviour, transcripts and provider adapters are ShipGate's. One
difference: only the first `act` in a model turn runs, because each reading has to be seen
before the next input is chosen. Long reasoning may need a larger `--max-tokens`.

## The task

Three inputs drive three outputs through three coupled oscillating modes.

| Property | What the agent is told | What is hidden |
|---|---|---|
| Momentum | Outputs are positions; speeds are not measured | Mode frequencies and growth, the mixing matrix |
| Instability | At least one swing grows if left alone | Which one, and how fast |
| Dead time | 2 to 3 steps | The exact value |
| Wear | Input effects, rhythms and load change slowly and steadily | Direction and size |
| Noise | Sizes of the disturbance and the reading noise | The true outputs |
| Targets | All of them in advance, with four changes while scoring | - |

The text gives no equations. An episode **passes** at a score of 0.70. If an output exceeds
80 the machine trips and the remaining steps count as misses. Ground truth is exact: the
score uses the simulator's noise-free outputs, never the readings.

## Results: scripted controllers

`standard`, seeds 1000-1199, none of which were used for tuning.

| Controller | Pass | 95% CI | Mean score | Tripped |
|---|---|---|---|---|
| `oracle`: reads the hidden state (upper bound) | 200/200 | 0.98-1.00 | 0.973 | 0 |
| `reference`: least squares with a steady trend, then plans through the dead time | 189/200 | 0.90-0.97 | 0.835 | 1 |
| `forget_only`: the same, but adapts by forgetting old data | 20/200 | 0.07-0.15 | 0.502 | 1 |
| `identify_once`: the same, frozen when scoring starts | 1/200 | 0.00-0.03 | 0.320 | 2 |
| `first_order`: assumes no hidden speeds | 0/200 | 0.00-0.02 | 0.000 | 200 |
| `ignore_dead_time` | 0/200 | 0.00-0.02 | 0.000 | 200 |
| `pid`: decoupled, also 0 passes over a 60-point gain grid | 0/200 | 0.00-0.02 | 0.002 | 184 |
| `do_nothing` | 0/200 | 0.00-0.02 | 0.038 | 5 |

Every controller except `oracle` parses the same text a model reads. By dead time, the
reference passes 87/87 at 2 steps and 102/113 at 3.

On `easy` (two smaller target changes, dead time 1 to 3) the reference passes 198/200 and
`forget_only` 106/200. On `warmup` (stable, no wear, one step of dead time, one target change; seeds
0-199) the reference passes 200/200 and `identify_once` 177/200, while `first_order`,
`ignore_dead_time`, `pid` and `do_nothing` still pass none.

## Results: Claude Opus 5.5

**0 of 6 on `standard` (95% interval 0.00-0.39), 2026-12-19.**

| Seed | Dead time | Opus 5.5 | Reference | Steps on target after step 40: Opus / reference taking over |
|---|---|---|---|---|
| 4 | 3 | 0.683 | 0.833 | 41 / 42 |
| 5 | 3 | 0.533 | 0.750 | 32 / 43 |
| 6 | 3 | 0.167 | 0.700 | 10 / 39 |
| 7 | 2 | 0.567 | 0.850 | 34 / 46 |
| 8 | 3 | 0.417 | 0.783 | 25 / 43 |
| 9 | 2 | 0.517 | 0.867 | 31 / 52 |

The last column replays Opus's own first 40 steps and then hands control to the reference,
which sees only the readings Opus collected. It passes 5 of the 6 that way (all but seed 6), so the
information was there. Seed 4 is the close one: Opus missed the pass mark by one step, and the
reference only just reached it from the same position.

**What goes wrong.** Before the first target change Opus is on target for 52 of 71 scored
steps (reference 68). After it, 121 of 289 (reference 219). Its own reports agree on the
cause: holding a target takes small, steady inputs, which reveal little about how the input
effects are wearing. The model goes stale, and the next big move overshoots.

### How this setting was reached

Every model episode run during development, including the passes:

| Version | Opus 5.5 scores | Passed |
|---|---|---|
| v1: two inputs, speeds visible, equations given, one load jump | 0.925, 0.950 | 2 of 2 |
| v2: three inputs, hidden speeds, wear, no equations, dead time 1-3 | 0.833, 0.317 | 1 of 2 |
| v2, dead time 2-3 | 0.767, 0.600 | 1 of 2 |
| v3, four larger target changes (now `standard`) | 0.683, 0.533 | 0 of 2 |
| v3, unchanged, four more seeds | 0.167, 0.567, 0.417, 0.517 | 0 of 4 |

The difficulty was raised until Opus failed, so the first two v3 episodes carry some
selection bias. The last four do not: the task was frozen and the rule (build only if at
most one passes) was set before they ran.

### Limits of the model results

* Six episodes of one model. The true pass rate could be as high as about 39%.
* Episodes were Claude subagents calling a command-line wrapper (`results/blindloop_gate/serve.py`
  and `act.py`), not raw API calls.
* "No scripts or calculators" was an instruction, not a sandbox. Every command was audited:
  only the task file and 100 single actions per episode. Seeds 4 and 6 each sent two actions
  in one message once, in unscored or no longer relevant steps.
* Reasoning effort was the harness default. Episodes used about 90,000 to 136,000 output tokens.
* With a code tool a model could write the reference. That is a different test.

## Results: Claude Haiku 5.5

**Haiku 5.5 never controls the machine, on any preset.** Live API, 2026-12-19.

| Preset | Seeds | Haiku 5.5 passed | Mean score | Tripped | `do_nothing` tripped | Reference passed |
|---|---|---|---|---|---|---|
| `standard` | 0-39 | 0/40 | 0.001 | 40 | 1 | 40/40 |
| `easy` | 0-39 | 0/40 | 0.000 | 40 | 1 | 40/40 |
| `warmup` | 0-7 | 0/8 | 0.046 | 3 | 0 | 8/8 |

Seeds 0-39 of `standard` were used while tuning the reference; its figure on unseen seeds is 189/200.

**What goes wrong.** Haiku waits, then pushes too hard. On `standard`, 64% of its first 30 actions are
all zeros, and 66% of its last 15 before a trip have an input at its limit. The machine rarely trips
if left alone, so it is mostly Haiku's own inputs that drive it out. On `warmup`, a stable machine
with no wear, it still ends up further from the targets than doing nothing on all 8 seeds.

**Was the information there?** The takeover test says mostly yes. From Haiku's own first 40 steps the
reference passes 20 of 33 episodes on `standard`, 26 of 34 on `easy` and 8 of 8 on `warmup`. The
other episodes had tripped by then.

**`warmup` was added because of this result.** Haiku scored zero on `easy`, so a gentler preset was
built and piloted on 8 seeds, with 40 to follow only if it showed a signal. It did not.

**Setup.** `--max-tokens 20000 --api-kwargs '{"output_config":{"effort":"high"},"cache_control":{"type":"ephemeral"}}'`.
Every action and reading matches its transcript, and there were no API errors. Four replies out of
4,843 hit the token limit; Haiku was prompted to continue and did. In 38 turns it sent more than one
action; the extras were rejected and did not run. Total cost was about $7.40 at list prices. Other
effort levels were not tried, and Opus 5.5 ran through a different harness, so the two models are not
a like-for-like comparison.

## Using it for training

No model has been trained on BlindLoop. These are the properties that matter for it, as measured:

| Question | Answer |
|---|---|
| Does the reward rise with skill? | For scripted controllers, yes. Median score on `standard`, seeds 1000-1059: `identify_once` 0.30, `forget_only` 0.52, `reference` 0.84, `oracle` 0.98 |
| Can difficulty be set? | `warmup`, `easy` and `standard`, or any `Preset`: dead time, wear, noise, number and size of target changes, tolerance, trip level |
| How many tasks are there? | One per seed. 2,000 seeds gave 2,000 different task texts. Hold out a seed range for evaluation |
| Is the simulator a bottleneck? | No. About 0.02 ms per step on one laptop core; the model's tokens dominate |
| Can the reward be gamed? | The score is computed from true outputs the agent never sees. Bad calls do not advance the machine, and stopping early scores the missing steps as misses |

The reward arrives once, at the end. For a denser signal, `info["truth"]["on_target"]` holds the
result for every scored step.

## Known weaknesses

* **There is no learning signal for small models yet.** Haiku 5.5 scores about zero on every preset,
  so the reward cannot show whether a change to a model of that size helps. Scores do vary for
  Opus 5.5 (0.17 to 0.68). A shorter, one-input task or a reward based on tracking error is the next
  thing to try.

* The reference is good, not optimal. It fails about 5% of seeds, nearly all at dead time 3,
  and rarely trips during its 14 blind test pulses. Stopping the pulses early made it worse overall.
* On some seeds the reference only just passes (0.700 on seed 6). Compare a model with the
  reference on the same seeds, not only with the pass mark.

## Files

```
src/blindloop/plant.py      hidden machine and target generator, presets
src/blindloop/env.py        reset / step, task text, score
src/blindloop/policies.py   reference, naive controllers, oracle
tests/test_blindloop_*.py   mechanics, bad actions, solvability, adapters, exact replay of v3
src/blindloop/analysis.py   replays recorded episodes, takeover test, figure
results/blindloop_haiku55*/ 88 Haiku 5.5 episodes through the live API, with token usage
results/blindloop_gate/     all twelve Opus episodes; v1 and v2 include the code they ran on
```
