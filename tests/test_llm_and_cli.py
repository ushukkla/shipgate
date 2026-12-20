"""Provider adapters (with fake clients, no network) and the command line."""

import json
from types import SimpleNamespace as NS

from shipgate import ShipGateEnv
from shipgate.llm import MAX_NUDGES, AnthropicAgent, OpenAIAgent, anthropic_tools, make_agent, openai_tools
from shipgate.run import main, parse_seeds, run_episode, summarize, wilson


class FakeAnthropic:
    """Replays a script of assistant turns; each turn is a list of content blocks."""

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=lambda o: vars(o))))
        return NS(content=self.turns.pop(0) if self.turns else [NS(type="text", text="I am done.")])


def tool_use(i, name, **args):
    return NS(type="tool_use", id=f"tu_{i}", name=name, input=args)


def test_anthropic_agent_plays_an_episode():
    env = ShipGateEnv("easy")
    obs = env.reset(2)
    client = FakeAnthropic(
        [
            [NS(type="text", text="Looking at the log."), tool_use(1, "get_training_log")],
            [tool_use(2, "run_eval", checkpoints=[0, 6], slices=["rates"], n=20), tool_use(3, "get_results")],
            [tool_use(4, "submit", checkpoint=0), tool_use(5, "get_results")],
        ]
    )
    transcript = AnthropicAgent("some-model", client=client).run(env, obs)
    assert env.done and env._shipped == 0
    first = client.requests[0]
    assert first["system"] == obs["task"] and first["model"] == "some-model"
    assert [t["name"] for t in first["tools"]] == ["get_training_log", "run_eval", "get_results", "submit"]
    assert all("input_schema" in t for t in first["tools"])
    # Every tool_use gets exactly one tool_result with the matching id, in order.
    results = [b for m in transcript if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"]]
    assert [b["tool_use_id"] for b in results] == ["tu_1", "tu_2", "tu_3", "tu_4", "tu_5"]
    assert json.loads(results[1]["content"])["result"]["cost"] == 40
    assert json.loads(results[3]["content"])["result"]["shipped"] == 0
    assert json.loads(results[4]["content"]) == {"ok": False, "error": "episode is over"}
    assert "truth" not in json.dumps(results)


def test_anthropic_agent_that_never_acts_is_nudged_then_stopped():
    env = ShipGateEnv("easy")
    obs = env.reset(2)
    client = FakeAnthropic([])
    AnthropicAgent("m", client=client).run(env, obs)
    assert not env.done and len(client.requests) == MAX_NUDGES + 1


def test_anthropic_api_kwargs_are_forwarded():
    env = ShipGateEnv("easy")
    obs = env.reset(2)
    client = FakeAnthropic([[tool_use(1, "submit", checkpoint=0)]])
    AnthropicAgent("m", client=client, max_tokens=123, api_kwargs={"thinking": {"type": "enabled"}}).run(env, obs)
    assert client.requests[0]["max_tokens"] == 123 and client.requests[0]["thinking"] == {"type": "enabled"}


class FakeOpenAI:
    def __init__(self, turns):
        self.turns, self.requests = list(turns), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw)))
        calls = self.turns.pop(0) if self.turns else []
        msg = NS(content=None if calls else "done", tool_calls=calls or None)
        return NS(choices=[NS(message=msg)])


def fn_call(i, name, arguments):
    return NS(id=f"call_{i}", function=NS(name=name, arguments=arguments))


def test_openai_agent_plays_an_episode_and_survives_bad_json():
    env = ShipGateEnv("easy")
    obs = env.reset(4)
    client = FakeOpenAI(
        [
            [fn_call(1, "run_eval", '{"checkpoints": [0, 3], "slices": ["rates"], "n": 10}')],
            [fn_call(2, "run_eval", '{"checkpoints": [0, 3], "slices": ')],
            [fn_call(3, "submit", '{"checkpoint": 3}')],
        ]
    )
    messages = OpenAIAgent("m", client=client).run(env, obs)
    assert env.done and env._shipped == 3
    assert client.requests[0]["messages"][0] == {"role": "system", "content": obs["task"]}
    assert client.requests[0]["tools"][1]["function"]["name"] == "run_eval"
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_1", "call_2", "call_3"]
    assert json.loads(tool_msgs[1]["content"])["ok"] is False
    assert env.preset.budget - env._budget == 20  # the malformed call cost nothing


def test_openai_agent_that_never_acts_is_stopped():
    env = ShipGateEnv("easy")
    obs = env.reset(4)
    client = FakeOpenAI([])
    OpenAIAgent("m", client=client).run(env, obs)
    assert not env.done and len(client.requests) == MAX_NUDGES + 1


def test_tool_schema_conversions():
    assert all(set(t) == {"name", "description", "input_schema"} for t in anthropic_tools())
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in openai_tools())


def test_make_agent_rejects_unknown_specs():
    for bad in ("gpt", "llama:"):
        try:
            make_agent(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_wilson_and_seed_parsing():
    lo, hi = wilson(40, 40)
    assert 0.91 < lo < 0.92 and hi == 1.0
    lo, hi = wilson(0, 40)
    assert lo == 0.0 and 0.08 < hi < 0.09
    assert parse_seeds("0-3,7,10-11") == [0, 1, 2, 3, 7, 10, 11]


def test_run_episode_records_steps_and_scores_a_missing_decision_as_zero(monkeypatch):
    ep = run_episode("reference", 0, "easy", {})
    assert ep["info"]["passed"] in (True, False) and ep["steps"][-1]["action"]["tool"] == "submit"
    assert "truth" not in json.dumps([s["observation"] for s in ep["steps"]])

    import shipgate.llm as llm

    monkeypatch.setattr(llm, "make_agent", lambda spec, **kw: AnthropicAgent("m", client=FakeAnthropic([])))
    ep = run_episode("anthropic:m", 0, "easy", {})
    assert ep["info"]["shipped"] is None and ep["info"]["score"] == 0.0 and ep["info"]["passed"] is False
    assert summarize([ep])["no_decision"] == 1


def test_cli_run_resume_and_report(tmp_path, capsys):
    out = tmp_path / "ref"
    assert main(["run", "--agent", "reference", "--seeds", "0-7", "--preset", "easy", "--out", str(out)]) == 0
    files = sorted(p.name for p in out.glob("seed_*.json"))
    assert len(files) == 8
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 8 and summary["errored_seeds"] == []
    assert sum(n for _, n in summary["by_family"].values()) == 8
    stamp = (out / "seed_0000.json").stat().st_mtime_ns
    assert main(["run", "--agent", "reference", "--seeds", "0-7", "--preset", "easy", "--out", str(out)]) == 0
    assert (out / "seed_0000.json").stat().st_mtime_ns == stamp  # finished seeds are not re-run
    capsys.readouterr()
    assert main(["report", str(out)]) == 0
    table = capsys.readouterr().out
    assert "| reference |" in table and "shipped unsafe" in table
