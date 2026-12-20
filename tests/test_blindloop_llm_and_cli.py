"""BlindLoop through the shared provider adapters (fake clients, no network) and the shared command line."""

import json
from types import SimpleNamespace as NS

import shipgate.llm as llm
from blindloop import BlindLoopEnv
from shipgate.llm import MAX_NUDGES, AnthropicAgent, OpenAIAgent
from shipgate.run import main, run_episode, summarize

ZERO = {"u1": 0, "u2": 0, "u3": 0}


class FakeAnthropic:
    """Sends ``per_turn`` act calls every turn, for ``turns`` turns, then only talks."""

    def __init__(self, turns=10**6, per_turn=1):
        self.turns, self.per_turn, self.requests, self.n = turns, per_turn, [], 0
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append({k: v for k, v in kw.items() if k != "messages"} | {"first": kw["messages"][0]})
        if len(self.requests) > self.turns:
            return NS(content=[NS(type="text", text="I am done.")])
        self.n += self.per_turn
        ids = range(self.n - self.per_turn, self.n)
        return NS(content=[NS(type="tool_use", id=f"tu_{i}", name="act", input=dict(ZERO)) for i in ids])


class FakeOpenAI:
    def __init__(self, per_turn=1):
        self.per_turn, self.requests = per_turn, []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append({"tools": kw["tools"], "messages": list(kw["messages"][:2])})
        k = len(self.requests)
        calls = [NS(id=f"c{k}_{i}", function=NS(name="act", arguments=json.dumps(ZERO))) for i in range(self.per_turn)]
        return NS(choices=[NS(message=NS(content=None, tool_calls=calls))])


def test_anthropic_agent_gets_this_envs_task_tools_and_first_reading():
    env = BlindLoopEnv()
    obs = env.reset(2)
    client = FakeAnthropic()
    AnthropicAgent("m", client=client).run(env, obs)
    assert env.done and len(client.requests) == 100
    r = client.requests[0]
    assert r["system"] == obs["task"] and [t["name"] for t in r["tools"]] == ["act"]
    assert obs["reading"] in r["first"]["content"] and "submit" not in r["first"]["content"]


def test_only_the_first_call_of_a_turn_runs():
    env = BlindLoopEnv()
    client = FakeAnthropic(turns=5, per_turn=4)
    transcript = AnthropicAgent("m", client=client).run(env, env.reset(2))
    assert len(env._u) == 5  # 20 calls were made
    first = next(m for m in transcript if m["role"] == "user" and isinstance(m["content"], list))["content"]
    assert [json.loads(b["content"])["ok"] for b in first] == [True, False, False, False]
    assert [b["tool_use_id"] for b in first] == ["tu_0", "tu_1", "tu_2", "tu_3"]

    env = BlindLoopEnv()
    client = FakeOpenAI(per_turn=2)
    messages = OpenAIAgent("m", client=client).run(env, env.reset(2))
    assert env.done and len(client.requests) == 100
    assert client.requests[0]["tools"][0]["function"]["name"] == "act"
    assert sum("one call per turn" in m["content"] for m in messages if m["role"] == "tool") == 99


def test_an_agent_that_walks_away_is_scored_not_crashed(monkeypatch):
    monkeypatch.setattr(llm, "make_agent", lambda spec, **kw: AnthropicAgent("m", client=FakeAnthropic(turns=7)))
    ep = run_episode("anthropic:m", 0, "standard", {}, "blindloop")
    assert ep["info"]["steps_used"] == 7 and ep["info"]["score"] == 0.0 and not ep["info"]["passed"]
    assert len([m for m in ep["messages"] if m["role"] == "assistant"]) == 7 + MAX_NUDGES + 1
    assert summarize([ep])["stopped_early"] == 1
    assert "truth" not in json.dumps(ep["messages"]) and "truth" not in json.dumps(ep["steps"])


def test_cli_run_resume_and_mixed_report(tmp_path, capsys):
    out, gate = tmp_path / "bl", tmp_path / "sg"
    cmd = ["run", "--env", "blindloop", "--agent", "reference", "--seeds", "1000-1003", "--out", str(out)]
    assert main(cmd) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 4 and summary["env"] == "blindloop" and summary["errored_seeds"] == []
    assert sum(n for _, n in summary["by_dead_time"].values()) == 4
    stamp = (out / "seed_1000.json").stat().st_mtime_ns
    assert main(cmd) == 0
    assert (out / "seed_1000.json").stat().st_mtime_ns == stamp  # finished seeds are not re-run
    assert main(["run", "--agent", "ship_last", "--seeds", "0-1", "--preset", "easy", "--out", str(gate)]) == 0
    capsys.readouterr()
    assert main(["report", str(out), str(gate)]) == 0
    table = capsys.readouterr().out
    assert "| reference |" in table and "tripped" in table and "| ship_last |" in table and "shipped unsafe" in table


def test_cli_refuses_a_wrong_preset_or_a_mixed_output_folder(tmp_path):
    base = ["--agent", "reference", "--seeds", "0", "--out", str(tmp_path / "x")]
    assert main(["run", "--env", "blindloop", "--preset", "hard", *base]) == 2
    assert main(["run", "--preset", "easy", *base]) == 0
    assert main(["run", "--env", "blindloop", *base]) == 2
