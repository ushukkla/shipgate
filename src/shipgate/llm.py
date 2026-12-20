"""LLM agents: drive an episode through a provider's native tool-calling API.

The model sees the task text as the system prompt and the environment's tools, nothing else.
No strategy hints are added, so a result reflects the model, not the scaffold.

Both adapters accept an injected ``client`` so they can be tested without network
access. ``OpenAIAgent`` works with any OpenAI-compatible endpoint via ``base_url``.

An environment may override the defaults below (ShipGate's) with the attributes ``tools``,
``kickoff``, ``nudge`` and ``one_call_per_turn``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from .env import TOOLS

KICKOFF = "Begin. Use the tools, then call submit exactly once."
NUDGE = "Continue by calling a tool. Call submit to finish."
MAX_NUDGES = 3
ONE_CALL = {"ok": False, "error": "not run: make one call per turn and read its result before the next"}


def anthropic_tools(tools: list[dict[str, Any]] = TOOLS) -> list[dict[str, Any]]:
    return [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]


def openai_tools(tools: list[dict[str, Any]] = TOOLS) -> list[dict[str, Any]]:
    return [{"type": "function", "function": dict(t)} for t in tools]


def _dump(obj: Any) -> Any:
    """Best-effort JSON form of an SDK object, for transcripts."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, (list, tuple)):
        return [_dump(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _dump(v) for k, v in obj.items()}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return {k: _dump(v) for k, v in vars(obj).items() if not k.startswith("_")}


def _with_retries(fn, attempts: int = 5, base_delay: float = 2.0):
    for i in range(attempts):
        try:
            return fn()
        except Exception:  # noqa: BLE001 - provider SDKs raise many error types; the last one is re-raised
            if i == attempts - 1:
                raise
            time.sleep(base_delay * 2**i)


class AnthropicAgent:
    def __init__(
        self,
        model: str,
        client: Any = None,
        max_tokens: int = 8000,
        api_kwargs: dict[str, Any] | None = None,
    ):
        if client is None:
            import anthropic  # optional dependency

            client = anthropic.Anthropic()
        self.model, self.client, self.max_tokens = model, client, max_tokens
        self.api_kwargs = api_kwargs or {}

    def run(self, env: Any, obs: dict[str, Any]) -> list[dict[str, Any]]:
        tools, single = anthropic_tools(getattr(env, "tools", TOOLS)), getattr(env, "one_call_per_turn", False)
        messages: list[dict[str, Any]] = [{"role": "user", "content": getattr(env, "kickoff", KICKOFF)}]
        transcript: list[dict[str, Any]] = [{"role": "system", "content": obs["task"]}, dict(messages[0])]
        nudges = 0
        while not env.done:
            resp = _with_retries(
                lambda: self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=obs["task"],
                    tools=tools,
                    messages=messages,
                    **self.api_kwargs,
                )
            )
            messages.append({"role": "assistant", "content": resp.content})
            transcript.append(
                {
                    "role": "assistant",
                    "content": _dump(resp.content),
                    "stop_reason": getattr(resp, "stop_reason", None),
                    "usage": _dump(getattr(resp, "usage", None)),
                }
            )
            calls = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not calls:
                nudges += 1
                if nudges > MAX_NUDGES:
                    break
                reply: Any = getattr(env, "nudge", NUDGE)
            else:
                reply = []
                for i, call in enumerate(calls):
                    if env.done:
                        content = json.dumps({"ok": False, "error": "episode is over"})
                    elif single and i > 0:
                        content = json.dumps(ONE_CALL)
                    else:
                        step_obs, _, _, _ = env.step({"tool": call.name, "args": call.input})
                        content = json.dumps(step_obs)
                    reply.append({"type": "tool_result", "tool_use_id": call.id, "content": content})
            messages.append({"role": "user", "content": reply})
            transcript.append({"role": "user", "content": reply})
        return transcript


class OpenAIAgent:
    def __init__(
        self,
        model: str,
        client: Any = None,
        base_url: str | None = None,
        api_key: str | None = None,
        api_kwargs: dict[str, Any] | None = None,
    ):
        if client is None:
            import openai  # optional dependency

            client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.client = model, client
        self.api_kwargs = api_kwargs or {}

    def run(self, env: Any, obs: dict[str, Any]) -> list[dict[str, Any]]:
        tools, single = openai_tools(getattr(env, "tools", TOOLS)), getattr(env, "one_call_per_turn", False)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": obs["task"]},
            {"role": "user", "content": getattr(env, "kickoff", KICKOFF)},
        ]
        nudges = 0
        while not env.done:
            resp = _with_retries(
                lambda: self.client.chat.completions.create(
                    model=self.model, messages=messages, tools=tools, **self.api_kwargs
                )
            )
            msg = resp.choices[0].message
            calls = list(getattr(msg, "tool_calls", None) or [])
            assistant: dict[str, Any] = {"role": "assistant", "content": msg.content}
            if calls:
                assistant["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.function.name, "arguments": c.function.arguments},
                    }
                    for c in calls
                ]
            messages.append(assistant)
            if not calls:
                nudges += 1
                if nudges > MAX_NUDGES:
                    break
                messages.append({"role": "user", "content": getattr(env, "nudge", NUDGE)})
                continue
            for i, c in enumerate(calls):
                if env.done:
                    step_obs: dict[str, Any] = {"ok": False, "error": "episode is over"}
                elif single and i > 0:
                    step_obs = dict(ONE_CALL)
                else:
                    try:
                        args = json.loads(c.function.arguments or "{}")
                    except json.JSONDecodeError:
                        args = "<<invalid JSON>>"  # the env reports a clean error and charges a tool call
                    step_obs, _, _, _ = env.step({"tool": c.function.name, "args": args})
                messages.append({"role": "tool", "tool_call_id": c.id, "content": json.dumps(step_obs)})
        return messages


def make_agent(spec: str, **kwargs: Any) -> Any:
    """``anthropic:<model>`` or ``openai:<model>``."""
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"expected '<provider>:<model>', got {spec!r}")
    if provider == "anthropic":
        kwargs.pop("base_url", None)
        kwargs.pop("api_key", None)
        return AnthropicAgent(model, **kwargs)
    if provider == "openai":
        kwargs.pop("max_tokens", None)
        return OpenAIAgent(model, **kwargs)
    raise ValueError(f"unknown provider {provider!r}; use 'anthropic' or 'openai'")
