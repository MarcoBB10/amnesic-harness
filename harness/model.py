"""Model adapters.

The competition path is the documented environment contract: an
OpenAI-compatible endpoint in ``OPENAI_BASE_URL`` / ``MODEL_BASE_URL``, its
key in ``OPENAI_API_KEY`` / ``MODEL_API_KEY``, and the model id in
``MODEL_NAME``. The harness contains no keys of its own.

A second backend, ``mock``, replays a scripted list of assistant turns from
a JSON file (env ``HARNESS_MOCK_SCRIPT``). It exists so the full loop —
protocol, planning, execution, verification, repair, closing — can be
exercised offline in development with a deterministic stand-in. It is never
used in a submitted run.
"""

from __future__ import annotations

import asyncio
import json
import os
import random


class ModelReply:
    def __init__(self, text: str = "", tool_calls: list | None = None,
                 input_tokens: int = 0, output_tokens: int = 0,
                 raw: dict | None = None):
        self.text = text
        self.tool_calls = tool_calls or []  # [{id, name, arguments(dict)}]
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.raw = raw or {}


class OpenAIEnvModel:
    """Chat Completions with function tools, via the environment contract."""

    def __init__(self):
        from openai import AsyncOpenAI  # imported lazily: mock mode needs no SDK

        self.client = AsyncOpenAI()
        self.name = os.environ.get("MODEL_NAME", "")
        self.max_output = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))

    async def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        waits = [5, 15, 45, 120]
        last_exc: Exception | None = None
        for attempt in range(len(waits) + 1):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.name,
                    messages=messages,
                    tools=tools or None,
                    max_tokens=self.max_output,
                )
                msg = resp.choices[0].message
                calls = []
                for tc in (msg.tool_calls or []):
                    try:
                        args = json.loads(tc.function.arguments or "{}")
                    except ValueError:
                        args = {"_raw": tc.function.arguments}
                    calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
                usage = resp.usage
                return ModelReply(
                    text=msg.content or "",
                    tool_calls=calls,
                    input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    raw=msg.model_dump() if hasattr(msg, "model_dump") else {},
                )
            except Exception as exc:  # retry only transient failures
                last_exc = exc
                status = getattr(exc, "status_code", None)
                transient = status is None or status == 429 or status >= 500
                if not transient or attempt == len(waits):
                    raise
                await asyncio.sleep(waits[attempt] + random.uniform(0, 2))
        raise last_exc  # pragma: no cover


class MockModel:
    """Scripted stand-in: each call consumes the next turn of a JSON script.

    Script format: a list of turns; each turn is either
    ``{"tool_calls": [{"name": ..., "arguments": {...}}, ...]}`` or
    ``{"text": "..."}``. Used only by the development smoke test.
    """

    def __init__(self, script_path: str):
        with open(script_path, "r", encoding="utf-8") as fh:
            self.turns = json.load(fh)
        self.name = "mock/scripted"
        self.pos = 0

    async def complete(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        if self.pos >= len(self.turns):
            return ModelReply(text="Mock script exhausted; wrapping up.")
        turn = self.turns[self.pos]
        self.pos += 1
        calls = []
        for i, tc in enumerate(turn.get("tool_calls", [])):
            calls.append({
                "id": f"mock-{self.pos}-{i}",
                "name": tc["name"],
                "arguments": tc.get("arguments", {}),
            })
        return ModelReply(
            text=turn.get("text", ""),
            tool_calls=calls,
            input_tokens=100,
            output_tokens=50,
        )


def build_model() -> OpenAIEnvModel | MockModel:
    script = os.environ.get("HARNESS_MOCK_SCRIPT")
    if script:
        return MockModel(script)
    return OpenAIEnvModel()
