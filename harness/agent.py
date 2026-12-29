"""The agent loop and the WebSocket server.

Phases (verification-first design):

0. Inventory — deterministic profiling of the task files (no model).
1. Plan — one model exploration pass that must end in a traceable
   requirements checklist; each requirement names its source, its
   deliverable, and where possible a command check that re-derives its
   facts from the original sources.
2. Execute — a tool-calling loop (shell, files, task MCP tools) working
   against the structured state, which is re-injected every turn.
3. Verify — deterministic checks first (deliverables parse; registered
   command checks re-derive numbers independently). Failures drive
   bounded, directed repair rounds. Only when deterministic checks pass
   may one adversarial model review run, in a fresh context, instructed
   to attack the deliverable rather than approve it.
4. Close — the harness ALWAYS ends the task with a ``done`` frame (or
   ``error`` on catastrophic failure before any deliverable): a missing
   final frame scores the same as no work at all.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time

import websockets

from .bridge import MAX_TRAMA, BridgeError, TaskCancelled, TaskSession
from .governor import Governor
from .inventory import build_inventory
from .mcp import McpClient
from .model import ModelReply, build_model
from .state import TaskState
from .verify import run_checks

TOOL_OUTPUT_CHARS = int(os.environ.get("HARNESS_TOOL_OUTPUT_CHARS", "12000"))
ACTIVE_CONTEXT_CHARS = int(os.environ.get("HARNESS_ACTIVE_CONTEXT_CHARS", "80000"))
MAX_REPAIR_ROUNDS = int(os.environ.get("HARNESS_MAX_REPAIR_ROUNDS", "2"))
MAX_EXEC_TURNS = 240

BASE_TOOLS = [
    {"type": "function", "function": {
        "name": "exec",
        "description": "Run a bash command inside the task container (fresh subshell each call; files persist, cd/exports do not).",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout_sec": {"type": "integer", "default": 120}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file from the task container (text).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a text file into the task container (creates parent dirs).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "append": {"type": "boolean", "default": False}},
            "required": ["path", "content"]}}},
]

SYSTEM_PROMPT = """You are the working agent inside an engineering-task harness.
Rules of this harness:
- The task state (requirements checklist with sources) is authoritative. Work
  the checklist, not your recollection.
- Every number in a deliverable must be computed from the task's source files
  by a tool call you can point to. Never state a computed value you did not
  derive in this session.
- Prefer writing a small script to do arithmetic over mental arithmetic.
- Keep tool outputs small: inspect files in slices.
- When you believe the deliverables are complete, stop calling tools and
  reply with a plain summary. Deterministic checks will then run; if they
  fail you will be told exactly which check failed and must fix that, not
  re-argue it.
"""

PLAN_PROMPT = """Explore the task files (you have exec and read_file), then produce:
1. A short plan: deliverables with exact paths and formats, the engineering
   method for each, and how each will be verified.
2. A requirements checklist as ONE fenced json block, exactly this shape:
```json
{"requirements": [{"id": "R1", "text": "...", "source": "file/page/clause",
"deliverable": "/abs/path/or empty", "check": "shell command that exits 0 iff the requirement holds, re-derived from the ORIGINAL source files, or empty"}]}
```
Write check commands that recompute from source data and compare against the
deliverable (they are the contract; a deliverable that only agrees with
itself is not verified). Keep checks runnable in under 10 minutes each.
End your reply with the json block and nothing after it.
"""

TOOL_SCHEMA_TOOL = {"type": "function", "function": {
    "name": "tool_schema",
    "description": "Return the full parameter schema of one MCP tool. Call this "
                   "only when the compact signature shown for a tool is not "
                   "enough to call it correctly.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string"}}, "required": ["name"]}}}

# -- MCP tool compaction -----------------------------------------------------
# The full tool catalogues of a task live in the harness (state on disk);
# the model receives a curated window instead: schemas pruned of prose
# (descriptions, examples, defaults, titles) while they fit a char budget,
# and — beyond it — name+signature stubs for the largest tools, whose full
# pruned schema stays available on demand through tool_schema. A raw
# catalogue measured 97,507 tokens on a real task and killed the first
# execute call at a 40,960 window; curation is what makes the window size
# stop mattering. (Public pattern: deferred/on-demand tool loading.)

MCP_TOOLS_CHAR_BUDGET = int(os.environ.get("HARNESS_MCP_TOOLS_CHAR_BUDGET", "48000"))
MCP_DESC_CHARS = int(os.environ.get("HARNESS_MCP_DESC_CHARS", "240"))

_SCHEMA_KEEP = {"type", "required", "enum", "items", "properties",
                "additionalProperties", "anyOf", "oneOf", "allOf",
                "format", "minimum", "maximum", "minItems", "maxItems",
                "minLength", "maxLength", "pattern", "$ref", "const"}


def _prune_schema(node):
    """Drop prose/annotations from a JSON schema, keep its contract."""
    if isinstance(node, list):
        return [_prune_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key not in _SCHEMA_KEEP:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {pk: _prune_schema(pv) for pk, pv in value.items()}
        elif key in ("items", "additionalProperties") and isinstance(value, (dict, list)):
            out[key] = _prune_schema(value)
        elif key in ("anyOf", "oneOf", "allOf") and isinstance(value, list):
            out[key] = [_prune_schema(x) for x in value]
        else:
            out[key] = value
    return out


def _stub_schema(pruned: dict) -> dict:
    """Depth-1 signature of a pruned schema: property names and types only."""
    if not isinstance(pruned, dict):
        return {"type": "object", "properties": {}}
    props = {}
    for pk, pv in (pruned.get("properties") or {}).items():
        ptype = pv.get("type") if isinstance(pv, dict) else None
        props[pk] = {"type": ptype} if ptype else {}
    out: dict = {"type": "object", "properties": props}
    if pruned.get("required"):
        out["required"] = pruned["required"]
    return out


VERIFY_PROMPT = """You are an adversarial reviewer. You did not produce this work.
Given the task instruction, the plan, the checklist and the worker's summary,
inspect the deliverables in the container and find what is WRONG: numbers
that do not re-derive from the sources, requirements with no evidence,
formats a grader cannot read, units or clauses misapplied. Reply with either
exactly "PASS" or a numbered list of concrete issues, each pointing at a
file and a value. Do not praise; do not approve by default.
"""


def _recortar(text: str, limit: int = TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n...[{len(text) - limit} chars clipped]...\n" + text[-half:]


def _assistant_message(reply: ModelReply) -> dict:
    if reply.raw:
        return reply.raw
    msg: dict = {"role": "assistant", "content": reply.text or None}
    if reply.tool_calls:
        msg["tool_calls"] = [{
            "id": c["id"], "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
        } for c in reply.tool_calls]
    return msg


def _trim_history(messages: list[dict]) -> list[dict]:
    """Bound the context: shrink old tool results first (keep head/tail)."""
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= ACTIVE_CONTEXT_CHARS:
        return messages
    out = []
    for i, m in enumerate(messages):
        content = m.get("content")
        if m.get("role") == "tool" and isinstance(content, str) and len(content) > 1000 and i < len(messages) - 6:
            m = {**m, "content": content[:500] + "\n...[trimmed]...\n" + content[-500:]}
        out.append(m)
    return out


class Agent:
    def __init__(self, session: TaskSession):
        self.session = session
        self.state = TaskState(session.task.get("instruction", ""))
        self.centinela = Governor(session.agent_timeout_sec, started=self.state.started)
        self.model = build_model()
        self.mcp_clients: list[McpClient] = []
        self.mcp_schemas: dict[str, dict] = {}
        self.tools = list(BASE_TOOLS)
        self.summary = "No deliverable produced yet."
        self.messages: list[dict] = []

    # -- model plumbing ----------------------------------------------------

    async def ask(self, messages: list[dict], tools: list[dict]) -> ModelReply:
        usable = self.centinela.usable()
        if usable <= 20:
            raise TaskCancelled("no usable time left for a model call")
        reply = await asyncio.wait_for(
            self.model.complete(messages, tools), timeout=usable)
        self.state.add_usage(reply.input_tokens, reply.output_tokens)
        await self.session.usage(self.model.name, reply.input_tokens, reply.output_tokens)
        return reply

    async def dispatch(self, call: dict) -> str:
        name, args = call["name"], call.get("arguments", {})
        try:
            if name == "exec":
                res = await self.session.exec(str(args.get("command", "")),
                                              int(args.get("timeout_sec", 120)))
                out = res.get("output", "")
                if res.get("timed_out"):
                    out += "\n[timed out]"
                return f"exit_code={res.get('exit_code')}\n{_recortar(out)}"
            if name == "read_file":
                data = await self.session.read_file(str(args.get("path", "")))
                return _recortar(data.decode("utf-8", "replace"))
            if name == "write_file":
                await self.session.write_file(
                    str(args.get("path", "")),
                    str(args.get("content", "")).encode("utf-8"),
                    append=bool(args.get("append", False)))
                return "written"
            if name == "tool_schema":
                target = str(args.get("name", ""))
                schema = self.mcp_schemas.get(target)
                if schema is None:
                    matches = [k for k in self.mcp_schemas
                               if k.endswith("__" + target)]
                    if len(matches) == 1:
                        schema = self.mcp_schemas[matches[0]]
                if schema is None:
                    return f"error: no stored schema for {target}"
                return json.dumps(schema)
            if name.startswith("mcp__"):
                _, server, tool = name.split("__", 2)
                for client in self.mcp_clients:
                    if client.name == server:
                        return _recortar(await client.call_tool(tool, args))
                return f"error: unknown MCP server {server}"
            return f"error: unknown tool {name}"
        except TaskCancelled:
            raise
        except BridgeError as exc:
            return f"error: {exc}"
        except Exception as exc:  # tool failures are data for the model
            return f"error: {type(exc).__name__}: {exc}"

    async def run_turns(self, messages: list[dict], tools: list[dict],
                        max_turns: int) -> str:
        """Tool-calling loop; returns the model's final plain-text reply."""
        final_text = ""
        for _ in range(max_turns):
            if self.centinela.must_wrap_up():
                break
            messages = _trim_history(messages)
            reply = await self.ask(messages, tools)
            messages.append(_assistant_message(reply))
            if reply.text:
                final_text = reply.text
            if not reply.tool_calls:
                break
            for call in reply.tool_calls:
                result = await self.dispatch(call)
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": result})
        return final_text

    # -- phases ---------------------------------------------------------------

    async def phase_inventory(self) -> str:
        self.state.phase = "inventory"
        brief = await build_inventory(self.session, self.state)
        for server in self.session.mcp_servers:
            client = McpClient(self.session, server)
            try:
                tools = await client.connect()
                self.mcp_clients.append(client)
                raw_chars = 0
                staged = []  # (model-facing name, description, pruned schema)
                for tool in tools:
                    fname = f"mcp__{client.name}__{tool['name']}"
                    raw_schema = tool.get("inputSchema") or \
                        {"type": "object", "properties": {}}
                    raw_chars += len(json.dumps(tool))
                    pruned = _prune_schema(raw_schema)
                    self.mcp_schemas[fname] = pruned
                    staged.append((fname,
                                   (tool.get("description") or "")[:MCP_DESC_CHARS],
                                   pruned))
                # Curated window: full pruned schemas while they fit the
                # budget; the largest tools degrade to stubs first.
                by_name = {fname: pruned for fname, _, pruned in staged}
                sizes = sorted(
                    ((len(json.dumps(pruned)), fname) for fname, _, pruned in staged),
                    reverse=True)
                stubbed: set[str] = set()
                payload = sum(size for size, _ in sizes)
                for size, fname in sizes:
                    if payload <= MCP_TOOLS_CHAR_BUDGET:
                        break
                    stubbed.add(fname)
                    payload -= size - len(json.dumps(_stub_schema(by_name[fname])))
                facing_chars = 0
                for fname, desc, pruned in staged:
                    schema = _stub_schema(pruned) if fname in stubbed else pruned
                    entry = {"type": "function", "function": {
                        "name": fname, "description": desc, "parameters": schema}}
                    facing_chars += len(json.dumps(entry))
                    self.tools.append(entry)
                if stubbed and not any(
                        t["function"]["name"] == "tool_schema" for t in self.tools):
                    self.tools.append(TOOL_SCHEMA_TOOL)
                self.state.findings.append(
                    f"MCP server {client.name}: {len(tools)} tools catalogued; "
                    f"catalogue {raw_chars} chars raw -> {facing_chars} chars "
                    f"model-facing ({len(stubbed)} stubbed, full schemas kept "
                    f"in the harness).")
            except Exception as exc:
                self.state.findings.append(f"MCP server {server.get('name')}: {exc}")
        return brief

    async def phase_plan(self, brief: str) -> None:
        self.state.phase = "plan"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
             f"TASK:\n{self.state.instruction}\n\nINVENTORY:\n{brief}\n\n{PLAN_PROMPT}"},
        ]
        text = await self.run_turns(messages, [BASE_TOOLS[0], BASE_TOOLS[1]], max_turns=24)
        parsed = _parse_checklist(text)
        if parsed:
            self.state.add_requirements(parsed)
            self.state.decisions.append(f"Plan accepted with {len(parsed)} requirements.")
        else:
            paths = sorted(set(re.findall(r"/[\w./-]+\.(?:csv|md|txt|json|zip|pdf|docx|xlsx|ifc|py)",
                                          self.state.instruction)))
            self.state.add_requirements([{
                "id": "R1",
                "text": "Produce every deliverable the instruction asks for",
                "source": "instruction",
                "deliverable": paths[0] if paths else "",
                "check": "",
            }])
            self.state.findings.append("Planner returned no parseable checklist; "
                                       "fell back to a single requirement.")

    async def phase_execute(self) -> None:
        self.state.phase = "execute"
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
             f"TASK:\n{self.state.instruction}\n\n{self.state.render_context()}\n\n"
             "Produce the deliverables now. Work the checklist in order and "
             "keep the state honest: when a requirement is satisfied, say so "
             "in your summary with its evidence."},
        ]
        text = await self.run_turns(self.messages, self.tools, max_turns=MAX_EXEC_TURNS)
        if text:
            self.summary = text

    async def phase_verify_and_repair(self) -> None:
        self.state.phase = "verify"
        score = await run_checks(self.session, self.state)
        total_tokens = self.state.input_tokens + self.state.output_tokens
        self.state.set_checkpoint("S0", f"first check pass, score={score:.3f}")
        self.centinela.record_checkpoint("S0", total_tokens, score)
        if self._all_deliverables_exist():
            self.state.set_checkpoint("S1-candidate", "all deliverables exist")
        rounds = 0
        while score < 1.0 and rounds < MAX_REPAIR_ROUNDS:
            if self.centinela.final_reserve_reached() or self.centinela.must_wrap_up():
                break
            rounds += 1
            self.state.repair_rounds = rounds
            self.state.phase = f"repair-{rounds}"
            failures = [c for c in self.state.check_results if not c["ok"]]
            note = ("Deterministic verification failed. Fix exactly these, "
                    "re-deriving from the original sources:\n" +
                    "\n".join(f"- {c['name']}: {c['detail']}" for c in failures))
            self.messages.append({"role": "user", "content":
                                  note + "\n\n" + self.state.render_context()})
            text = await self.run_turns(self.messages, self.tools, max_turns=60)
            if text:
                self.summary = text
            score = await run_checks(self.session, self.state)
            total_tokens = self.state.input_tokens + self.state.output_tokens
            label = "S1" if rounds == 1 else "S2"
            self.state.set_checkpoint(label, f"after repair {rounds}, score={score:.3f}")
            self.centinela.record_checkpoint(label, total_tokens, score)
            if not self.centinela.escalation_worth_it():
                self.state.findings.append("Escalation stopped by the S1/S2 death rule.")
                break
        if score >= 1.0:
            await self._adversarial_review()
        self.state.phase = "close"

    def _all_deliverables_exist(self) -> bool:
        return all(c["ok"] for c in self.state.check_results
                   if c["name"].endswith(":deliverable")) and \
            any(c["name"].endswith(":deliverable") for c in self.state.check_results)

    async def _adversarial_review(self) -> None:
        if self.centinela.verify_reserve_reached() or self.centinela.must_wrap_up():
            return
        messages = [
            {"role": "system", "content": VERIFY_PROMPT},
            {"role": "user", "content":
             f"TASK:\n{self.state.instruction}\n\n{self.state.render_context()}\n\n"
             f"WORKER SUMMARY:\n{self.summary}"},
        ]
        text = await self.run_turns(messages, [BASE_TOOLS[0], BASE_TOOLS[1]], max_turns=24)
        if text and text.strip() != "PASS":
            self.state.findings.append(f"Adversarial review: {text[:1000]}")
            if not self.centinela.final_reserve_reached():
                self.messages.append({"role": "user", "content":
                                      "An adversarial reviewer reported these issues. "
                                      "Fix the real ones:\n" + text[:4000]})
                fixed = await self.run_turns(self.messages, self.tools, max_turns=40)
                if fixed:
                    self.summary = fixed
                await run_checks(self.session, self.state)

    # -- top level ---------------------------------------------------------------

    async def solve(self) -> None:
        finished = False
        try:
            brief = await self.phase_inventory()
            await self.phase_plan(brief)
            await self.phase_execute()
            await self.phase_verify_and_repair()
            self.summary = self._final_summary()
            await self.session.done(self.summary)
            finished = True
        except TaskCancelled:
            try:
                await self.session.done(self._final_summary(cancelled=True))
                finished = True
            except Exception:
                pass
        except Exception as exc:
            try:
                if self._any_deliverable_attempted():
                    await self.session.done(self._final_summary(error=exc))
                else:
                    await self.session.error(f"{type(exc).__name__}: {exc}")
                finished = True
            except Exception:
                pass
        finally:
            if not finished:
                try:
                    await self.session.error("harness ended without a final frame")
                except Exception:
                    pass

    def _any_deliverable_attempted(self) -> bool:
        return any(r.deliverable for r in self.state.requirements) and \
            self.state.model_calls > 2

    def _final_summary(self, cancelled: bool = False, error: Exception | None = None) -> str:
        lines = []
        if cancelled:
            lines.append("Task cancelled by the evaluator (timeout); summary of work so far:")
        if error is not None:
            lines.append(f"Harness hit an error ({type(error).__name__}: {error}); "
                         "deliverables written so far are summarised below.")
        lines.append(self.summary)
        done = [r for r in self.state.requirements if r.status == "done"]
        lines.append(f"Requirements satisfied: {len(done)}/{len(self.state.requirements)}.")
        for r in self.state.requirements:
            if r.deliverable:
                lines.append(f"- [{r.status}] {r.deliverable} ({r.id}: {r.text[:120]})")
        failed = [c for c in self.state.check_results if not c["ok"]]
        if failed:
            lines.append("Checks still failing at close: " +
                         ", ".join(c["name"] for c in failed))
        lines.append(f"Model calls: {self.state.model_calls}; tokens in/out: "
                     f"{self.state.input_tokens}/{self.state.output_tokens}; "
                     f"repair rounds: {self.state.repair_rounds}.")
        return "\n".join(lines)[:900_000]


def _parse_checklist(text: str) -> list[dict] | None:
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    for block in reversed(blocks):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        reqs = data.get("requirements")
        if isinstance(reqs, list) and reqs:
            return [r for r in reqs if isinstance(r, dict)]
    return None


async def _handle(ws) -> None:
    raw = await ws.recv()
    task = json.loads(raw)
    session = TaskSession(ws, task)
    await session.start_reader()
    agent = Agent(session)
    await agent.solve()


def run_server() -> None:
    import asyncio as _asyncio

    async def main():
        port = int(os.environ.get("PORT", "8000"))
        async with websockets.serve(_handle, "0.0.0.0", port,
                                    max_size=MAX_TRAMA, ping_interval=None):
            await _asyncio.Future()

    _asyncio.run(main())
