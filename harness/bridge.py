"""Serve protocol v1 client (harness side).

Implements the wire contract from the competition's protocol documentation:
the evaluator opens one WebSocket per task, sends a single ``task`` message,
then executes the requests this harness sends back (``exec``, ``read_file``,
``write_file``, ``http``) and replies to each with a ``result`` frame carrying
the same ``id``. One-way frames (``log``, ``usage``, ``done``, ``error``)
close out the bookkeeping. A ``cancel`` frame can arrive at any time; pending
and future calls then raise :class:`TaskCancelled` so the agent loop can
finish with its best summary instead of dying mid-flight.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import json

MAX_FRAME = 16 * 2**20
MAX_FILE_CHUNK = 9 * 2**20  # stay under the 10 MB per-call cap


class TaskCancelled(Exception):
    """The evaluator cancelled the task (timeout). Finish immediately."""


class BridgeError(Exception):
    """A request was carried out but reported ok: false."""


class TaskSession:
    def __init__(self, ws, task: dict):
        self.ws = ws
        self.task = task
        self.session_id = task.get("session", "")
        self.workdir = task.get("workdir", "/app")
        limits = task.get("limits") or {}
        self.agent_timeout_sec = limits.get("agent_timeout_sec")
        self.exec_timeout_sec = limits.get("exec_timeout_sec") or 600
        self.max_output_bytes = limits.get("max_output_bytes") or 100_000
        self.mcp_servers = task.get("mcp_servers") or []
        self._ids = itertools.count(1)
        self._pending: dict[str, asyncio.Future] = {}
        self._cancelled = False
        self._reader: asyncio.Task | None = None
        self.final_message = ""

    # -- transport ---------------------------------------------------------

    async def start_reader(self) -> None:
        self._reader = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        try:
            async for raw in self.ws:
                try:
                    msg = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                mtype = msg.get("type")
                if mtype == "cancel":
                    self._cancelled = True
                    for fut in self._pending.values():
                        if not fut.done():
                            fut.set_exception(TaskCancelled(msg.get("reason", "cancel")))
                    self._pending.clear()
                elif mtype == "result":
                    fut = self._pending.pop(str(msg.get("id")), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
        except Exception:
            # Connection went away; wake up anyone still waiting.
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(BridgeError("connection closed"))
            self._pending.clear()

    async def _send(self, payload: dict) -> None:
        await self.ws.send(json.dumps(payload))

    async def call(self, request: dict) -> dict:
        if self._cancelled:
            raise TaskCancelled("task already cancelled")
        rid = str(next(self._ids))
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self._send({**request, "id": rid})
            return await fut
        finally:
            self._pending.pop(rid, None)

    # -- one-way messages ----------------------------------------------------

    async def log(self, text: str) -> None:
        try:
            await self._send({"type": "log", "text": str(text)[:8000]})
        except Exception:
            pass

    async def usage(self, model, input_tokens: int, output_tokens: int,
                    cache_read_tokens: int = 0) -> None:
        try:
            await self._send({
                "type": "usage",
                "model": model,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cache_read_tokens": int(cache_read_tokens),
            })
        except Exception:
            pass

    async def done(self, final_message: str) -> None:
        self.final_message = final_message
        await self._send({"type": "done", "final_message": final_message})

    async def error(self, message: str) -> None:
        await self._send({"type": "error", "message": str(message)[:8000]})

    # -- requests ------------------------------------------------------------

    async def exec(self, command: str, timeout_sec: int | None = None) -> dict:
        req = {"type": "exec", "command": command}
        if timeout_sec is not None:
            req["timeout_sec"] = int(timeout_sec)
        return await self.call(req)

    async def read_file(self, path: str) -> bytes:
        res = await self.call({"type": "read_file", "path": path})
        if not res.get("ok"):
            raise BridgeError(f"read_file {path}: {res.get('error', 'not ok')}")
        return base64.b64decode(res.get("content_b64") or "")

    async def write_file(self, path: str, data: bytes, append: bool = False) -> None:
        # Chunk to stay under the per-call cap; first chunk honours `append`,
        # later chunks always append.
        chunks = [data[i:i + MAX_FILE_CHUNK] for i in range(0, len(data), MAX_FILE_CHUNK)] or [b""]
        for i, chunk in enumerate(chunks):
            res = await self.call({
                "type": "write_file",
                "path": path,
                "content_b64": base64.b64encode(chunk).decode("ascii"),
                "append": bool(append or i > 0),
            })
            if not res.get("ok"):
                raise BridgeError(f"write_file {path}: {res.get('error', 'not ok')}")

    async def http(self, method: str, url: str, headers: dict | None = None,
                   body: bytes = b"", timeout_sec: int | None = None) -> dict:
        req = {
            "type": "http",
            "method": method,
            "url": url,
            "headers": headers or {},
            "body_b64": base64.b64encode(body).decode("ascii"),
        }
        if timeout_sec is not None:
            req["timeout_sec"] = int(timeout_sec)
        res = await self.call(req)
        if res.get("body_b64"):
            res["body"] = base64.b64decode(res["body_b64"])
        else:
            res["body"] = b""
        return res

    @property
    def cancelled(self) -> bool:
        return self._cancelled
