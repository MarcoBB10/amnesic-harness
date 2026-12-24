"""Minimal MCP client over the bridge's ``http`` request.

Task MCP servers speak Streamable HTTP JSON-RPC and are reachable only from
inside the task container, so every call is relayed through the evaluator.
This client implements just the handshake (``initialize`` +
``notifications/initialized``), ``tools/list`` and ``tools/call``, and
tolerates JSON or SSE replies.
"""

from __future__ import annotations

import json


class McpError(Exception):
    pass


class McpClient:
    def __init__(self, session, server: dict):
        self.session = session
        self.name = server.get("name", "mcp")
        self.url = server.get("url", "")
        self._session_id: str | None = None
        self._protocol_version: str | None = None
        self._next_id = 1
        self.tools: list[dict] = []

    async def _rpc(self, method: str, params: dict | None = None,
                   notification: bool = False) -> dict:
        payload: dict = {"jsonrpc": "2.0", "method": method}
        if not notification:
            payload["id"] = self._next_id
            self._next_id += 1
        if params is not None:
            payload["params"] = params
        headers = {"Accept": "application/json, text/event-stream",
                   "Content-Type": "application/json"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        if self._protocol_version:
            headers["MCP-Protocol-Version"] = self._protocol_version
        res = await self.session.http("POST", self.url, headers=headers,
                                      body=json.dumps(payload).encode("utf-8"))
        sid = (res.get("headers") or {}).get("mcp-session-id") or \
            (res.get("headers") or {}).get("Mcp-Session-Id")
        if sid:
            self._session_id = sid
        if notification:
            return {}
        body = res.get("body", b"").decode("utf-8", "replace")
        data = self._parse_body(body)
        if "error" in data:
            raise McpError(f"{method}: {data['error']}")
        return data.get("result", {})

    @staticmethod
    def _parse_body(body: str) -> dict:
        body = body.strip()
        if not body:
            return {}
        if body.startswith("{"):
            return json.loads(body)
        # SSE: take the last data: line that parses as JSON.
        out: dict = {}
        for line in body.splitlines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk:
                    try:
                        out = json.loads(chunk)
                    except ValueError:
                        pass
        return out

    async def connect(self) -> list[dict]:
        result = await self._rpc("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "arnes-verificador", "version": "0.1"},
        })
        self._protocol_version = result.get("protocolVersion") or "2025-03-26"
        await self._rpc("notifications/initialized", notification=True)
        listing = await self._rpc("tools/list", {})
        self.tools = listing.get("tools", [])
        return self.tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        result = await self._rpc("tools/call", {"name": name, "arguments": arguments})
        parts = []
        for item in result.get("content", []):
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append(json.dumps(item))
        text = "\n".join(parts)
        if result.get("isError"):
            raise McpError(text or f"tool {name} failed")
        return text
