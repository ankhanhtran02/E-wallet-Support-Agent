"""How the agent and the baseline reach the 5 tools.

    MCPToolClient        the default: starts mcp_server.py for the case as a subprocess and
                         talks MCP over stdio. Tool schemas come from the server's list_tools,
                         calls go through call_tool, and the final backend state is read from
                         the server's episode://state resource after the episode.
    InProcessToolClient  calls the same SupportTools in this process. Faster; used by the
                         unit tests and to check that both paths give the same results.

Both log every call (tool, arguments, result, seconds) in `self.log` for the trace.
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from tools import SupportTools, tool_schemas

ROOT = Path(__file__).resolve().parent
STATE_URI = "episode://state"


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    schema = {k: v for k, v in schema.items() if k != "title"}
    schema["properties"] = {name: {k: v for k, v in prop.items() if k != "title"}
                            for name, prop in schema.get("properties", {}).items()}
    schema.setdefault("type", "object")
    schema.setdefault("required", [])
    return schema


class InProcessToolClient:
    transport = "inprocess"

    def __init__(self, case: dict[str, Any], enforce_policy: bool = True):
        self.tools = SupportTools.for_case(case, enforce_policy=enforce_policy)
        self.schemas = tool_schemas()
        self.log: list[dict[str, Any]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.time()
        result = self.tools.call(name, args)
        self.log.append({"tool": name, "args": args, "result": result, "seconds": round(time.time() - started, 4)})
        return result

    async def final_state(self) -> dict[str, list[str]]:
        return self.tools.backend.final_state()


class MCPToolClient:
    transport = "mcp"

    def __init__(self, case: dict[str, Any], enforce_policy: bool = True):
        args = [str(ROOT / "mcp_server.py"), "--case", case["case_id"]]
        if not enforce_policy:
            args.append("--no-policy")
        self.params = StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT))
        self.schemas: list[dict[str, Any]] = []
        self.log: list[dict[str, Any]] = []
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        errlog = self._stack.enter_context(open(os.devnull, "w"))
        read, write = await self._stack.enter_async_context(stdio_client(self.params, errlog=errlog))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        listed = await self.session.list_tools()
        self.schemas = [{"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                          "parameters": _clean_schema(t.input_schema)}}
                        for t in listed.tools]
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()
        return False

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        started = time.time()
        try:
            res = await self.session.call_tool(name, args)
            if res.structured_content:
                result = res.structured_content.get("result", res.structured_content)
            else:
                text = res.content[0].text if res.content else ""
                try:
                    result = json.loads(text)
                except json.JSONDecodeError:
                    result = {"ok": False, "error": text or "empty tool result"}
            if res.is_error and isinstance(result, dict):
                result = {"ok": False, "error": result.get("error") or str(result)}
        except Exception as e:  # a bad call must not end the episode
            result = {"ok": False, "error": f"tool call failed: {e}"}
        self.log.append({"tool": name, "args": args, "result": result, "seconds": round(time.time() - started, 4)})
        return result

    async def final_state(self) -> dict[str, list[str]]:
        res = await self.session.read_resource(STATE_URI)
        return json.loads(res.contents[0].text)["final_state"]


def make_client(case: dict[str, Any], enforce_policy: bool, transport: str = "mcp"):
    if transport == "mcp":
        return MCPToolClient(case, enforce_policy)
    if transport == "inprocess":
        return InProcessToolClient(case, enforce_policy)
    raise ValueError(f"unknown tool transport {transport!r} (use mcp or inprocess)")
