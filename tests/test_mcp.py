"""A test client lists the 5 tools over MCP (stdio) and calls each one."""
import asyncio
import json
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from conftest import ROOT
from tools import TOOL_NAMES


def payload(result):
    structured = getattr(result, "structured_content", None) or getattr(result, "structuredContent", None)
    if structured:
        return structured.get("result", structured)
    return json.loads(result.content[0].text)


async def session_calls(case):
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "mcp_server.py"), "--case", case["case_id"]],
                                   cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as s:
            await s.initialize()
            names = sorted(t.name for t in (await s.list_tools()).tools)
            t = case["target_txn_id"]
            out = {
                "list_transactions": payload(await s.call_tool("list_transactions", {})),
                "get_status": payload(await s.call_tool("get_status", {"txn_id": t})),
                "ask_user": payload(await s.call_tool("ask_user", {"question": "Giao dịch nào ạ?"})),
                "refund": payload(await s.call_tool("refund", {"txn_id": t, "reason": "test"})),
                "create_ticket": payload(await s.call_tool("create_ticket", {"txn_id": t, "note": "test"})),
            }
            return names, out


def test_mcp_lists_and_calls_all_tools(cases):
    case = cases["C01"]  # pending transfer: refund must be refused
    names, out = asyncio.run(session_calls(case))
    assert names == sorted(TOOL_NAMES)
    assert out["list_transactions"]["ok"] and out["list_transactions"]["transactions"]
    assert out["get_status"]["status"] == "pending"
    assert out["ask_user"]["answer"] == case["ask_user"]["answer"]
    assert out["refund"]["ok"] is False and out["refund"]["blocked_by_policy"] is True
    assert out["create_ticket"]["ok"] is True
