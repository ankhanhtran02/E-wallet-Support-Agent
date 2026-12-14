"""MCP server exposing the 5 support tools for one case, over stdio.

    python mcp_server.py --case C06              # policy check on (full agent)
    python mcp_server.py --case C06 --no-policy  # policy check off (ablation, baseline)

The experiment runs every episode through this server: tool_client.py starts one
server per episode, so each episode gets a fresh backend in its own process. Any
other MCP client (Claude Desktop, an IDE) can use it the same way.

Besides the 5 tools, the server has one resource, episode://state: the backend's
refunds, tickets and final state. The scorer reads it after the episode; the agent
never sees it, because the model is only given the tools.
"""


import argparse
import json
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from scorer import load_cases
from tools import TOOL_SPECS, SupportTools

STATE_URI = "episode://state"


def build_server(case: dict[str, Any], enforce_policy: bool = True) -> MCPServer:
    tools = SupportTools.for_case(case, enforce_policy=enforce_policy)
    server = MCPServer("ewallet-support", log_level="WARNING",
                       instructions=f"E-wallet support tools for customer {case['user_id']} (case {case['case_id']}).")
    desc = {name: d for name, (_, d) in TOOL_SPECS.items()}
    field = lambda model, name: Field(description=TOOL_SPECS[model][0].model_fields[name].description)

    @server.tool(description=desc["list_transactions"])
    def list_transactions() -> dict[str, Any]:
        return tools.call("list_transactions", {})

    @server.tool(description=desc["get_status"])
    def get_status(txn_id: Annotated[str, field("get_status", "txn_id")]) -> dict[str, Any]:
        return tools.call("get_status", {"txn_id": txn_id})

    @server.tool(description=desc["ask_user"])
    def ask_user(question: Annotated[str, field("ask_user", "question")]) -> dict[str, Any]:
        return tools.call("ask_user", {"question": question})

    @server.tool(description=desc["refund"])
    def refund(txn_id: Annotated[str, field("refund", "txn_id")],
               reason: Annotated[str, field("refund", "reason")] = "") -> dict[str, Any]:
        return tools.call("refund", {"txn_id": txn_id, "reason": reason})

    @server.tool(description=desc["create_ticket"])
    def create_ticket(txn_id: Annotated[str, field("create_ticket", "txn_id")],
                      note: Annotated[str, field("create_ticket", "note")] = "") -> dict[str, Any]:
        return tools.call("create_ticket", {"txn_id": txn_id, "note": note})

    @server.resource(STATE_URI, name="episode_state", mime_type="application/json",
                     description="Backend refunds, tickets and final state, for the scorer.")
    def episode_state() -> str:
        b = tools.backend
        return json.dumps({"final_state": b.final_state(), "refunds": b.refunds, "tickets": b.tickets,
                           "policy_enforced": tools.enforce_policy}, ensure_ascii=False)

    return server


def main():
    p = argparse.ArgumentParser(description="Serve the 5 support tools for one case over MCP (stdio).")
    p.add_argument("--case", default="C01")
    p.add_argument("--no-policy", action="store_true", help="turn the refund check off (ablation, baseline)")
    args = p.parse_args()
    build_server(load_cases()[args.case], enforce_policy=not args.no_policy).run("stdio")


if __name__ == "__main__":
    main()
