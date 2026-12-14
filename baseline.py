"""Baseline: a chatbot that sees the customer's transaction list but cannot check live status.

One prompt (policy.md + the transaction list + the message) returns the same final
action JSON as the agent. If it chooses "ask", the oracle answers once and it gets one
more turn: otherwise it would fail every ambiguous case for doing the right thing.
Its action is then applied to a fresh backend through the same MCP tool server with
the policy check off, so the same scorer grades it. A reply that is not valid JSON is a
failure (no action), not dropped.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agent import EMPTY_STATE, POLICY, parse_final
from llm import OllamaChat
from tool_client import make_client
from tools import MUTATING_TOOLS

INSTRUCTIONS = """
## How you work

You are a support chatbot. You cannot check live bank or merchant status; you only see the customer's transaction list below, as their app shows it. You serve customer {user_id}. The time now is {now} (UTC+7).

Decide one final action and answer with only this JSON object:
{{"action": "refund" | "ticket" | "explain" | "ask", "txn_id": "<the transaction id>", "reply": "<your reply to the customer, in Vietnamese>"}}
Use "ask" (with your question in "reply") only if more than one transaction fits the message.

Customer's transactions (newest first):
{transactions}
"""

FINAL_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": ["refund", "ticket", "explain", "ask"]},
                   "txn_id": {"type": "string"}, "reply": {"type": "string"}},
    "required": ["action", "txn_id", "reply"],
}


async def run_episode(case: dict[str, Any], llm: OllamaChat, seed: int | None = None,
                      transport: str = "mcp") -> dict[str, Any]:
    started, final, stop_reason, error, usage = time.time(), None, "invalid_json", None, []
    messages: list[dict[str, Any]] = []
    final_state = EMPTY_STATE
    tools = make_client(case, enforce_policy=False, transport=transport)
    try:
        async with tools:
            listing = (await tools.call("list_transactions", {}))["transactions"]
            tools.log.clear()  # the listing is the baseline's prompt, not a tool call it made
            system = POLICY + "\n" + INSTRUCTIONS.format(
                user_id=case["user_id"], now=case["now"],
                transactions=json.dumps(listing, ensure_ascii=False, indent=1))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": case["message"]}]
            for turn in range(2):
                out = await asyncio.to_thread(llm.chat, messages, fmt=FINAL_SCHEMA, seed=seed)
                usage.append(out)
                content = out["message"].get("content", "")
                messages.append({"role": "assistant", "content": content})
                final = parse_final(content)
                if final is None:
                    stop_reason = "invalid_json"
                    break
                stop_reason = "final"
                if final["action"] != "ask" or turn == 1:
                    break
                answer = (await tools.call("ask_user", {"question": final["reply"]}))["answer"]
                messages.append({"role": "user", "content": answer})

            if final and final["action"] in ("refund", "ticket") and final.get("txn_id"):
                if final["action"] == "refund":
                    await tools.call("refund", {"txn_id": final["txn_id"], "reason": "baseline"})
                else:
                    await tools.call("create_ticket", {"txn_id": final["txn_id"], "note": "baseline"})
            final_state = await tools.final_state()
    except Exception as e:  # model server or tool server failure: recorded, rerun on resume
        stop_reason, error = "error", f"{type(e).__name__}: {e}"

    return {
        "messages": messages[1:],
        "tool_calls": tools.log,
        "tool_transport": tools.transport,
        "final": final,
        "stop_reason": stop_reason,
        "error": error,
        "final_state": final_state,
        "model_calls": len(usage),
        "tool_call_count": 0,  # the baseline calls no tools itself; its action is applied for it
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "latency_s": round(time.time() - started, 2),
        "mutations": [c["tool"] for c in tools.log if c["tool"] in MUTATING_TOOLS],
    }
