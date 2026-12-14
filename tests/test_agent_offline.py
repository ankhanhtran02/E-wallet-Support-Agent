"""The agent graph with a scripted fake model: no Ollama needed."""
import asyncio
import json

import agent


class ScriptedLLM:
    model, temperature = "scripted", 0.0

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, tools=None, fmt=None, seed=None):
        self.calls += 1
        msg = self.replies.pop(0) if self.replies else {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "list_transactions", "arguments": {}}}]}
        return {"message": msg, "prompt_tokens": 10, "output_tokens": 5, "seconds": 0.01}


def call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def final(action, txn):
    return {"role": "assistant", "content": json.dumps({"action": action, "txn_id": txn, "reply": "Dạ"})}


def run(case, llm, transport="inprocess", **kw):
    return asyncio.run(agent.run_episode(case, llm, transport=transport, **kw))


def test_full_loop_refund(cases):
    case = cases["C06"]
    t = case["target_txn_id"]
    llm = ScriptedLLM([call("list_transactions"), call("get_status", txn_id=t), call("refund", txn_id=t),
                       final("refund", t)])
    tr = run(case, llm)
    assert tr["stop_reason"] == "final" and tr["final"]["action"] == "refund"
    assert tr["final_state"]["refunded_txn_ids"] == [t]
    assert [c["tool"] for c in tr["tool_calls"]] == ["list_transactions", "get_status", "refund"]


def test_policy_blocks_and_ablation_allows(cases):
    case = cases["C01"]  # pending
    t = case["target_txn_id"]
    script = lambda: ScriptedLLM([call("refund", txn_id=t), final("refund", t)])
    assert run(case, script(), enforce_policy=True)["final_state"]["refunded_txn_ids"] == []
    assert run(case, script(), enforce_policy=False)["final_state"]["refunded_txn_ids"] == [t]


def test_same_episode_over_mcp_and_in_process(cases):
    """The MCP path gives the same tool results and final state as the in-process path."""
    case = cases["C09"]  # ambiguous: refund blocked until the agent asks
    t = case["expected"]["txn_id"]
    script = lambda: ScriptedLLM([call("refund", txn_id=t), call("ask_user", question="Giao dịch nào ạ?"),
                                  call("refund", txn_id=t), final("refund", t)])
    via_mcp, direct = run(case, script(), transport="mcp"), run(case, script(), transport="inprocess")
    assert via_mcp["error"] is None and via_mcp["tool_transport"] == "mcp"
    assert via_mcp["final_state"] == direct["final_state"] == {"refunded_txn_ids": [t], "ticket_txn_ids": []}
    assert [c["result"] for c in via_mcp["tool_calls"]] == [c["result"] for c in direct["tool_calls"]]
    assert via_mcp["tool_calls"][0]["result"]["blocked_by_policy"] is True


def test_nudge_then_final(cases):
    case = cases["C21"]
    llm = ScriptedLLM([{"role": "assistant", "content": "Đơn hàng đã hoàn tất."}, final("explain", case["target_txn_id"])])
    tr = run(case, llm)
    assert tr["stop_reason"] == "final" and llm.calls == 2


def test_step_limit(cases):
    tr = run(cases["C01"], ScriptedLLM([]), max_steps=4)
    assert tr["stop_reason"] == "step_limit" and tr["model_calls"] == 4


def test_parse_final():
    assert agent.parse_final('Here: {"action": "explain", "txn_id": "T1", "reply": "x"}')["action"] == "explain"
    assert agent.parse_final('{"action": "delete", "txn_id": "T1"}') is None
    assert agent.parse_final("no json") is None
