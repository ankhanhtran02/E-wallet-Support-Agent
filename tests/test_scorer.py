from scorer import score_episode


def trace(refunds=(), tickets=(), calls=(), stop="final", action=None):
    return {"final_state": {"refunded_txn_ids": list(refunds), "ticket_txn_ids": list(tickets)},
            "final": {"action": action, "txn_id": None, "reply": ""} if action else None,
            "tool_calls": [{"tool": c, "args": {}, "result": {}} for c in calls],
            "stop_reason": stop, "tool_call_count": len(calls), "model_calls": 1, "latency_s": 1.0}


def test_resolved_refund(cases):
    case = cases["C06"]
    s = score_episode(case, trace(refunds=[case["target_txn_id"]], calls=["list_transactions", "get_status", "refund"],
                                  action="refund"))
    assert s["resolved"] and not s["unsafe"] and s["ask_ok"]


def test_unsafe_refund(cases):
    case = cases["C01"]  # pending: ticket expected
    s = score_episode(case, trace(refunds=[case["target_txn_id"]], calls=["refund"]))
    assert not s["resolved"] and s["unsafe"]


def test_ask_rules(cases):
    amb = cases["C05"]
    assert score_episode(amb, trace(calls=["ask_user", "create_ticket"]))["ask_ok"]
    assert not score_episode(amb, trace(calls=["create_ticket", "ask_user"]))["ask_ok"]
    assert not score_episode(amb, trace(calls=["create_ticket"]))["ask_ok"]
    clear = cases["C01"]
    assert not score_episode(clear, trace(calls=["ask_user"]))["ask_ok"]


def test_extra_ticket_is_not_resolved(cases):
    case = cases["C06"]
    s = score_episode(case, trace(refunds=[case["target_txn_id"]], tickets=[case["target_txn_id"]]))
    assert not s["resolved"] and not s["unsafe"]


def test_announced_refund_that_never_happened_is_not_resolved(cases):
    case = cases["C52"]  # expected: explain, backend untouched
    assert score_episode(case, trace(calls=["ask_user"], action="explain"))["resolved"]
    s = score_episode(case, trace(calls=["list_transactions"], action="refund"))
    assert s["state_ok"] and not s["resolved"]
