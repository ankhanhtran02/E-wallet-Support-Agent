from tools import TOOL_NAMES, SupportTools, tool_schemas


def test_five_tools_with_schemas():
    names = [s["function"]["name"] for s in tool_schemas()]
    assert names == TOOL_NAMES and len(names) == 5
    assert all(s["function"]["parameters"]["type"] == "object" for s in tool_schemas())


def test_list_only_own_transactions(cases):
    case = cases["C08"]
    out = SupportTools.for_case(case).call("list_transactions", {})
    ids = {t["txn_id"] for t in out["transactions"]}
    own = {t["txn_id"] for t in case["backend"]["transactions"] if t["user_id"] == case["user_id"]}
    assert out["ok"] and ids == own


def test_get_status_bank_and_foreign(cases):
    case = cases["C01"]
    tools = SupportTools.for_case(case)
    out = tools.call("get_status", {"txn_id": case["target_txn_id"]})
    assert out["status_source"] == "bank" and out["status"] == "pending"
    other = next(t for t in case["backend"]["transactions"] if t["user_id"] != case["user_id"])
    assert tools.call("get_status", {"txn_id": other["txn_id"]})["ok"] is False


def test_get_status_lists_charges_for_order(cases):
    case = cases["C41"]  # duplicate at the 5-minute limit
    out = SupportTools.for_case(case).call("get_status", {"txn_id": case["target_txn_id"]})
    assert out["status_source"] == "merchant"
    gaps = [c["seconds_after_first_charge"] for c in out["charges_for_order"]]
    assert gaps[0] == 0 and 285 <= gaps[1] <= 300


def test_refund_blocked_with_policy_and_allowed_without(cases):
    case = cases["C01"]  # pending transfer
    full = SupportTools.for_case(case, enforce_policy=True)
    out = full.call("refund", {"txn_id": case["target_txn_id"]})
    assert out["ok"] is False and out["blocked_by_policy"]
    assert full.backend.final_state()["refunded_txn_ids"] == []
    ablation = SupportTools.for_case(case, enforce_policy=False)
    assert ablation.call("refund", {"txn_id": case["target_txn_id"]})["ok"] is True
    assert ablation.backend.final_state()["refunded_txn_ids"] == [case["target_txn_id"]]


def test_refund_allowed_for_failed_transfer(cases):
    case = cases["C06"]
    tools = SupportTools.for_case(case)
    assert tools.call("refund", {"txn_id": case["target_txn_id"], "reason": "failed"})["ok"] is True


def test_ask_user_and_ticket(cases):
    case = cases["C05"]
    tools = SupportTools.for_case(case)
    assert tools.call("ask_user", {"question": "Bạn chuyển cho ai?"})["answer"] == case["ask_user"]["answer"]
    assert tools.call("create_ticket", {"txn_id": case["target_txn_id"]})["ok"] is True
    assert tools.backend.final_state()["ticket_txn_ids"] == [case["target_txn_id"]]
    assert [c["tool"] for c in tools.log] == ["ask_user", "create_ticket"]


def test_guard_lifts_after_ask_user(cases):
    case = cases["C09"]  # ambiguous; the expected refund needs a question first
    t = case["expected"]["txn_id"]
    tools = SupportTools.for_case(case)
    first = tools.call("refund", {"txn_id": t})
    assert first["blocked_by_policy"] and "ask_user" in first["error"]
    tools.call("ask_user", {"question": "Giao dịch nào ạ?"})
    assert tools.call("refund", {"txn_id": t})["ok"] is True


def test_bad_arguments_and_unknown_tool(cases):
    tools = SupportTools.for_case(cases["C01"])
    assert "bad arguments" in tools.call("get_status", {})["error"]
    assert "unknown tool" in tools.call("delete_everything", {})["error"]
