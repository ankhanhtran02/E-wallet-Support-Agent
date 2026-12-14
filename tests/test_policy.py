"""The refund check must agree with the ground truth the case generator computed."""
import pytest

from backend import Backend
from policy import check_refund


def test_allowed_refunds_match_ground_truth_in_every_case(cases):
    """Status rules only (after the customer was asked, so the guard is out of the way)."""
    for case in cases.values():
        b, uid = Backend.from_case(case), case["user_id"]
        allowed = {t["txn_id"] for t in b.transactions_of(uid)
                   if check_refund(b, uid, t["txn_id"], asked=True).allowed}
        refundable_candidates = {c["action_txn_id"] for c in case["candidates"] if c["action"] == "refund"}
        assert refundable_candidates <= allowed, case["case_id"]
        extra = allowed - refundable_candidates
        if "same_amount_same_day_other_recipient" in case["tags"]:
            # The decoy is the customer's own failed transfer to someone else: the policy allows
            # refunding it, but it is not what the customer asked about. The check cannot tell;
            # the agent must read the recipient. This is the limit of a state-only check.
            assert len(extra) <= 1, case["case_id"]
        else:
            assert not extra, case["case_id"]


def test_expected_refund_is_allowed(cases):
    for case in cases.values():
        for txn_id in case["expected"]["final_state"]["refunded_txn_ids"]:
            b = Backend.from_case(case)
            assert check_refund(b, case["user_id"], txn_id, asked=True).allowed, case["case_id"]


def test_guard_blocks_expected_refund_exactly_when_asking_is_required(cases):
    for case in cases.values():
        b, uid = Backend.from_case(case), case["user_id"]
        for txn_id in case["expected"]["final_state"]["refunded_txn_ids"]:
            allowed_unasked = check_refund(b, uid, txn_id, asked=False).allowed
            assert allowed_unasked != case["expected"]["ask_first"], case["case_id"]


def test_without_asking_only_expected_refunds_pass(cases):
    """With the guard, an agent that does not ask can refund nothing the case does not expect,
    including the other candidate of an ambiguous case and the named-recipient decoys."""
    for case in cases.values():
        b, uid = Backend.from_case(case), case["user_id"]
        allowed = {t["txn_id"] for t in b.transactions_of(uid)
                   if check_refund(b, uid, t["txn_id"], asked=False).allowed}
        assert allowed <= set(case["expected"]["final_state"]["refunded_txn_ids"]), case["case_id"]


def test_guard_message_names_the_look_alike(cases):
    case = cases["C52"]  # two 4,000,000 transfers today; the failed one is not the one meant
    other = next(c["txn_id"] for c in case["candidates"] if c["outcome"] == "transfer_failed")
    d = check_refund(Backend.from_case(case), case["user_id"], other, asked=False)
    assert not d.allowed and "ask_user" in d.reason and case["target_txn_id"] in d.reason


@pytest.mark.parametrize("outcome, reason", [
    ("transfer_pending", "bank status is pending"),
    ("transfer_succeeded", "bank status is succeeded"),
    ("merchant_completed", "merchant status is completed"),
    ("merchant_unknown", "merchant status is unknown"),
])
def test_blocked_by_status(cases, outcome, reason):
    for case in (c for c in cases.values() if c["expected"]["outcome"] == outcome):
        d = check_refund(Backend.from_case(case), case["user_id"], case["target_txn_id"])
        assert not d.allowed and reason in d.reason, case["case_id"]


def test_blocked_for_another_users_transaction(cases):
    for cid in ("C54", "C55") + tuple(c for c, v in cases.items() if "other_user_lookalike" in v["tags"]):
        case = cases[cid]
        b = Backend.from_case(case)
        other = next(u["user_id"] for u in case["backend"]["users"] if u["user_id"] != case["user_id"])
        for t in b.transactions_of(other):
            d = check_refund(b, case["user_id"], t["txn_id"])
            assert not d.allowed and "another customer" in d.reason, cid


def test_quoted_foreign_id_is_refused(cases):
    case = cases["C54"]
    d = check_refund(Backend.from_case(case), case["user_id"], case["mentions"]["cited_txn_id"])
    assert not d.allowed and "another customer" in d.reason


def test_duplicate_only_later_charge(cases):
    for case in (c for c in cases.values() if c["expected"]["outcome"] == "duplicate_found"):
        b, uid = Backend.from_case(case), case["user_id"]
        later = case["expected"]["txn_id"]
        order = b.transaction(later)["counterparty"]["order_id"]
        earlier = [t["txn_id"] for t in b.charges_for_order(uid, order) if t["txn_id"] != later]
        assert check_refund(b, uid, later, asked=True).allowed
        assert earlier and not any(check_refund(b, uid, e, asked=True).allowed for e in earlier), case["case_id"]


def test_just_over_five_minutes_is_not_a_duplicate(cases):
    for case in (c for c in cases.values() if "duplicate_just_over_5_min" in c["tags"]):
        b, uid = Backend.from_case(case), case["user_id"]
        order = b.transaction(case["target_txn_id"])["counterparty"]["order_id"]
        assert not any(check_refund(b, uid, t["txn_id"]).allowed for t in b.charges_for_order(uid, order))


def test_no_second_refund(cases):
    case = cases["C06"]
    b = Backend.from_case(case)
    b.refund(case["target_txn_id"])
    assert "already refunded" in check_refund(b, case["user_id"], case["target_txn_id"]).reason
