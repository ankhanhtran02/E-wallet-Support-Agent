import pytest

from backend import Backend, BackendError


def test_fresh_copy_per_case(cases):
    case = cases["C06"]
    a, b = Backend.from_case(case), Backend.from_case(case)
    a.refund(case["target_txn_id"])
    assert a.final_state()["refunded_txn_ids"] == [case["target_txn_id"]]
    assert b.final_state() == {"refunded_txn_ids": [], "ticket_txn_ids": []}
    assert case["backend"]["refunds"] == []  # the case itself is never mutated


def test_integrity_errors(cases):
    case = cases["C06"]
    b = Backend.from_case(case)
    b.refund(case["target_txn_id"])
    with pytest.raises(BackendError, match="already refunded"):
        b.refund(case["target_txn_id"])
    with pytest.raises(BackendError, match="unknown"):
        b.refund("T0000000000")


def test_not_debited_cannot_be_refunded(cases):
    case = cases["C37"]  # first payment attempt never debited
    b = Backend.from_case(case)
    attempt = next(t for t in b.transactions_of(case["user_id"]) if t["debit_status"] == "not_debited")
    with pytest.raises(BackendError, match="no money"):
        b.refund(attempt["txn_id"])


def test_transactions_of_is_own_and_newest_first(cases):
    case = cases["C08"]
    rows = Backend.from_case(case).transactions_of(case["user_id"])
    assert rows and all(t["user_id"] == case["user_id"] for t in rows)
    assert [t["created_at"] for t in rows] == sorted((t["created_at"] for t in rows), reverse=True)
