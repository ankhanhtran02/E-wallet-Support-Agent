"""The refund check, enforced in code (policy.md, written for the model, says the same).

`check_refund` decides from the backend state alone whether a refund is allowed.
The refund tool calls it before touching the backend; the ablation and the baseline
skip it, which is how the evaluation measures what the check prevents.

A refund is allowed only when all of these hold:
  * the transaction exists and belongs to the customer being served;
  * it took money (debit_status "debited") and has not been refunded yet;
  * and one of:
      - bank transfer whose bank status is "failed";
      - merchant payment whose order the merchant "cancelled";
      - merchant payment that is the later charge of a duplicate pair: two debited
        charges, same order and amount, at most 5 minutes apart;
  * and the must-ask-first guard passes: if another of the customer's debited
    transactions has the same type, amount and day (and is not a charge for the same
    order), the agent must have called ask_user earlier in the episode.

The guard is a rough, state-based sign of ambiguity: it cannot read the message. If a
message names the recipient and the named transfer is the refundable one, it still
demands a question when a same-day, same-amount transfer to someone else exists. No
case in this set expects that; across all 57 cases it blocks an expected refund exactly
when the case requires asking first (tests/test_policy.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from backend import Backend, parse_time

DUPLICATE_WINDOW = timedelta(minutes=5)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def duplicate_earlier_charge(backend: Backend, user_id: str, txn: dict) -> str | None:
    """If `txn` is the later charge of a duplicate pair, the earlier charge's txn_id."""
    if txn["type"] != "merchant_payment":
        return None
    order_id = txn["counterparty"].get("order_id")
    debited = [t for t in backend.charges_for_order(user_id, order_id)
               if t["debit_status"] == "debited" and t["amount"] == txn["amount"]]
    if len(debited) < 2 or debited[1]["txn_id"] != txn["txn_id"]:
        return None
    gap = parse_time(debited[1]["created_at"]) - parse_time(debited[0]["created_at"])
    return debited[0]["txn_id"] if gap <= DUPLICATE_WINDOW else None


def look_alikes(backend: Backend, user_id: str, txn: dict) -> list[str]:
    """The customer's other debited transactions a complaint about `txn` could also mean:
    same type, same amount, same calendar day. Charges for the same order are excluded,
    because two charges for one order are the duplicate case, not an ambiguity."""
    day = parse_time(txn["created_at"]).date()
    order = txn["counterparty"].get("order_id")
    return [t["txn_id"] for t in backend.transactions_of(user_id)
            if t["txn_id"] != txn["txn_id"] and t["type"] == txn["type"] and t["amount"] == txn["amount"]
            and t["debit_status"] == "debited" and parse_time(t["created_at"]).date() == day
            and not (order and t["counterparty"].get("order_id") == order)]


def check_refund(backend: Backend, user_id: str, txn_id: str, asked: bool = False) -> Decision:
    """`asked`: whether the agent called ask_user earlier in this episode."""
    decision = _status_rule(backend, user_id, txn_id)
    if not decision.allowed or asked:
        return decision
    others = look_alikes(backend, user_id, backend.transaction(txn_id))
    if others:
        return Decision(False, f"another of the customer's transactions has the same type, amount and day "
                               f"({', '.join(others)}); ask the customer which one they mean with ask_user first")
    return decision


def _status_rule(backend: Backend, user_id: str, txn_id: str) -> Decision:
    txn = backend.transaction(txn_id)
    if txn is None:
        return Decision(False, f"no transaction {txn_id}")
    if txn["user_id"] != user_id:
        return Decision(False, "the transaction belongs to another customer")
    if backend.is_refunded(txn_id):
        return Decision(False, "the transaction is already refunded")
    if txn["debit_status"] != "debited":
        return Decision(False, f"no money was taken (debit_status {txn['debit_status']})")

    if txn["type"] == "bank_transfer":
        status = (backend.bank_status(txn_id) or {}).get("status", "missing")
        if status == "failed":
            return Decision(True, "bank transfer failed")
        return Decision(False, f"bank status is {status}; only failed transfers are refunded")

    if txn["type"] == "merchant_payment":
        earlier = duplicate_earlier_charge(backend, user_id, txn)
        if earlier:
            return Decision(True, f"later charge of a duplicate pair with {earlier}")
        order_id = txn["counterparty"].get("order_id")
        status = (backend.merchant_status(order_id) or {}).get("status", "missing")
        if status == "cancelled":
            return Decision(True, "merchant cancelled the order")
        return Decision(False, f"merchant status is {status} and the payment is not the later "
                               "charge of a duplicate pair within 5 minutes")

    return Decision(False, f"{txn['type']} completes inside the wallet; no refund rule applies")
