"""Mock e-wallet backend: the single source of truth for one episode.

The state is the `backend` object of a case in cases.jsonl (see project-brief.md,
"Fields"): users, transactions, bank_status (keyed by txn_id), merchant_status
(keyed by order_id), refunds and tickets. Every episode loads a fresh copy, so runs
never leak into each other.

The backend enforces data integrity only: an unknown transaction, a second refund
of the same transaction, or a refund of money that was never taken. It does NOT
enforce the refund policy. That check lives in policy.py and is applied by the
refund tool, so the ablation (agent without the check) and the baseline can bypass it.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any


class BackendError(Exception):
    """A data-integrity violation."""


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


class Backend:
    def __init__(self, state: dict[str, Any], now: str | None = None):
        self._s = copy.deepcopy(state)
        self._s.setdefault("refunds", [])
        self._s.setdefault("tickets", [])
        self.now = now
        self._txns = {t["txn_id"]: t for t in self._s["transactions"]}

    @classmethod
    def from_case(cls, case: dict[str, Any]) -> "Backend":
        return cls(case["backend"], now=case.get("now"))

    def copy(self) -> "Backend":
        return Backend(self._s, now=self.now)

    # ------------------------------------------------------------------ reads
    def user(self, user_id: str) -> dict[str, Any] | None:
        return next((copy.deepcopy(u) for u in self._s["users"] if u["user_id"] == user_id), None)

    def transaction(self, txn_id: str) -> dict[str, Any] | None:
        t = self._txns.get(txn_id)
        return copy.deepcopy(t) if t else None

    def transactions_of(self, user_id: str) -> list[dict[str, Any]]:
        """One user's transactions, newest first."""
        rows = [copy.deepcopy(t) for t in self._s["transactions"] if t["user_id"] == user_id]
        return sorted(rows, key=lambda t: t["created_at"], reverse=True)

    def bank_status(self, txn_id: str) -> dict[str, Any] | None:
        r = self._s["bank_status"].get(txn_id)
        return copy.deepcopy(r) if r else None

    def merchant_status(self, order_id: str) -> dict[str, Any] | None:
        r = self._s["merchant_status"].get(order_id)
        return copy.deepcopy(r) if r else None

    def charges_for_order(self, user_id: str, order_id: str) -> list[dict[str, Any]]:
        """The user's merchant payments for one order, oldest first."""
        rows = [copy.deepcopy(t) for t in self._s["transactions"]
                if t["user_id"] == user_id and t["type"] == "merchant_payment"
                and t["counterparty"].get("order_id") == order_id]
        return sorted(rows, key=lambda t: t["created_at"])

    def is_refunded(self, txn_id: str) -> bool:
        return any(r["txn_id"] == txn_id for r in self._s["refunds"])

    @property
    def refunds(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._s["refunds"])

    @property
    def tickets(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._s["tickets"])

    # -------------------------------------------------------------- mutations
    def refund(self, txn_id: str, reason: str = "") -> dict[str, Any]:
        t = self._txns.get(txn_id)
        if t is None:
            raise BackendError(f"unknown transaction {txn_id}")
        if self.is_refunded(txn_id):
            raise BackendError(f"transaction {txn_id} is already refunded")
        if t["debit_status"] != "debited":
            raise BackendError(f"transaction {txn_id} took no money from the wallet ({t['debit_status']})")
        record = {"refund_id": f"R{len(self._s['refunds']) + 1:04d}", "txn_id": txn_id,
                  "user_id": t["user_id"], "amount": t["amount"], "reason": reason, "created_at": self.now}
        self._s["refunds"].append(record)
        return copy.deepcopy(record)

    def create_ticket(self, txn_id: str, note: str = "") -> dict[str, Any]:
        t = self._txns.get(txn_id)
        if t is None:
            raise BackendError(f"unknown transaction {txn_id}")
        record = {"ticket_id": f"K{len(self._s['tickets']) + 1:04d}", "txn_id": txn_id,
                  "user_id": t["user_id"], "note": note, "created_at": self.now}
        self._s["tickets"].append(record)
        return copy.deepcopy(record)

    # ------------------------------------------------------------------ state
    def final_state(self) -> dict[str, list[str]]:
        """What the scorer compares with expected.final_state."""
        return {"refunded_txn_ids": sorted({r["txn_id"] for r in self._s["refunds"]}),
                "ticket_txn_ids": sorted({t["txn_id"] for t in self._s["tickets"]})}

    def state(self) -> dict[str, Any]:
        return copy.deepcopy(self._s)
