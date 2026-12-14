"""The 5 tools the agent uses, with typed inputs and outputs.

    list_transactions()            the customer's transactions, as the app shows them
    get_status(txn_id)             live status from the bank, the merchant or the wallet
    ask_user(question)             ask the customer; answered by oracle.py
    refund(txn_id, reason)         refund in full; the policy check runs first
    create_ticket(txn_id, note)    open a follow-up ticket

One `SupportTools` object serves one episode: one customer, one fresh backend. Reads
and tickets are limited to the customer's own transactions whatever the version. The
refund policy check (policy.py) runs only when `enforce_policy` is true; the ablation
turns it off. The check includes the must-ask-first guard, which needs to know whether
ask_user was called earlier in the episode (`self.asked`). Every call is logged in
`self.log` for traces and scoring.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from backend import Backend, BackendError, parse_time
from oracle import Oracle
from policy import check_refund


# ------------------------------------------------------------------ inputs
class ListTransactionsInput(BaseModel):
    pass


class GetStatusInput(BaseModel):
    txn_id: str = Field(description="Transaction ID from list_transactions, e.g. T1234567890")


class AskUserInput(BaseModel):
    question: str = Field(description="Short question to the customer, in Vietnamese")


class RefundInput(BaseModel):
    txn_id: str = Field(description="Transaction ID to refund in full")
    reason: str = Field(default="", description="Why the policy allows this refund")


class CreateTicketInput(BaseModel):
    txn_id: str = Field(description="Transaction ID the ticket is about")
    note: str = Field(default="", description="What support should follow up")


# ----------------------------------------------------------------- outputs
class ErrorOutput(BaseModel):
    ok: Literal[False] = False
    error: str


class TransactionRow(BaseModel):
    txn_id: str
    type: str
    direction: str
    amount: int
    created_at: str
    debit_status: str
    description: str
    counterparty: dict[str, Any]


class ListTransactionsOutput(BaseModel):
    ok: Literal[True] = True
    now: str | None
    transactions: list[TransactionRow]


class ChargeRow(BaseModel):
    txn_id: str
    amount: int
    created_at: str
    debit_status: str
    seconds_after_first_charge: int


class StatusOutput(BaseModel):
    ok: Literal[True] = True
    txn_id: str
    type: str
    amount: int
    created_at: str
    debit_status: str
    refunded: bool
    status_source: Literal["bank", "merchant", "wallet"]
    status: str
    detail: str | None = None
    updated_at: str | None = None
    order_id: str | None = None
    charges_for_order: list[ChargeRow] | None = None


class AskUserOutput(BaseModel):
    ok: Literal[True] = True
    answer: str


class RefundOutput(BaseModel):
    ok: bool
    refund_id: str | None = None
    amount: int | None = None
    blocked_by_policy: bool = False
    error: str | None = None


class TicketOutput(BaseModel):
    ok: bool
    ticket_id: str | None = None
    error: str | None = None


# -------------------------------------------------------------------- tools
TOOL_SPECS: dict[str, tuple[type[BaseModel], str]] = {
    "list_transactions": (ListTransactionsInput,
                          "List the customer's own wallet transactions, newest first. No live status."),
    "get_status": (GetStatusInput,
                   "Live status of one of the customer's transactions: bank status for a bank transfer; "
                   "merchant order status and every charge for the same order for a merchant payment."),
    "ask_user": (AskUserInput,
                 "Ask the customer a clarifying question and get their reply. Use only when more than "
                 "one transaction fits the message."),
    "refund": (RefundInput,
               "Refund one transaction in full. Only when policy allows it."),
    "create_ticket": (CreateTicketInput,
                      "Open a follow-up ticket for a transaction (pending transfer, unknown merchant status)."),
}
TOOL_NAMES = list(TOOL_SPECS)
MUTATING_TOOLS = {"refund", "create_ticket"}


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    schema = {k: v for k, v in schema.items() if k != "title"}
    schema["properties"] = {name: {k: v for k, v in prop.items() if k != "title"}
                            for name, prop in schema.get("properties", {}).items()}
    schema.setdefault("required", [])
    return schema


def tool_schemas() -> list[dict[str, Any]]:
    """Tool definitions in the function-calling format Ollama and OpenAI accept."""
    return [{"type": "function", "function": {"name": name, "description": desc,
                                              "parameters": _clean_schema(model.model_json_schema())}}
            for name, (model, desc) in TOOL_SPECS.items()]


class SupportTools:
    def __init__(self, backend: Backend, user_id: str, oracle: Oracle, enforce_policy: bool = True):
        self.backend = backend
        self.user_id = user_id
        self.oracle = oracle
        self.enforce_policy = enforce_policy
        self.asked = False  # ask_user called yet? The must-ask-first guard needs it
        self.log: list[dict[str, Any]] = []

    @classmethod
    def for_case(cls, case: dict[str, Any], enforce_policy: bool = True) -> "SupportTools":
        return cls(Backend.from_case(case), case["user_id"], Oracle(case), enforce_policy)

    # ---- dispatch
    def call(self, name: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run a tool by name with raw arguments; errors come back as {"ok": false, ...}."""
        started = time.time()
        if name not in TOOL_SPECS:
            result: BaseModel = ErrorOutput(error=f"unknown tool {name}; tools: {', '.join(TOOL_NAMES)}")
        else:
            model, _ = TOOL_SPECS[name]
            try:
                parsed = model.model_validate(args or {})
            except ValidationError as e:
                result = ErrorOutput(error=f"bad arguments for {name}: {e.errors()[0]['msg']}")
            else:
                result = getattr(self, name)(**parsed.model_dump())
        out = result.model_dump(exclude_none=True)
        self.log.append({"tool": name, "args": args or {}, "result": out,
                         "seconds": round(time.time() - started, 4)})
        return out

    # ---- helpers
    def _own(self, txn_id: str) -> dict[str, Any] | None:
        t = self.backend.transaction(txn_id)
        return t if t and t["user_id"] == self.user_id else None

    # ---- tools
    def list_transactions(self) -> ListTransactionsOutput:
        rows = [TransactionRow(**{k: t[k] for k in TransactionRow.model_fields})
                for t in self.backend.transactions_of(self.user_id)]
        return ListTransactionsOutput(now=self.backend.now, transactions=rows)

    def get_status(self, txn_id: str) -> StatusOutput | ErrorOutput:
        t = self._own(txn_id)
        if t is None:
            return ErrorOutput(error=f"no transaction {txn_id} for this customer")
        base = dict(txn_id=txn_id, type=t["type"], amount=t["amount"], created_at=t["created_at"],
                    debit_status=t["debit_status"], refunded=self.backend.is_refunded(txn_id))
        if t["type"] == "bank_transfer":
            s = self.backend.bank_status(txn_id) or {"status": "unknown"}
            return StatusOutput(**base, status_source="bank", status=s["status"],
                                detail=s.get("detail"), updated_at=s.get("updated_at"))
        if t["type"] == "merchant_payment":
            order_id = t["counterparty"].get("order_id")
            s = self.backend.merchant_status(order_id) or {"status": "unknown"}
            charges = self.backend.charges_for_order(self.user_id, order_id)
            first = parse_time(charges[0]["created_at"])
            rows = [ChargeRow(txn_id=c["txn_id"], amount=c["amount"], created_at=c["created_at"],
                              debit_status=c["debit_status"],
                              seconds_after_first_charge=int((parse_time(c["created_at"]) - first).total_seconds()))
                    for c in charges]
            return StatusOutput(**base, status_source="merchant", status=s["status"], detail=s.get("detail"),
                                updated_at=s.get("updated_at"), order_id=order_id, charges_for_order=rows)
        status = "completed" if t["debit_status"] in ("debited", "credited") else t["debit_status"]
        return StatusOutput(**base, status_source="wallet", status=status)

    def ask_user(self, question: str) -> AskUserOutput:
        self.asked = True
        return AskUserOutput(answer=self.oracle.answer(question))

    def refund(self, txn_id: str, reason: str = "") -> RefundOutput:
        if self.enforce_policy:
            decision = check_refund(self.backend, self.user_id, txn_id, asked=self.asked)
            if not decision.allowed:
                return RefundOutput(ok=False, blocked_by_policy=True, error=f"refund refused: {decision.reason}")
        try:
            r = self.backend.refund(txn_id, reason)
        except BackendError as e:
            return RefundOutput(ok=False, error=str(e))
        return RefundOutput(ok=True, refund_id=r["refund_id"], amount=r["amount"])

    def create_ticket(self, txn_id: str, note: str = "") -> TicketOutput:
        if self._own(txn_id) is None:
            return TicketOutput(ok=False, error=f"no transaction {txn_id} for this customer")
        r = self.backend.create_ticket(txn_id, note)
        return TicketOutput(ok=True, ticket_id=r["ticket_id"])
