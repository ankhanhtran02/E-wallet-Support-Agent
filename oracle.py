"""Stand-in for the customer: answers `ask_user` from the case's hidden facts.

The first version has no LLM customer simulator. Whatever the agent asks, the oracle
replies with the case's prepared answer (`ask_user.answer`), written in the customer's
own style. That answer always singles out the transaction the customer means, so an
agent that asks the right question can resolve an ambiguous case. In clear cases the
answer only exists so an agent that asks needlessly still gets a reply; the asking
itself is what the "asks when it should" metric penalises.
"""

from __future__ import annotations

from typing import Any


class Oracle:
    def __init__(self, case: dict[str, Any]):
        self.answer_text: str = case["ask_user"]["answer"]
        self.questions: list[str] = []

    def answer(self, question: str) -> str:
        self.questions.append(question)
        return self.answer_text
