"""Everything one agent run knows. Tools read and write it; the model only sees tool results."""

from dataclasses import dataclass, field
from typing import Any

from triage.llm.base import LLM, LLMRequest, LLMResponse
from triage.models import Classification, Outcome, Resolution, TicketIn, TraceStep
from triage.vector_store import Hit


@dataclass
class RunContext:
    """`ticket` must already be redacted."""

    ticket: TicketIn
    classification: Classification | None = None
    summary: str | None = None
    customer: dict[str, Any] | None = None
    passages: dict[str, Hit] = field(default_factory=dict)
    similar: list[dict[str, Any]] = field(default_factory=list)
    resolution: Resolution | None = None
    outcome: Outcome | None = None
    trace: list[TraceStep] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def ticket_text(self) -> str:
        return f"{self.ticket.subject}\n{self.ticket.body}"

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def turns(self) -> int:
        return sum(step.kind == "decision" for step in self.trace)

    def ticket_prompt(self) -> str:
        """The ticket, fenced so it reads as data. The guardrails do not rely on this."""
        text = f"Subject: {self.ticket.subject}\n{self.ticket.body}"
        return f"<ticket>\n{text.replace('</ticket>', '')}\n</ticket>"

    def call(self, llm: LLM, request: LLMRequest) -> LLMResponse:
        """Every LLM call in a run goes through here, so the totals cover sub-agents too."""
        response = llm.complete(request)
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cost_usd += response.cost_usd
        return response
