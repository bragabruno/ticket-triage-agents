"""Data models shared by the agent, the storage layer and the API."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    return datetime.now(UTC)


class Intent(StrEnum):
    ACCOUNT_ACCESS = "account_access"
    BILLING = "billing"
    BUG = "bug"
    FEATURE_REQUEST = "feature_request"
    HOW_TO = "how_to"
    SECURITY = "security"
    OTHER = "other"


class Priority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


class TicketStatus(StrEnum):
    PROCESSING = "processing"
    AUTO_RESOLVED = "auto_resolved"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"


class Action(StrEnum):
    AUTO_RESOLVE = "auto_resolve"
    ROUTE_TO_QUEUE = "route_to_queue"


class TicketIn(BaseModel):
    """What a customer submits."""

    customer_id: str = Field(min_length=1, max_length=64)
    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1, max_length=10_000)


# --- Structured outputs. An LLM reply that does not validate is never used. ---


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Classification(StrictModel):
    intent: Intent
    priority: Priority
    confidence: float = Field(ge=0, le=1, description="How sure you are of the intent, 0 to 1.")


class Summary(StrictModel):
    summary: str = Field(min_length=1, description="One or two sentences for a support agent.")


class Resolution(StrictModel):
    reply: str = Field(min_length=1, description="The reply to send to the customer.")
    sources: list[str] = Field(description="Ids of the knowledge base passages the reply uses.")
    confidence: float = Field(
        ge=0, le=1, description="How sure you are that the reply fully solves the ticket, 0 to 1."
    )


# --- Agent results ---


class Outcome(BaseModel):
    action: Action
    priority: Priority
    reason: str


class TraceStep(BaseModel):
    """One agent step.

    A "decision" is one orchestrator LLM turn. A "tool" is one tool call; its tokens are those
    spent by the sub-agent inside it. No token is counted in both, so summing steps is exact.
    """

    seq: int
    kind: Literal["decision", "tool"]
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=utcnow)


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2_000)


class Review(ReviewIn):
    reviewed_at: datetime = Field(default_factory=utcnow)


class TicketRecord(TicketIn):
    """A ticket with everything the system decided about it."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    status: TicketStatus = TicketStatus.PROCESSING
    created_at: datetime = Field(default_factory=utcnow)
    model: str = ""
    intent: Intent | None = None
    confidence: float | None = None
    priority: Priority | None = None
    summary: str | None = None
    resolution: Resolution | None = None
    action: Action | None = None
    action_reason: str | None = None
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    review: Review | None = None
