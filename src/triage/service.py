"""Ties the agent to storage: submit a ticket, read it back, review it."""

import hashlib
import logging
from uuid import uuid4

import redis

from triage.context import RunContext
from triage.guardrails import redact_pii
from triage.models import (
    Action,
    Priority,
    Review,
    ReviewIn,
    TicketIn,
    TicketRecord,
    TicketStatus,
)
from triage.orchestrator import Orchestrator
from triage.storage import Store

logger = logging.getLogger("triage.service")


class NotFoundError(Exception):
    pass


class NotReviewableError(Exception):
    pass


class TriageService:
    def __init__(
        self,
        orchestrator: Orchestrator,
        store: Store,
        redis_client: redis.Redis,
        dedupe_ttl_seconds: int,
        model: str,
    ) -> None:
        self._orchestrator = orchestrator
        self.store = store
        self._redis = redis_client
        self._dedupe_ttl = dedupe_ttl_seconds
        self._model = model

    def submit(self, ticket: TicketIn) -> tuple[TicketRecord, bool]:
        """Triage a ticket. Returns the record and whether it is new."""
        ticket_id = str(uuid4())
        if existing := self._find_duplicate(ticket, ticket_id):
            return existing, False
        record = TicketRecord(**ticket.model_dump(), id=ticket_id, model=self._model)
        self.store.create(record)
        redacted = ticket.model_copy(
            update={"subject": redact_pii(ticket.subject), "body": redact_pii(ticket.body)}
        )
        ctx = RunContext(redacted)
        try:
            self._orchestrator.run(ctx, lambda step: self.store.add_step(ticket_id, step))
        except Exception:
            # Last line of defence: a bug must not lose a ticket, so a human gets it.
            logger.exception("triage failed for ticket %s", ticket_id)
            ctx.outcome = None
        self._apply(record, ctx)
        self.store.update(record, expected=TicketStatus.PROCESSING)
        return record, True

    def get(self, ticket_id: str) -> TicketRecord:
        record = self.store.get(ticket_id)
        if record is None:
            raise NotFoundError(ticket_id)
        return record

    def review(self, ticket_id: str, review: ReviewIn) -> TicketRecord:
        record = self.get(ticket_id)
        approved = review.decision == "approve"
        record.status = TicketStatus.APPROVED if approved else TicketStatus.REJECTED
        record.review = Review(**review.model_dump())
        # The conditional update means two reviewers cannot both decide the same ticket.
        if not self.store.update(record, expected=TicketStatus.PENDING_REVIEW):
            raise NotReviewableError(ticket_id)
        return record

    def _find_duplicate(self, ticket: TicketIn, new_id: str) -> TicketRecord | None:
        """Claim this exact content in Redis, or return the ticket that already did."""
        key = f"dedupe:{hashlib.sha256(ticket.model_dump_json().encode()).hexdigest()}"
        try:
            if self._redis.set(key, new_id, nx=True, ex=self._dedupe_ttl):
                return None
            owner = self._redis.get(key)
        except redis.RedisError as exc:
            logger.warning("dedupe skipped: %s", exc)
            return None
        # No record means the owner is not saved yet or was lost: a duplicate beats a lost ticket.
        return self.store.get(owner.decode()) if owner else None

    @staticmethod
    def _apply(record: TicketRecord, ctx: RunContext) -> None:
        if ctx.classification:
            record.intent = ctx.classification.intent
            record.confidence = ctx.classification.confidence
        record.summary = ctx.summary
        record.resolution = ctx.resolution
        record.steps = ctx.turns
        record.input_tokens = ctx.input_tokens
        record.output_tokens = ctx.output_tokens
        record.cost_usd = ctx.cost_usd
        if ctx.outcome:
            record.action = ctx.outcome.action
            record.priority = ctx.outcome.priority
            record.action_reason = ctx.outcome.reason
        else:
            record.action = Action.ROUTE_TO_QUEUE
            record.priority = Priority.HIGH
            record.action_reason = "Agent stopped: unexpected error, see the logs"
        resolved = record.action == Action.AUTO_RESOLVE
        record.status = TicketStatus.AUTO_RESOLVED if resolved else TicketStatus.PENDING_REVIEW
