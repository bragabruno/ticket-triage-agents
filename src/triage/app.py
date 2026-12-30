"""The HTTP API. Run with `uvicorn triage.app:create_app --factory`."""

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis
from fastapi import FastAPI, HTTPException, Response, status
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from triage.config import Settings
from triage.guardrails import RedactingLLM
from triage.llm.anthropic import AnthropicLLM
from triage.llm.base import LLM
from triage.llm.cache import CachedLLM
from triage.llm.fake import FakeLLM
from triage.models import ReviewIn, TicketIn, TicketRecord, TraceStep
from triage.orchestrator import Orchestrator
from triage.service import NotFoundError, NotReviewableError, TriageService
from triage.storage import PostgresStore, Store
from triage.tools import Toolbox


class Trace(BaseModel):
    ticket_id: str
    steps: list[TraceStep]


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if step := getattr(record, "step", None):
            entry["step"] = step
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_logging() -> None:
    logger = logging.getLogger("triage")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


def build_llm(settings: Settings, redis_client: redis.Redis | None) -> LLM:
    """Redaction is outermost, so neither the provider nor the cache sees personal data."""
    llm: LLM
    if settings.llm_provider == "anthropic":
        llm = AnthropicLLM(settings.llm_model)
    else:
        llm = FakeLLM(priced_as=settings.llm_model)
    if redis_client is not None:
        llm = CachedLLM(llm, redis_client, settings.llm_cache_ttl_seconds)
    return RedactingLLM(llm)


def build_orchestrator(settings: Settings, llm: LLM) -> Orchestrator:
    toolbox = Toolbox(llm, settings.kb_dir, settings.data_dir, settings.confidence_threshold)
    return Orchestrator(llm, toolbox.tools(), settings.max_steps, settings.token_budget)


def build_service(settings: Settings, store: Store, redis_client: redis.Redis) -> TriageService:
    llm = build_llm(settings, redis_client)
    orchestrator = build_orchestrator(settings, llm)
    return TriageService(orchestrator, store, redis_client, settings.dedupe_ttl_seconds, llm.model)


def create_app(service: TriageService | None = None) -> FastAPI:
    """Pass a service in tests. Without one, connect to PostgreSQL and Redis on startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
            yield
            return
        configure_logging()
        settings = Settings()
        redis_client = redis.Redis.from_url(settings.redis_url, socket_timeout=2)
        with ConnectionPool(settings.database_url, min_size=1, max_size=10) as pool:
            pool.wait()
            app.state.service = build_service(settings, PostgresStore(pool), redis_client)
            yield
        redis_client.close()

    app = FastAPI(title="ticket-triage-agents", lifespan=lifespan)

    # Plain `def` endpoints: FastAPI runs them in threads, so a slow run blocks nobody else.
    @app.post("/tickets", status_code=status.HTTP_201_CREATED)
    def submit_ticket(ticket: TicketIn, response: Response) -> TicketRecord:
        """Triage a ticket. An identical recent ticket is returned with status 200 instead."""
        record, created = app.state.service.submit(ticket)
        if not created:
            response.status_code = status.HTTP_200_OK
        return record

    @app.get("/tickets/{ticket_id}")
    def get_ticket(ticket_id: str) -> TicketRecord:
        return _get(ticket_id)

    @app.get("/tickets/{ticket_id}/trace")
    def get_trace(ticket_id: str) -> Trace:
        """Every agent step: tool, arguments, result, tokens, cost and latency."""
        _get(ticket_id)
        return Trace(ticket_id=ticket_id, steps=app.state.service.store.steps(ticket_id))

    @app.post("/tickets/{ticket_id}/review")
    def review_ticket(ticket_id: str, review: ReviewIn) -> TicketRecord:
        """Approve or reject a ticket that is waiting for a human."""
        try:
            return app.state.service.review(ticket_id, review)
        except NotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found") from exc
        except NotReviewableError as exc:
            detail = "Ticket is not waiting for review"
            raise HTTPException(status.HTTP_409_CONFLICT, detail) from exc

    def _get(ticket_id: str) -> TicketRecord:
        try:
            return app.state.service.get(ticket_id)
        except NotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found") from exc

    return app
