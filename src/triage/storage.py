"""Tickets and agent traces. PostgreSQL in production, a dictionary in tests."""

from typing import Protocol

from psycopg.rows import tuple_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from triage.models import TicketRecord, TicketStatus, TraceStep

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id         TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    priority   TEXT,
    created_at TIMESTAMPTZ NOT NULL,
    record     JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS tickets_queue ON tickets (status, created_at);
CREATE TABLE IF NOT EXISTS agent_steps (
    ticket_id TEXT NOT NULL REFERENCES tickets (id) ON DELETE CASCADE,
    seq       INTEGER NOT NULL,
    step      JSONB NOT NULL,
    PRIMARY KEY (ticket_id, seq)
);
"""


class Store(Protocol):
    def create(self, record: TicketRecord) -> None: ...

    def get(self, ticket_id: str) -> TicketRecord | None: ...

    def update(self, record: TicketRecord, expected: TicketStatus) -> bool:
        """Save only if the stored status is still `expected`. Returns whether it saved."""
        ...

    def add_step(self, ticket_id: str, step: TraceStep) -> None: ...

    def steps(self, ticket_id: str) -> list[TraceStep]: ...


class PostgresStore:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        with pool.connection() as conn:
            conn.execute(SCHEMA)

    def create(self, record: TicketRecord) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO tickets (id, status, priority, created_at, record)"
                " VALUES (%s, %s, %s, %s, %s)",
                (
                    record.id,
                    record.status,
                    record.priority,
                    record.created_at,
                    Jsonb(record.model_dump(mode="json")),
                ),
            )

    def get(self, ticket_id: str) -> TicketRecord | None:
        with self._pool.connection() as conn, conn.cursor(row_factory=tuple_row) as cursor:
            row = cursor.execute(
                "SELECT record FROM tickets WHERE id = %s", (ticket_id,)
            ).fetchone()
        return TicketRecord.model_validate(row[0]) if row else None

    def update(self, record: TicketRecord, expected: TicketStatus) -> bool:
        with self._pool.connection() as conn:
            cursor = conn.execute(
                "UPDATE tickets SET status = %s, priority = %s, record = %s"
                " WHERE id = %s AND status = %s",
                (
                    record.status,
                    record.priority,
                    Jsonb(record.model_dump(mode="json")),
                    record.id,
                    expected,
                ),
            )
            return cursor.rowcount == 1

    def add_step(self, ticket_id: str, step: TraceStep) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO agent_steps (ticket_id, seq, step) VALUES (%s, %s, %s)",
                (ticket_id, step.seq, Jsonb(step.model_dump(mode="json"))),
            )

    def steps(self, ticket_id: str) -> list[TraceStep]:
        with self._pool.connection() as conn, conn.cursor(row_factory=tuple_row) as cursor:
            rows = cursor.execute(
                "SELECT step FROM agent_steps WHERE ticket_id = %s ORDER BY seq", (ticket_id,)
            ).fetchall()
        return [TraceStep.model_validate(row[0]) for row in rows]


class MemoryStore:
    def __init__(self) -> None:
        self._records: dict[str, TicketRecord] = {}
        self._steps: dict[str, list[TraceStep]] = {}

    def create(self, record: TicketRecord) -> None:
        self._records[record.id] = record.model_copy(deep=True)
        self._steps[record.id] = []

    def get(self, ticket_id: str) -> TicketRecord | None:
        record = self._records.get(ticket_id)
        return record.model_copy(deep=True) if record else None

    def update(self, record: TicketRecord, expected: TicketStatus) -> bool:
        if self._records[record.id].status != expected:
            return False
        self._records[record.id] = record.model_copy(deep=True)
        return True

    def add_step(self, ticket_id: str, step: TraceStep) -> None:
        self._steps[ticket_id].append(step)

    def steps(self, ticket_id: str) -> list[TraceStep]:
        return list(self._steps.get(ticket_id, []))
