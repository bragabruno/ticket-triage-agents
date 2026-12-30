"""The same tests run against both stores. PostgreSQL needs TEST_DATABASE_URL."""

import os
from collections.abc import Iterator

import pytest
from psycopg_pool import ConnectionPool

from triage.models import Priority, TicketRecord, TicketStatus, TraceStep
from triage.storage import MemoryStore, PostgresStore, Store


@pytest.fixture(params=["memory", "postgres"])
def store(request: pytest.FixtureRequest) -> Iterator[Store]:
    if request.param == "memory":
        yield MemoryStore()
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    with ConnectionPool(url, min_size=1, max_size=2) as pool:
        yield PostgresStore(pool)


def new_record() -> TicketRecord:
    return TicketRecord(customer_id="C-1", subject="s", body="b")


def test_round_trip(store: Store) -> None:
    record = new_record()
    store.create(record)
    assert store.get(record.id) == record
    assert store.get("missing") is None


def test_update_checks_the_status(store: Store) -> None:
    record = new_record()
    store.create(record)
    record.status, record.priority = TicketStatus.PENDING_REVIEW, Priority.HIGH
    assert store.update(record, expected=TicketStatus.PROCESSING)
    assert store.get(record.id) == record
    assert not store.update(record, expected=TicketStatus.PROCESSING)


def test_steps_keep_their_order(store: Store) -> None:
    record = new_record()
    store.create(record)
    steps = [TraceStep(seq=n, kind="tool", name=f"t{n}", result={"n": n}) for n in (1, 2)]
    for step in steps:
        store.add_step(record.id, step)
    assert store.steps(record.id) == steps
