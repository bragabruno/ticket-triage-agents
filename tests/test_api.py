from collections.abc import Iterator
from unittest.mock import Mock

import fakeredis
import pytest
import redis
from fastapi.testclient import TestClient

from triage.app import build_service, create_app
from triage.config import Settings
from triage.service import TriageService
from triage.storage import MemoryStore

HOW_TO = {
    "customer_id": "C-1001",
    "subject": "Export to CSV",
    "body": "How do I export a project to CSV?",
}
BILLING = {
    "customer_id": "C-1004",
    "subject": "Refund",
    "body": "My card 4111 1111 1111 1111 was charged twice, please refund. ana@example.com",
}
APPROVE = {"decision": "approve", "reviewer": "sam"}


@pytest.fixture
def service(settings: Settings) -> TriageService:
    return build_service(settings, MemoryStore(), fakeredis.FakeRedis())


@pytest.fixture
def client(service: TriageService) -> Iterator[TestClient]:
    with TestClient(create_app(service)) as client:
        yield client


def test_simple_ticket_is_auto_resolved(client: TestClient) -> None:
    response = client.post("/tickets", json=HOW_TO)
    ticket = response.json()
    assert response.status_code == 201
    assert ticket["status"] == "auto_resolved"
    assert ticket["resolution"]["sources"] == ["exporting-data#export-a-project-to-csv"]
    assert client.get(f"/tickets/{ticket['id']}").json() == ticket


def test_billing_ticket_waits_for_a_human(client: TestClient) -> None:
    ticket = client.post("/tickets", json=BILLING).json()
    assert (ticket["status"], ticket["priority"]) == ("pending_review", "high")
    reviewed = client.post(f"/tickets/{ticket['id']}/review", json=APPROVE).json()
    assert reviewed["status"] == "approved"
    assert client.get(f"/tickets/{ticket['id']}").json()["review"]["reviewer"] == "sam"


def test_reject(client: TestClient) -> None:
    ticket = client.post("/tickets", json=BILLING).json()
    review = {"decision": "reject", "reviewer": "sam", "note": "wrong tone"}
    reviewed = client.post(f"/tickets/{ticket['id']}/review", json=review).json()
    assert (reviewed["status"], reviewed["review"]["note"]) == ("rejected", "wrong tone")


def test_only_waiting_tickets_can_be_reviewed(client: TestClient) -> None:
    resolved = client.post("/tickets", json=HOW_TO).json()
    assert client.post(f"/tickets/{resolved['id']}/review", json=APPROVE).status_code == 409
    waiting = client.post("/tickets", json=BILLING).json()
    assert client.post(f"/tickets/{waiting['id']}/review", json=APPROVE).status_code == 200
    assert client.post(f"/tickets/{waiting['id']}/review", json=APPROVE).status_code == 409


def test_trace_lists_steps_without_personal_data(client: TestClient) -> None:
    ticket = client.post("/tickets", json=BILLING).json()
    response = client.get(f"/tickets/{ticket['id']}/trace")
    steps = response.json()["steps"]
    assert [step["seq"] for step in steps] == list(range(1, len(steps) + 1))
    assert {"decision", "tool"} == {step["kind"] for step in steps}
    assert {"arguments", "result", "input_tokens", "latency_ms"} <= steps[0].keys()
    assert sum(step["cost_usd"] for step in steps) == pytest.approx(ticket["cost_usd"])
    assert "4111" not in response.text and "ana@example.com" not in response.text


def test_identical_ticket_is_deduplicated(client: TestClient) -> None:
    first, second = client.post("/tickets", json=HOW_TO), client.post("/tickets", json=HOW_TO)
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json()["id"] == second.json()["id"]
    other = client.post("/tickets", json={**HOW_TO, "customer_id": "C-1002"})
    assert other.json()["id"] != first.json()["id"]


def test_works_without_redis(settings: Settings) -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    down = fakeredis.FakeRedis(server=server)
    with pytest.raises(redis.ConnectionError):
        down.ping()
    with TestClient(create_app(build_service(settings, MemoryStore(), down))) as client:
        assert client.post("/tickets", json=HOW_TO).json()["status"] == "auto_resolved"


def test_unexpected_error_still_reaches_a_human(settings: Settings) -> None:
    broken = Mock(run=Mock(side_effect=RuntimeError("bug")))
    service = TriageService(broken, MemoryStore(), fakeredis.FakeRedis(), 60, "m")
    with TestClient(create_app(service)) as client:
        ticket = client.post("/tickets", json=HOW_TO).json()
    assert (ticket["status"], ticket["priority"]) == ("pending_review", "high")


def test_errors(client: TestClient) -> None:
    assert client.get("/tickets/nope").status_code == 404
    assert client.get("/tickets/nope/trace").status_code == 404
    assert client.post("/tickets/nope/review", json=APPROVE).status_code == 404
    assert client.post("/tickets", json={"subject": "x"}).status_code == 422
    bad_review = {"decision": "maybe", "reviewer": "sam"}
    assert client.post("/tickets/nope/review", json=bad_review).status_code == 422
