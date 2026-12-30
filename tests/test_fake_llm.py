import pytest

from triage.llm.base import LLMRequest, Message, price_for
from triage.llm.fake import FakeLLM, classify, resolve
from triage.models import Classification, Resolution


def ticket(subject: str, body: str = "") -> str:
    return f"<ticket>\nSubject: {subject}\n{body}\n</ticket>"


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("I want a refund for this charge", "billing"),
        ("Our account was hacked", "security"),
        ("How do I export data?", "how_to"),
        ("hello", "other"),
    ],
)
def test_classify(text: str, intent: str) -> None:
    assert Classification.model_validate(classify(ticket(text))).intent == intent


def test_unknown_text_has_low_confidence() -> None:
    assert classify(ticket("hello"))["confidence"] < 0.5


def test_resolution_without_passages_is_not_confident() -> None:
    result = Resolution.model_validate(resolve(ticket("hello")))
    assert result.sources == [] and result.confidence < 0.5


def test_same_request_gives_same_response() -> None:
    request = LLMRequest(
        agent="orchestrator", system="", messages=[Message(role="user", text=ticket("hi"))]
    )
    assert FakeLLM().complete(request) == FakeLLM().complete(request)


def test_unknown_model_price_fails_early() -> None:
    with pytest.raises(ValueError, match="No price known"):
        price_for("mystery-model")
