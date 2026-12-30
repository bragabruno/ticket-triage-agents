import pytest

from triage.guardrails import RedactingLLM, auto_resolve_violations, redact_pii
from triage.llm.base import LLMRequest, LLMResponse, Message, ToolResult
from triage.models import Classification, Intent, Priority, Resolution


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail ana@example.com now", "mail [EMAIL] now"),
        ("call +1 415 555 0132.", "call [PHONE]."),
        ("card 4111 1111 1111 1111 ok", "card [CARD] ok"),
        ("ssn 123-45-6789", "ssn [SSN]"),
        ("from 192.168.10.20", "from [IP]"),
        ("key_live_9f8e7d6c5b4a3f2e1d0c leaked", "[SECRET] leaked"),
        ("my password is hunter22!", "my password is [SECRET]"),
        ("IBAN DE89 3704 0044 0532 0130 00", "IBAN [IBAN]"),
    ],
)
def test_redacts(text: str, expected: str) -> None:
    assert redact_pii(text) == expected
    assert redact_pii(expected) == expected


@pytest.mark.parametrize(
    "text",
    ["error 500 on 50,000 rows", "customer C-1001", "my password is wrong", '{"score": 0.42}'],
)
def test_keeps_ordinary_text(text: str) -> None:
    assert redact_pii(text) == text


class Recorder:
    model = "recorder"

    def __init__(self) -> None:
        self.request: LLMRequest | None = None

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.request = request
        return LLMResponse()


def test_llm_wrapper_redacts_user_text_and_tool_results() -> None:
    recorder = Recorder()
    message = Message(
        role="user",
        text="I am ana@example.com",
        tool_results=[ToolResult(call_id="1", content='{"email": "ana@example.com"}')],
    )
    RedactingLLM(recorder).complete(LLMRequest(agent="orchestrator", system="", messages=[message]))
    assert recorder.request is not None
    assert "ana@example.com" not in recorder.request.model_dump_json()


def violations(
    text: str = "How do I export?",
    intent: Intent = Intent.HOW_TO,
    confidence: float = 0.9,
    resolution_confidence: float = 0.9,
    sources: tuple[str, ...] = ("doc#a",),
) -> list[str]:
    return auto_resolve_violations(
        text,
        Classification(intent=intent, priority=Priority.NORMAL, confidence=confidence),
        Resolution(reply="Do this", sources=list(sources), confidence=resolution_confidence),
        {"doc#a"},
        0.75,
    )


def test_safe_ticket_is_allowed() -> None:
    assert violations() == []


@pytest.mark.parametrize("intent", [Intent.BILLING, Intent.SECURITY])
def test_high_risk_intents_are_denied(intent: Intent) -> None:
    assert "always need a human" in violations(intent=intent, confidence=1.0)[0]


def test_low_confidence_is_denied() -> None:
    assert len(violations(confidence=0.74)) == 1
    assert len(violations(resolution_confidence=0.74)) == 1


def test_confidence_at_threshold_is_allowed() -> None:
    assert violations(confidence=0.75, resolution_confidence=0.75) == []


def test_risky_text_is_denied_even_when_misclassified() -> None:
    assert "high-risk topic" in violations(text="How do I export? Also refund me")[0]


def test_resolution_must_cite_a_retrieved_passage() -> None:
    assert "cites no" in violations(sources=())[0]
    assert "never retrieved" in violations(sources=("made-up",))[0]


def test_missing_inputs_are_denied() -> None:
    assert auto_resolve_violations("", None, None, set(), 0.75)
