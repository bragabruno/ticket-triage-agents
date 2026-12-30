"""Rules the model cannot talk its way around. Plain code, no LLM."""

import re

from triage.llm.base import LLM, LLMRequest, LLMResponse, Message
from triage.models import Classification, Intent, Resolution

HUMAN_ONLY_INTENTS = frozenset({Intent.BILLING, Intent.SECURITY})

# Second net: catches money and security topics even when the classifier picks another intent.
RISK_TERMS = re.compile(
    r"\b(refund\w*|payments?|charged|bank statement|credit card|hacked|compromised|phishing|"
    r"breach\w*|leaked|unauthori[sz]ed)\b",
    re.IGNORECASE,
)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
API_KEY = re.compile(r"\b(?:sk|pk|key|api|ghp|xox[abp])[_-][A-Za-z0-9_-]{12,}")
PASSWORD = re.compile(r"(\bpassword\s*(?:is|:|=)\s*)(?=[^\s\"]*\d)[^\s\"'<>,\\}]+", re.IGNORECASE)
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
IP_ADDRESS = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
PHONE = re.compile(r"(?<![\w.-])\+?\(?\d[\d ().-]{8,}\d(?![\w-])")


def _luhn_ok(number: str) -> bool:
    digits = [int(char) for char in reversed(number) if char.isdigit()]
    doubled = [sum(divmod(digit * 2, 10)) for digit in digits[1::2]]
    return (sum(digits[::2]) + sum(doubled)) % 10 == 0


def redact_pii(text: str) -> str:
    """Replace personal data and secrets with placeholders. Safe to apply twice."""
    text = EMAIL.sub("[EMAIL]", text)
    text = API_KEY.sub("[SECRET]", text)
    text = PASSWORD.sub(r"\1[SECRET]", text)
    text = IBAN.sub("[IBAN]", text)
    text = SSN.sub("[SSN]", text)
    text = IP_ADDRESS.sub("[IP]", text)
    text = CARD.sub(lambda m: "[CARD]" if _luhn_ok(m.group()) else m.group(), text)
    return PHONE.sub(
        lambda m: "[PHONE]" if 10 <= sum(map(str.isdigit, m.group())) <= 15 else m.group(), text
    )


class RedactingLLM:
    """Wraps any LLM so that no request can leave without redaction."""

    def __init__(self, inner: LLM) -> None:
        self._inner = inner
        self.model = inner.model

    def complete(self, request: LLMRequest) -> LLMResponse:
        messages = [self._redact(message) for message in request.messages]
        return self._inner.complete(request.model_copy(update={"messages": messages}))

    @staticmethod
    def _redact(message: Message) -> Message:
        # Assistant turns were generated from redacted input and must be replayed unchanged.
        if message.role == "assistant":
            return message
        results = [
            result.model_copy(update={"content": redact_pii(result.content)})
            for result in message.tool_results
        ]
        return message.model_copy(
            update={"text": redact_pii(message.text), "tool_results": results}
        )


def auto_resolve_violations(
    ticket_text: str,
    classification: Classification | None,
    resolution: Resolution | None,
    retrieved_ids: set[str],
    threshold: float,
) -> list[str]:
    """Return every reason this ticket must go to a human. Empty means auto-resolve is allowed."""
    if classification is None:
        return ["the ticket has not been classified"]
    if resolution is None:
        return ["no resolution has been proposed"]
    violations = []
    if classification.intent in HUMAN_ONLY_INTENTS:
        violations.append(f"{classification.intent} tickets always need a human")
    if match := RISK_TERMS.search(ticket_text):
        violations.append(f"the ticket mentions a high-risk topic ({match.group().lower()!r})")
    if classification.confidence < threshold:
        violations.append(
            f"classification confidence {classification.confidence:.2f} is below {threshold:.2f}"
        )
    if resolution.confidence < threshold:
        violations.append(
            f"resolution confidence {resolution.confidence:.2f} is below {threshold:.2f}"
        )
    if not resolution.sources:
        violations.append("the resolution cites no knowledge base passage")
    elif unknown := set(resolution.sources) - retrieved_ids:
        violations.append(f"the resolution cites passages never retrieved: {sorted(unknown)}")
    return violations
