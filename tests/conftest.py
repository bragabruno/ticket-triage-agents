from collections.abc import Callable

import pytest

from triage.config import Settings
from triage.context import RunContext
from triage.guardrails import RedactingLLM
from triage.llm.base import LLM, LLMError, LLMRequest, LLMResponse, ToolCall
from triage.llm.fake import FakeLLM
from triage.models import TicketIn
from triage.tools import Toolbox


class ScriptedLLM:
    """Replays given replies. Orchestrator and specialist replies are separate queues."""

    model = "scripted"

    def __init__(
        self,
        turns: list[LLMResponse | LLMError] | None = None,
        specialists: list[str] | None = None,
    ) -> None:
        self.turns = turns or []
        self.specialists = specialists or []
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if request.agent != "orchestrator":
            return LLMResponse(text=self.specialists.pop(0), input_tokens=10, output_tokens=5)
        reply = self.turns.pop(0)
        if isinstance(reply, LLMError):
            raise reply
        return reply


def calls(*named: tuple[str, dict[str, object]]) -> LLMResponse:
    """One orchestrator turn that calls the given tools."""
    tool_calls = [ToolCall(id=f"c{i}", name=n, arguments=a) for i, (n, a) in enumerate(named)]
    return LLMResponse(tool_calls=tool_calls, input_tokens=100, output_tokens=20)


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, llm_provider="fake")


@pytest.fixture
def toolbox(settings: Settings) -> Callable[[LLM], Toolbox]:
    def build(llm: LLM) -> Toolbox:
        return Toolbox(llm, settings.kb_dir, settings.data_dir, settings.confidence_threshold)

    return build


@pytest.fixture
def fake_llm() -> LLM:
    return RedactingLLM(FakeLLM())


def make_ctx(
    subject: str = "Export to CSV",
    body: str = "How do I export a project to CSV?",
    customer_id: str = "C-1001",
) -> RunContext:
    return RunContext(TicketIn(customer_id=customer_id, subject=subject, body=body))
