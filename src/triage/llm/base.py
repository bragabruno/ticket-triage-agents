"""The one interface the agent uses to talk to a model. Nothing here is provider specific."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field


class LLMError(Exception):
    """The model gave no usable answer: API failure, refusal or cut-off output."""


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    call_id: str
    content: str
    is_error: bool = False


class Message(BaseModel):
    """One turn. `raw` holds the provider's own assistant blocks, replayed to it unchanged."""

    role: Literal["user", "assistant"]
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    raw: list[dict[str, Any]] | None = None


class LLMRequest(BaseModel):
    agent: Literal["orchestrator", "classifier", "summarizer", "resolver"]
    system: str
    messages: list[Message]
    tools: list[ToolSpec] = Field(default_factory=list)
    output_schema: dict[str, Any] | None = None


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    raw: list[dict[str, Any]] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False

    def as_message(self) -> Message:
        return Message(role="assistant", text=self.text, tool_calls=self.tool_calls, raw=self.raw)


class LLM(Protocol):
    model: str

    def complete(self, request: LLMRequest) -> LLMResponse: ...


# USD per million tokens: input, output, cache read. List prices, December 2026.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
}


def price_for(model: str) -> tuple[float, float, float]:
    """Fail early rather than report a wrong cost for an unknown model."""
    if model not in PRICES:
        raise ValueError(f"No price known for model {model!r}. Add it to PRICES in {__name__}.")
    return PRICES[model]
