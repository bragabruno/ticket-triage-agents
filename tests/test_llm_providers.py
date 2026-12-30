from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import anthropic
import fakeredis
import httpx
import pytest
import redis
from anthropic.types import Message as ApiMessage

from triage.llm.anthropic import AnthropicLLM
from triage.llm.base import LLMError, LLMRequest, LLMResponse, Message, ToolResult, ToolSpec
from triage.llm.cache import CachedLLM
from triage.models import Classification

REQUEST = LLMRequest(agent="classifier", system="s", messages=[Message(role="user", text="hi")])


def api_message(stop_reason: str, *content: dict[str, Any]) -> ApiMessage:
    return ApiMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": list(content),
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "cache_read_input_tokens": 1000,
                "cache_creation_input_tokens": 0,
            },
        }
    )


def provider(create: Mock) -> AnthropicLLM:
    client: Any = SimpleNamespace(messages=SimpleNamespace(create=create))
    return AnthropicLLM("claude-opus-5-6", client)


def test_parses_tool_calls_usage_and_cost() -> None:
    tool_use = {"type": "tool_use", "id": "t1", "name": "lookup_customer", "input": {}}
    response = provider(Mock(return_value=api_message("tool_use", tool_use))).complete(REQUEST)
    assert response.tool_calls[0].name == "lookup_customer"
    assert (response.input_tokens, response.output_tokens) == (1100, 10)
    assert response.cost_usd == pytest.approx((100 * 4 + 1000 * 0.2 + 10 * 20) / 1e6)


def test_request_shape() -> None:
    create = Mock(return_value=api_message("end_turn", {"type": "text", "text": "ok"}))
    raw = [{"type": "tool_use", "id": "t1", "name": "x", "input": {}}]
    request = LLMRequest(
        agent="orchestrator",
        system="s",
        messages=[
            Message(role="user", text="hi"),
            Message(role="assistant", raw=raw),
            Message(role="user", tool_results=[ToolResult(call_id="t1", content="r")]),
        ],
        tools=[ToolSpec(name="x", description="d", input_schema={"type": "object"})],
        output_schema=Classification.model_json_schema(),
    )
    provider(create).complete(request)
    sent = create.call_args.kwargs
    assert sent["messages"][1]["content"] == raw
    assert sent["messages"][2]["content"][0]["tool_use_id"] == "t1"
    assert sent["tools"][0]["strict"] is True
    confidence = sent["output_config"]["format"]["schema"]["properties"]["confidence"]
    assert "minimum" not in confidence  # not supported by the API; Pydantic checks the range


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_early_stop_is_an_error(stop: str) -> None:
    with pytest.raises(LLMError, match=stop):
        provider(Mock(return_value=api_message(stop))).complete(REQUEST)


def test_api_failure_is_an_llm_error() -> None:
    error = anthropic.APIConnectionError(request=Mock(spec=httpx.Request))
    with pytest.raises(LLMError, match="could not reach"):
        provider(Mock(side_effect=error)).complete(REQUEST)


def counting_llm() -> Mock:
    return Mock(model="m", complete=Mock(return_value=LLMResponse(text="a", cost_usd=0.5)))


def test_cache_returns_the_same_answer_for_free() -> None:
    inner = counting_llm()
    llm = CachedLLM(inner, fakeredis.FakeRedis(), 60)
    first, second = llm.complete(REQUEST), llm.complete(REQUEST)
    assert inner.complete.call_count == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == "a" and second.cost_usd == 0


def test_cache_failure_does_not_stop_the_call() -> None:
    broken = Mock(
        get=Mock(side_effect=redis.ConnectionError), set=Mock(side_effect=redis.ConnectionError)
    )
    assert CachedLLM(counting_llm(), broken, 60).complete(REQUEST).text == "a"


def test_missing_credentials_fail_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = SimpleNamespace(api_key=None, auth_token=None, credentials=None)
    monkeypatch.setattr(anthropic, "Anthropic", lambda: empty)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM("claude-opus-5-6")
