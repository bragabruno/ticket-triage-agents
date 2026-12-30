"""The real provider: Claude through the official Anthropic SDK."""

from typing import Any

import anthropic

from triage.llm.base import LLMError, LLMRequest, LLMResponse, Message, ToolCall, price_for

MAX_TOKENS = 16_000


class AnthropicLLM:
    """Credentials come from the environment, for example ANTHROPIC_API_KEY."""

    def __init__(self, model: str, client: anthropic.Anthropic | None = None) -> None:
        self.model = model
        self._price = price_for(model)
        self._client = client or _client_from_env()

    def complete(self, request: LLMRequest) -> LLMResponse:
        try:
            message = self._client.messages.create(**self._params(request))
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API error {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("could not reach the API") from exc
        except anthropic.AnthropicError as exc:
            raise LLMError(f"client error: {exc}") from exc

        # Any other stop (refusal, max_tokens, schema_enforcement_failed) can leave broken output
        # or half-written tool calls. Never act on those: the ticket goes to a human instead.
        if message.stop_reason not in ("end_turn", "tool_use"):
            raise LLMError(f"model stopped early: {message.stop_reason}")

        blocks = message.content
        texts = [block.text for block in blocks if block.type == "text"]
        usage = message.usage
        cache_write = usage.cache_creation_input_tokens or 0
        cache_read = usage.cache_read_input_tokens or 0
        input_price, output_price, read_price = self._price
        cost = (
            usage.input_tokens * input_price
            + cache_write * input_price * 1.25
            + cache_read * read_price
            + usage.output_tokens * output_price
        ) / 1_000_000
        return LLMResponse(
            text=texts[-1] if texts else "",
            tool_calls=[
                ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                for block in blocks
                if block.type == "tool_use"
            ],
            raw=[block.model_dump(mode="json", exclude_none=True) for block in blocks],
            input_tokens=usage.input_tokens + cache_write + cache_read,
            output_tokens=usage.output_tokens,
            cost_usd=cost,
        )

    def _params(self, request: LLMRequest) -> dict[str, Any]:
        orchestrating = request.agent == "orchestrator"
        output_config: dict[str, Any] = {"effort": "medium" if orchestrating else "low"}
        if request.output_schema:
            schema = anthropic.transform_schema(request.output_schema)
            output_config["format"] = {"type": "json_schema", "schema": schema}
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_TOKENS,
            "system": request.system,
            "messages": [_to_api(message) for message in request.messages],
            "output_config": output_config,
        }
        if request.tools:
            params["cache_control"] = {"type": "ephemeral"}  # the loop resends a growing prefix
            params["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "strict": True,
                    "input_schema": anthropic.transform_schema(tool.input_schema),
                }
                for tool in request.tools
            ]
        return params


def _client_from_env() -> anthropic.Anthropic:
    """Refuse to start without credentials, rather than fail on every ticket."""
    client = anthropic.Anthropic()
    if not (client.api_key or client.auth_token or client.credentials):
        raise RuntimeError("LLM_PROVIDER=anthropic needs credentials: set ANTHROPIC_API_KEY.")
    return client


def _to_api(message: Message) -> dict[str, Any]:
    if message.role == "assistant":
        return {"role": "assistant", "content": message.raw or message.text}
    content: list[dict[str, Any]] = [
        {
            "type": "tool_result",
            "tool_use_id": result.call_id,
            "content": result.content,
            "is_error": result.is_error,
        }
        for result in message.tool_results
    ]
    if message.text:
        content.append({"type": "text", "text": message.text})
    return {"role": "user", "content": content}
