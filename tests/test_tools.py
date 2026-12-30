from collections.abc import Callable

import pytest
from pydantic import ValidationError

from tests.conftest import ScriptedLLM, make_ctx
from triage.llm.base import LLM, LLMError
from triage.models import Action, Classification, Intent, Priority, Resolution
from triage.tools import (
    AutoResolveArgs,
    NoArgs,
    ProposeArgs,
    RouteArgs,
    SearchArgs,
    Toolbox,
    ToolError,
)

type Build = Callable[[LLM], Toolbox]
GOOD = '{"intent": "how_to", "priority": "normal", "confidence": 0.9}'


def test_classify_intent(toolbox: Build, fake_llm: LLM) -> None:
    ctx = make_ctx()
    toolbox(fake_llm).classify_intent(ctx, NoArgs())
    assert ctx.classification is not None and ctx.classification.intent == Intent.HOW_TO


def test_invalid_structured_output_is_corrected_once(toolbox: Build) -> None:
    llm = ScriptedLLM(specialists=['{"intent": "nonsense"}', GOOD])
    ctx = make_ctx()
    toolbox(llm).classify_intent(ctx, NoArgs())
    assert ctx.classification is not None
    assert "Invalid output" in llm.requests[1].messages[-1].text


def test_invalid_structured_output_twice_fails(toolbox: Build) -> None:
    ctx = make_ctx()
    with pytest.raises(LLMError, match="invalid output twice"):
        toolbox(ScriptedLLM(specialists=["not json", "{}"])).classify_intent(ctx, NoArgs())
    assert ctx.classification is None


def test_summarize_ticket(toolbox: Build, fake_llm: LLM) -> None:
    ctx = make_ctx()
    toolbox(fake_llm).summarize_ticket(ctx, NoArgs())
    assert ctx.summary and "Export to CSV" in ctx.summary


def test_search_knowledge_base(toolbox: Build, fake_llm: LLM) -> None:
    ctx = make_ctx()
    hits = toolbox(fake_llm).search_knowledge_base(ctx, SearchArgs(query="reset my password"))
    assert hits[0]["id"] == "password-reset#reset-a-forgotten-password"
    assert hits[0]["id"] in ctx.passages


def test_search_without_match_is_empty(toolbox: Build, fake_llm: LLM) -> None:
    hits = toolbox(fake_llm).search_knowledge_base(make_ctx(), SearchArgs(query="zebra"))
    assert hits == []


def test_lookup_customer_hides_identity(toolbox: Build, fake_llm: LLM) -> None:
    customer = toolbox(fake_llm).lookup_customer(make_ctx(), NoArgs())
    assert customer["plan"] == "business"
    assert "name" not in customer and "email" not in customer


def test_lookup_unknown_customer(toolbox: Build, fake_llm: LLM) -> None:
    with pytest.raises(ToolError, match="No customer"):
        toolbox(fake_llm).lookup_customer(make_ctx(customer_id="nobody"), NoArgs())


def test_find_similar_tickets(toolbox: Build, fake_llm: LLM) -> None:
    ctx = make_ctx("Orange sync icon", "The desktop app is stuck")
    assert toolbox(fake_llm).find_similar_tickets(ctx, NoArgs())[0]["id"] == "P-05"


def test_propose_resolution_cites_a_retrieved_passage(toolbox: Build, fake_llm: LLM) -> None:
    ctx, box = make_ctx(), toolbox(fake_llm)
    box.search_knowledge_base(ctx, SearchArgs(query="export csv"))
    box.propose_resolution(ctx, ProposeArgs(guidance=""))
    assert ctx.resolution is not None
    assert set(ctx.resolution.sources) <= set(ctx.passages)


def test_auto_resolve_needs_the_guardrails_to_pass(toolbox: Build, fake_llm: LLM) -> None:
    ctx, box = make_ctx(), toolbox(fake_llm)
    with pytest.raises(ToolError, match="not been classified"):
        box.auto_resolve(ctx, AutoResolveArgs(reason="sure"))
    assert ctx.outcome is None

    box.search_knowledge_base(ctx, SearchArgs(query="export csv"))
    ctx.classification = Classification(intent=Intent.HOW_TO, priority=Priority.LOW, confidence=0.9)
    ctx.resolution = Resolution(reply="Do this", sources=list(ctx.passages)[:1], confidence=0.9)
    box.auto_resolve(ctx, AutoResolveArgs(reason="sure"))
    assert ctx.outcome is not None and ctx.outcome.action == Action.AUTO_RESOLVE


def test_route_to_queue(toolbox: Build, fake_llm: LLM) -> None:
    ctx = make_ctx()
    toolbox(fake_llm).route_to_queue(ctx, RouteArgs(priority=Priority.HIGH, reason="unclear"))
    assert ctx.outcome is not None and ctx.outcome.priority == Priority.HIGH


def test_arguments_are_strict() -> None:
    with pytest.raises(ValidationError):
        AutoResolveArgs.model_validate({"reason": "x", "confidence": 1.0})
