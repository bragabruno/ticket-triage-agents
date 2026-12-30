"""The tools the orchestrator can call.

Tools that act on the ticket take it from the run context, not from the model: the model cannot
look up another customer, reword the ticket for the classifier, or claim its own confidence.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from triage import specialists
from triage.context import RunContext
from triage.guardrails import auto_resolve_violations
from triage.llm.base import LLM, ToolSpec
from triage.models import Action, Outcome, Priority, StrictModel
from triage.vector_store import VectorStore, load_markdown


class ToolError(Exception):
    """An expected failure. The message goes back to the model so that it can adapt."""


class NoArgs(StrictModel):
    pass


class SearchArgs(StrictModel):
    query: str = Field(min_length=1, description="Words likely to appear in a help article.")


class ProposeArgs(StrictModel):
    guidance: str = Field(description="Advice for the drafting agent, or an empty string.")


class AutoResolveArgs(StrictModel):
    reason: str = Field(min_length=1, description="Why no human is needed.")


class RouteArgs(StrictModel):
    priority: Priority
    reason: str = Field(min_length=1, description="What the human needs to know or decide.")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[RunContext, Any], Any]

    def spec(self) -> ToolSpec:
        schema = self.args.model_json_schema()
        return ToolSpec(name=self.name, description=self.description, input_schema=schema)


class Toolbox:
    def __init__(self, llm: LLM, kb_dir: Path, data_dir: Path, threshold: float) -> None:
        self._llm = llm
        self._threshold = threshold
        self._kb = VectorStore(load_markdown(kb_dir))
        customers = json.loads((data_dir / "customers.json").read_text(encoding="utf-8"))
        self._customers = {customer["customer_id"]: customer for customer in customers}
        past = json.loads((data_dir / "past_tickets.json").read_text(encoding="utf-8"))
        self._past = {ticket["id"]: ticket for ticket in past}
        self._past_index = VectorStore({ticket["id"]: ticket["text"] for ticket in past})

    def tools(self) -> list[Tool]:
        return [
            Tool(
                "classify_intent",
                "Ask the classification agent for the ticket's intent, priority and confidence.",
                NoArgs,
                self.classify_intent,
            ),
            Tool(
                "summarize_ticket",
                "Write a short summary for the human who will pick up the ticket.",
                NoArgs,
                self.summarize_ticket,
            ),
            Tool(
                "search_knowledge_base",
                "Search the help articles. Results stay available to propose_resolution. "
                "Search again with other words if nothing useful comes back.",
                SearchArgs,
                self.search_knowledge_base,
            ),
            Tool(
                "lookup_customer",
                "Get the plan, size and history of the customer who sent this ticket.",
                NoArgs,
                self.lookup_customer,
            ),
            Tool(
                "find_similar_tickets",
                "Find past tickets like this one and how they were resolved.",
                NoArgs,
                self.find_similar_tickets,
            ),
            Tool(
                "propose_resolution",
                "Ask the drafting agent for a reply, based on the context gathered so far.",
                ProposeArgs,
                self.propose_resolution,
            ),
            Tool(
                "auto_resolve",
                "Send the proposed resolution and close the ticket. Ends the run. Denied for "
                "billing and security, for low confidence, and without a cited article.",
                AutoResolveArgs,
                self.auto_resolve,
            ),
            Tool(
                "route_to_queue",
                "Hand the ticket to a human with a priority. Ends the run.",
                RouteArgs,
                self.route_to_queue,
            ),
        ]

    def classify_intent(self, ctx: RunContext, _: NoArgs) -> dict[str, Any]:
        ctx.classification = specialists.classify(ctx, self._llm)
        return ctx.classification.model_dump(mode="json")

    def summarize_ticket(self, ctx: RunContext, _: NoArgs) -> dict[str, Any]:
        result = specialists.summarize(ctx, self._llm)
        ctx.summary = result.summary
        return result.model_dump()

    def search_knowledge_base(self, ctx: RunContext, args: SearchArgs) -> list[dict[str, Any]]:
        hits = self._kb.search(args.query)
        ctx.passages.update({hit.id: hit for hit in hits})
        return [hit.model_dump() for hit in hits]

    def lookup_customer(self, ctx: RunContext, _: NoArgs) -> dict[str, Any]:
        customer = self._customers.get(ctx.ticket.customer_id)
        if customer is None:
            raise ToolError("No customer has this id. Continue without customer data.")
        # The regexes cannot spot a name, so identity fields are left out here.
        ctx.customer = {k: v for k, v in customer.items() if k not in ("name", "email")}
        return ctx.customer

    def find_similar_tickets(self, ctx: RunContext, _: NoArgs) -> list[dict[str, Any]]:
        hits = self._past_index.search(ctx.ticket_text)
        ctx.similar = [{**self._past[hit.id], "score": hit.score} for hit in hits]
        return ctx.similar

    def propose_resolution(self, ctx: RunContext, args: ProposeArgs) -> dict[str, Any]:
        ctx.resolution = specialists.draft_resolution(ctx, self._llm, args.guidance)
        return ctx.resolution.model_dump()

    def auto_resolve(self, ctx: RunContext, args: AutoResolveArgs) -> dict[str, Any]:
        violations = auto_resolve_violations(
            ctx.ticket_text,
            ctx.classification,
            ctx.resolution,
            set(ctx.passages),
            self._threshold,
        )
        if violations or ctx.classification is None:
            raise ToolError(f"Auto-resolve denied: {'; '.join(violations)}.")
        ctx.outcome = Outcome(
            action=Action.AUTO_RESOLVE, priority=ctx.classification.priority, reason=args.reason
        )
        return {"status": "resolved"}

    def route_to_queue(self, ctx: RunContext, args: RouteArgs) -> dict[str, Any]:
        ctx.outcome = Outcome(
            action=Action.ROUTE_TO_QUEUE, priority=args.priority, reason=args.reason
        )
        return {"status": "queued", "priority": args.priority}
