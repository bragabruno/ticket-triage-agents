"""A deterministic stand-in for a model: keyword rules, no network, no API key.

It speaks the same interface as the real provider and reacts to what it reads in the transcript,
so the loop, tools and guardrails run for real. It says nothing about how well a model would do.
"""

import json
import re
from typing import Any

from triage.llm.base import LLMRequest, LLMResponse, ToolCall, price_for

KEYWORDS: dict[str, tuple[str, ...]] = {
    "security": ("hacked", "unknown location", "phishing", "breach", "public repo", "leaked"),
    "billing": ("refund", "charge", "invoice", "payment", "subscription", "cancel"),
    "account_access": ("password", "log in", "login", "locked", "two-factor", "recovery code"),
    "bug": ("stopped", "crash", "error 500", "not syncing", "broken"),
    "feature_request": ("would be great", "please add", "dark mode", "feature"),
    "how_to": ("how do i", "how can i", "how should", "is there a way", "export", "invite", "api"),
}
PRIORITIES = {
    "security": "urgent",
    "billing": "high",
    "account_access": "high",
    "bug": "normal",
    "feature_request": "low",
    "how_to": "normal",
    "other": "normal",
}
TICKET = re.compile(r"<ticket>\n(.*?)\n</ticket>", re.DOTALL)
PASSAGE = re.compile(r'<passage id="([^"]+)" score="([\d.]+)">\n(.*?)\n</passage>', re.DOTALL)


class FakeLLM:
    """Token counts are estimated at 4 characters each and priced as `priced_as`."""

    def __init__(self, priced_as: str = "claude-opus-5-6") -> None:
        self.model = "fake"
        self._price = price_for(priced_as)

    def complete(self, request: LLMRequest) -> LLMResponse:
        if request.agent == "orchestrator":
            name, arguments = next_action(request)
            call = ToolCall(id=f"call_{len(request.messages)}", name=name, arguments=arguments)
            response = LLMResponse(tool_calls=[call])
            output = name + json.dumps(arguments)
        else:
            prompt = request.messages[0].text
            handler = {"classifier": classify, "summarizer": summarize, "resolver": resolve}
            output = json.dumps(handler[request.agent](prompt))
            response = LLMResponse(text=output)
        response.input_tokens = len(request.model_dump_json()) // 4
        response.output_tokens = max(1, len(output) // 4)
        response.cost_usd = (
            response.input_tokens * self._price[0] + response.output_tokens * self._price[1]
        ) / 1_000_000
        return response


def ticket_text(prompt: str) -> str:
    match = TICKET.search(prompt)
    return match.group(1) if match else prompt


def classify(prompt: str) -> dict[str, Any]:
    text = ticket_text(prompt).lower()
    hits = {intent: sum(word in text for word in words) for intent, words in KEYWORDS.items()}
    ranked = sorted(hits.items(), key=lambda item: -item[1])  # stable: KEYWORDS order breaks ties
    (intent, top), (_, second) = ranked[0], ranked[1]
    if top == 0:
        intent, confidence = "other", 0.3
    else:
        confidence = round(min(0.95, 0.7 + 0.1 * top - 0.1 * second), 2)
    return {"intent": intent, "priority": PRIORITIES[intent], "confidence": confidence}


def summarize(prompt: str) -> dict[str, Any]:
    subject, _, body = ticket_text(prompt).partition("\n")
    first_sentence = re.split(r"(?<=[.?!])\s", body.strip())[0]
    return {"summary": f"{subject.removeprefix('Subject: ')}: {first_sentence}"}


def resolve(prompt: str) -> dict[str, Any]:
    passages = PASSAGE.findall(prompt)
    if not passages:
        reply = "Thanks for reaching out. A colleague will look into this and reply."
        return {"reply": reply, "sources": [], "confidence": 0.2}
    source, score, text = passages[0]
    answer = text.partition("\n")[2]  # drop the article title
    reply = f"Thanks for reaching out. {answer}\n\nIf this does not help, reply to this message."
    confidence = round(min(0.95, 0.5 + float(score)), 2)
    return {"reply": reply, "sources": [source], "confidence": confidence}


def next_action(request: LLMRequest) -> tuple[str, dict[str, Any]]:
    """Pick the next tool from the transcript, the way a model would."""
    results = {
        call.name: result
        for turn, reply in zip(request.messages[1::2], request.messages[2::2], strict=False)
        for call, result in zip(turn.tool_calls, reply.tool_results, strict=False)
    }

    def route(priority: str, reason: str) -> tuple[str, dict[str, Any]]:
        if "summarize_ticket" not in results:
            return "summarize_ticket", {}
        return "route_to_queue", {"priority": priority, "reason": reason}

    if "classify_intent" not in results:
        return "classify_intent", {}
    if results["classify_intent"].is_error:
        return route("normal", "The ticket could not be classified.")
    found = json.loads(results["classify_intent"].content)
    intent, priority = found["intent"], found["priority"]

    if intent == "security":
        if "lookup_customer" not in results:
            return "lookup_customer", {}
        return route(priority, "Possible security incident.")
    if intent == "feature_request":
        return route(priority, "Feature request for the product team.")
    if intent == "other":
        if "find_similar_tickets" not in results:
            return "find_similar_tickets", {}
        return route(priority, "The request is unclear.")

    if "search_knowledge_base" not in results:
        subject = ticket_text(request.messages[0].text).partition("\n")[0]
        return "search_knowledge_base", {"query": subject.removeprefix("Subject: ")}
    if intent in ("billing", "bug") and "lookup_customer" not in results:
        return "lookup_customer", {}
    if "propose_resolution" not in results:
        return "propose_resolution", {"guidance": ""}
    if intent == "billing":
        return route(priority, "Billing requests need a human.")
    if "auto_resolve" not in results:
        return "auto_resolve", {"reason": "The knowledge base answers this ticket."}
    return route(priority, results["auto_resolve"].content)
