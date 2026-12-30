"""Score the agent against data/labels.json. Needs no API, database or Redis.

Uses the provider set in LLM_PROVIDER. With `anthropic` this makes real, billed calls.

Usage: uv run python scripts/evaluate.py
"""

import json

from pydantic import BaseModel

from triage.app import build_llm, build_orchestrator
from triage.config import Settings
from triage.context import RunContext
from triage.models import Action, Intent, TicketIn


class Label(BaseModel):
    intent: Intent
    auto_resolvable: bool


class Result(BaseModel):
    id: str
    label: Label
    intent: Intent | None
    auto_resolved: bool


def ratio(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.0%})" if whole else "n/a (none)"


def report(results: list[Result]) -> str:
    correct = [r for r in results if r.intent == r.label.intent]
    resolved = [r for r in results if r.auto_resolved]
    safe = [r for r in resolved if r.label.auto_resolvable]
    resolvable = [r for r in results if r.label.auto_resolvable]
    lines = [
        f"Classification accuracy: {ratio(len(correct), len(results))}",
        f"Auto-resolve precision:  {ratio(len(safe), len(resolved))}"
        "  of auto-resolved tickets, how many were safe to",
        f"Auto-resolve recall:     {ratio(len(safe), len(resolvable))}"
        "  of safe tickets, how many were auto-resolved",
    ]
    for r in results:
        if r.intent != r.label.intent:
            lines.append(f"  {r.id}: classified {r.intent or 'nothing'}, label {r.label.intent}")
        if r.auto_resolved and not r.label.auto_resolvable:
            lines.append(f"  {r.id}: auto-resolved, but needed a human")
        if r.label.auto_resolvable and not r.auto_resolved:
            lines.append(f"  {r.id}: sent to a human, but could be auto-resolved")
    return "\n".join(lines)


def evaluate(settings: Settings) -> list[Result]:
    tickets = json.loads((settings.data_dir / "tickets.json").read_text(encoding="utf-8"))
    labels = json.loads((settings.data_dir / "labels.json").read_text(encoding="utf-8"))
    orchestrator = build_orchestrator(settings, build_llm(settings, redis_client=None))
    results = []
    for ticket in tickets:
        ctx = RunContext(TicketIn.model_validate(ticket))
        outcome = orchestrator.run(ctx, lambda _: None)
        results.append(
            Result(
                id=ticket["id"],
                label=Label.model_validate(labels[ticket["id"]]),
                intent=ctx.classification.intent if ctx.classification else None,
                auto_resolved=outcome.action == Action.AUTO_RESOLVE,
            )
        )
    return results


def main() -> None:
    settings = Settings()
    results = evaluate(settings)
    print(f"Provider: {settings.llm_provider}, {len(results)} tickets\n")
    print(report(results))
    if settings.llm_provider == "fake":
        print("\nThe fake model is keyword rules: this checks the pipeline, not model quality.")


if __name__ == "__main__":
    main()
