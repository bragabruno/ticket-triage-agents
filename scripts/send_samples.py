"""Send every sample ticket to a running API and print what the agent did.

Usage: uv run python scripts/send_samples.py [--url http://localhost:8000]
"""

import argparse
import json
from typing import Any

import httpx

from triage.config import Settings

COLUMNS = ("ticket", "intent", "priority", "action", "confidence", "steps", "cost")


def row(name: str, ticket: dict[str, Any]) -> tuple[str, ...]:
    confidence = ticket["confidence"]
    return (
        name,
        ticket["intent"] or "-",
        ticket["priority"] or "-",
        ticket["action"] or "-",
        "-" if confidence is None else f"{confidence:.2f}",
        str(ticket["steps"]),
        f"${ticket['cost_usd']:.4f}",
    )


def print_table(rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(line[i]) for line in [COLUMNS, *rows]) for i in range(len(COLUMNS))]
    rule = tuple("-" * width for width in widths)
    for line in [COLUMNS, rule, *rows]:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    url = parser.parse_args().url
    samples = json.loads((Settings().data_dir / "tickets.json").read_text(encoding="utf-8"))

    rows, results, duplicates = [], [], 0
    with httpx.Client(base_url=url, timeout=300) as client:
        for sample in samples:
            response = client.post("/tickets", json=sample)
            response.raise_for_status()
            ticket = response.json()
            duplicates += response.status_code == httpx.codes.OK
            results.append(ticket)
            rows.append(row(f"{sample['id']} {sample['subject'][:36]}", ticket))

    print_table(rows)
    resolved = sum(ticket["action"] == "auto_resolve" for ticket in results)
    cost = sum(ticket["cost_usd"] for ticket in results)
    print(f"\n{resolved} auto-resolved, {len(results) - resolved} sent to a human, ${cost:.4f}")
    if results[0]["model"] == "fake":
        print("Model: fake. Tokens are estimated, so the cost is simulated and nothing was billed.")
    if duplicates:
        print(f"{duplicates} were recent duplicates: the API returned the earlier result.")
    if waiting := next((t for t in results if t["status"] == "pending_review"), None):
        review = json.dumps({"decision": "approve", "reviewer": "me"})
        print(f"\nReview one:  curl -X POST {url}/tickets/{waiting['id']}/review \\")
        print(f"  -H 'Content-Type: application/json' -d '{review}'")
        print(f"Its trace:   curl {url}/tickets/{waiting['id']}/trace")


if __name__ == "__main__":
    main()
