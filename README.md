# ticket-triage-agents

A support ticket triage service where an AI agent does the work. A ticket comes in; the agent
classifies it, gathers context, drafts a resolution, and either resolves it or hands it to a
human with a priority.

> **This is a demo.** The company, customers, tickets, past tickets and knowledge base are all
> invented. Nothing is ever sent to a customer: "auto-resolved" is a status in a database.

## Architecture

```mermaid
flowchart TD
    Client -->|POST /tickets| API[FastAPI]
    API -->|dedupe| Redis[(Redis)]
    API -->|PII redacted| Orch{{Orchestrator agent<br/>picks the next tool each turn}}

    Orch --> Classify[classify_intent<br/><i>sub-agent</i>]
    Orch --> Summarize[summarize_ticket]
    Orch --> KB[search_knowledge_base]
    Orch --> Customer[lookup_customer]
    Orch --> Similar[find_similar_tickets]
    Orch --> Propose[propose_resolution<br/><i>sub-agent</i>]
    Orch --> Auto[auto_resolve]
    Orch --> Route[route_to_queue]

    Auto --> Guard{Guardrails}
    Guard -->|denied, agent is told why| Orch
    Guard -->|allowed| Done[auto_resolved]
    Route --> Queue[pending_review]
    Orch -.->|step limit, token budget or error| Queue
    Queue -->|POST /tickets/id/review| Human[approved or rejected]

    Orch & Classify & Summarize & Propose --> LLM[LLM interface<br/>redact, then cache, then provider]
    LLM <--> Redis
    LLM --> Provider[Anthropic or offline fake]
    API --> PG[(PostgreSQL<br/>tickets and traces)]
```

### The path of a ticket

```mermaid
sequenceDiagram
    actor Customer
    participant API
    participant Redis
    participant DB as PostgreSQL
    participant Agent as Orchestrator
    participant LLM
    actor Human as Human reviewer

    Customer->>API: POST /tickets
    API->>Redis: Seen this exact ticket recently?
    alt Duplicate
        API->>DB: Load the earlier ticket
        API-->>Customer: 200, earlier result
    else New ticket
        API->>DB: Save as processing
        API->>Agent: Ticket with PII redacted
        loop Until there is an outcome or a limit is hit
            Agent->>LLM: Ticket and tool results so far
            LLM-->>Agent: Next tool to call
            Agent->>Agent: Run the tool
            Agent->>DB: Save the trace steps
        end
        Agent-->>API: auto_resolve or route_to_queue
        API->>DB: Save the result
        API-->>Customer: 201, result
    end
    opt Ticket is pending_review
        Human->>API: POST /tickets/{id}/review
        API->>DB: Save approved or rejected
    end
```

### Ticket statuses

```mermaid
stateDiagram-v2
    [*] --> processing: POST /tickets
    processing --> auto_resolved: guardrails allow it
    processing --> pending_review: routed, limit hit or error
    pending_review --> approved: human approves
    pending_review --> rejected: human rejects
    auto_resolved --> [*]
    approved --> [*]
    rejected --> [*]
```

## Workflow vs agent

A **workflow** is a path written in code: classify, then summarize, then search, then decide.
An **agent** is given tools and a goal, and the model picks the next step from what it has seen.

Triage is a borderline case, so here is the honest trade-off:

| | Workflow | Agent (this repo) |
|---|---|---|
| Path | Same steps for every ticket | Varies: a security report skips the knowledge base |
| Cost and latency | Lower, predictable | Higher, varies, needs limits |
| New situation | Needs a new branch in code | Can recover, e.g. search again or give up and route |
| Debugging | Read the code | Read the trace |

An agent makes sense here because tickets differ in what context they need, and a wrong turn can
be recovered from. If your tickets all need the same four steps, build the workflow.

**The agent chooses the path; code decides what is allowed.** The step limit, token budget and
guardrails live outside the model, so a confused or manipulated model can waste a few tokens but
cannot auto-resolve a billing ticket.

### The agent loop

```mermaid
flowchart TD
    Start([Redacted ticket]) --> Limits{Steps and tokens left?}
    Limits -->|no| Human([Human queue])
    Limits -->|yes| Ask[Model reads the transcript<br/>and picks tool calls]
    Ask -->|model failure| Human
    Ask --> Any{Any tool calls?}
    Any -->|no| Nudge[Remind it to finish] --> Limits
    Any -->|yes| Run[Validate arguments, run the tool<br/>and record a trace step]
    Run --> Outcome{Outcome set?}
    Outcome -->|auto_resolve allowed| Resolved([Auto-resolved])
    Outcome -->|route_to_queue| Human
    Outcome -->|no: result, error or denial| Back[Add the result to the transcript] --> Limits
```

The loop itself is in [`orchestrator.py`](src/triage/orchestrator.py), about 135 lines with no
agent framework.

## Run it

You need Docker. No API key: the default model is an offline fake.

```bash
docker compose up --build --wait
```

Send the 20 sample tickets and print what happened (needs [uv](https://docs.astral.sh/uv/)):

```bash
uv run python scripts/send_samples.py
```

```text
ticket                                    intent           priority  action          confidence  steps  cost
T02 Export to CSV                         how_to           normal    auto_resolve    0.90        4      $0.0227
T03 Charged twice this month              billing          high      route_to_queue  0.95        6      $0.0313
T04 Someone logged in from another count  security         urgent    route_to_queue  0.80        4      $0.0196
...
8 auto-resolved, 12 sent to a human
```

`steps` counts orchestrator turns. With the fake model, tokens are estimated and the cost is
simulated. The script ends with ready-made commands to review a waiting ticket and read its trace.
Interactive API docs are at <http://localhost:8000/docs>.

| Endpoint | What it does |
|---|---|
| `POST /tickets` | Triage a ticket. Returns 201, or 200 with the earlier result for a duplicate |
| `GET /tickets/{id}` | The ticket, its status and the proposed resolution |
| `GET /tickets/{id}/trace` | Every agent step: tool, arguments, result, tokens, cost, latency |
| `POST /tickets/{id}/review` | `{"decision": "approve" or "reject", "reviewer": "...", "note": "..."}` |

### Use a real model

```bash
cp .env.example .env   # set LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY
docker compose up --build --wait
```

This makes billed calls. The default model is `claude-opus-5-6`; change it with `LLM_MODEL`. To
use another vendor, implement the one-method `LLM` protocol in
[`llm/base.py`](src/triage/llm/base.py).

### Tests and evaluation

```bash
uv run pytest                        # offline, no services needed
uv run python scripts/evaluate.py    # accuracy and auto-resolve precision
```

The PostgreSQL storage tests are skipped unless `TEST_DATABASE_URL` is set. CI always runs them.

Evaluation with the fake model:

```text
Classification accuracy: 17/20 (85%)
Auto-resolve precision:  8/8 (100%)
Auto-resolve recall:     8/9 (89%)
```

**These numbers do not measure an AI model.** The fake is a set of keyword rules, so they only
show that the pipeline works. To score a real model, run
`LLM_PROVIDER=anthropic uv run --env-file .env python scripts/evaluate.py`.

## Guardrails

- **PII redaction** wraps the LLM client itself, so no call can skip it. The cache sits behind it.
  Traces and logs hold redacted text only. Tickets are stored in PostgreSQL as received, because
  the human reviewer needs the original.
- **Auto-resolve is checked in code.** It is denied for billing and security intents, when
  classification or resolution confidence is below 0.75, when the ticket mentions a high-risk topic
  such as a refund (even if classified as something else), or when the reply does not cite an
  article that was really retrieved.
- **Tools use the ticket, not the model's version of it.** The model cannot look up another
  customer or claim its own confidence, which limits what a prompt injection can do.
- **Structured outputs** are validated with Pydantic, with one chance to correct a mistake.
- **Failures go to a human:** step limit, token budget, model refusal, API failure or a bug.

## Known limits

- All data is mock data, and 20 tickets are far too few to trust a percentage.
- The same author wrote the tickets, the labels and the fake model's rules.
- The Anthropic provider is tested with stubbed responses, not against the live API.
- Confidence is the model's own estimate and is not calibrated. Tune the threshold on real data.
- The vector store is TF-IDF: it matches words, not meaning. Swap in embeddings for a larger
  knowledge base.
- `find_similar_tickets` searches a fixed mock history, not tickets processed by this service.
- Redaction uses regular expressions. It misses names, postal addresses and unusual formats.
- `POST /tickets` waits for the agent to finish. With a real model that takes a while, and a crash
  in the middle leaves the ticket in `processing`. A production version needs a job queue.
- The token budget is checked before each turn, so a run can go over it by one turn.
- There is no authentication, so Compose publishes the API on localhost only. There is also no
  endpoint that lists the review queue; query `tickets` where `status = 'pending_review'`.
- An identical ticket sent after the 10-minute dedupe window runs again, mostly from the LLM
  cache, so its cost shows as near zero.
