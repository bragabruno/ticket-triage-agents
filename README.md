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
