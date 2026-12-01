<div align="center">
  <h1>Multi-Agent Orchestrator</h1>
  <p><strong>A production-oriented multi-agent orchestration framework built with FastAPI, LangGraph, PostgreSQL, Redis, ChromaDB, and OpenTelemetry.</strong></p>
  <p>Breaks down complex natural-language requests into dependency-ordered execution graphs, delegates subtasks to tool-bounded specialist agents, validates results through a Reviewer loop, persists cross-session memory, escalates high-risk actions to human operators, and supports full OTel observability with deterministic checkpoint replay.</p>

  <p>
    <a href="https://github.com/rajsinghal830/multi-agent-orchestrator"><img src="https://img.shields.io/github/license/rajsinghal830/multi-agent-orchestrator" alt="License" /></a>
    <a href="https://github.com/rajsinghal830/multi-agent-orchestrator"><img src="https://img.shields.io/github/languages/top/rajsinghal830/multi-agent-orchestrator" alt="Top Language" /></a>
    <a href="https://github.com/rajsinghal830/multi-agent-orchestrator/issues"><img src="https://img.shields.io/github/issues/rajsinghal830/multi-agent-orchestrator" alt="Issues" /></a>
    <a href="https://github.com/rajsinghal830/multi-agent-orchestrator/stargazers"><img src="https://img.shields.io/github/stars/rajsinghal830/multi-agent-orchestrator" alt="Stars" /></a>
  </p>

  <p>
    <a href="#system-architecture">Architecture</a> •
    <a href="#agent-roster--tool-permissions">Agents &amp; Tools</a> •
    <a href="#e2e-test-suite">E2E Tests</a> •
    <a href="#api-reference">API Reference</a> •
    <a href="#web-dashboard--operational-consoles">Dashboard</a> •
    <a href="#quickstart--docker-setup">Setup</a> •
    <a href="#running-the-demo">Demo</a>
  </p>
</div>

---

<details>
  <summary><strong>Table of Contents</strong></summary>
  <ul>
    <li><a href="#core-capabilities">Core Capabilities</a></li>
    <li><a href="#system-architecture">System Architecture</a></li>
    <li><a href="#agent-roster--tool-permissions">Agent Roster &amp; Tool Permissions</a></li>
    <li><a href="#e2e-test-suite">E2E Test Suite</a></li>
    <li><a href="#api-reference">API Reference</a></li>
    <li><a href="#web-dashboard--operational-consoles">Web Dashboard &amp; Operational Consoles</a></li>
    <li><a href="#quickstart--docker-setup">Quickstart &amp; Docker Setup</a></li>
    <li><a href="#running-the-demo">Running the Demo</a></li>
    <li><a href="#engineering-design-decisions">Engineering Design Decisions</a></li>
    <li><a href="#known-limitations">Known Limitations</a></li>
    <li><a href="#repository-structure">Repository Structure</a></li>
  </ul>
</details>

---

## Core Capabilities

| Capability | Description |
| :--- | :--- |
| **Multi-Agent Task Delegation** | A Supervisor agent parses complex goals into dependency graphs and dispatches subtasks to isolated specialists (Research, Data Analysis, Writing, Code Execution). |
| **Persistent LangGraph State Machine** | Typed graph transitions backed by LangGraph's native `AsyncPostgresSaver` checkpointing at every node boundary for crash resilience and pause/resume workflows. |
| **Hybrid Dual-Memory Layer** | Combines Redis for low-latency short-term execution state with ChromaDB for long-term semantic retrieval, paired with scheduled Celery memory decay. |
| **Self-Hosted OTel Observability** | A local OpenTelemetry collector captures full span trees, prompt/response payloads, token counts, and USD cost rollups directly into PostgreSQL. |
| **Human-in-the-Loop (HITL) Guardrails** | A policy engine intercepts sensitive actions (such as mutating SQL queries), pauses graph execution, and pushes real-time WebSocket alerts via Redis Pub/Sub to the Review UI. |
| **Deterministic Checkpoint Replay** | Re-runs any historical task forward from a saved LangGraph `checkpoint_id`, with optional payload overrides for side-by-side output comparison. |

---

## System Architecture

The diagram below illustrates the full request lifecycle across the FastAPI gateway, LangGraph state loop, tool registry, hybrid memory layer, HITL notification pipeline, and OpenTelemetry trace store:

```mermaid
flowchart LR
    Client[Client / React UI] <-->|REST & WebSockets| API[FastAPI Orchestration API]
    API --> LG[LangGraph Runtime State Machine]

    subgraph Execution Graph
        direction TB
        Intake[intake] --> Plan[plan - Supervisor]
        Plan --> Dispatch[dispatch]
        Dispatch --> Specialists[Specialist Agents]
        Specialists --> Review[review - Reviewer Agent]
        Review -->|Approved| Synth[synthesize]
        Review -->|Rejected| Dispatch
        Review -->|Sensitive Action| HITL[Human Escalation Pause]
    end

    LG --- Intake
    LG <--> Ckpt[(PostgreSQL AsyncPostgresSaver)]
    Specialists <--> Tools[Tool Registry: Native + MCP]
    LG <--> Mem[Memory Manager]
    Mem <--> Redis[(Redis Short-Term)]
    Mem <--> Chroma[(ChromaDB Long-Term)]

    HITL --> PubSub[Redis Pub/Sub] --> ReviewUI[React Review Console]
    LG --> OTel[OTel Collector] --> Spans[(PostgreSQL Trace Store)]
```

### Key Architectural Highlights

1. **Native PostgreSQL Checkpointing:** Every node boundary writes state to LangGraph's native `checkpoints` and `checkpoint_blobs` tables via `AsyncPostgresSaver`. Both HITL pause/resume and historical replay read directly from these checkpoints, preventing state loss across container restarts.
2. **Unified Native + MCP Tool Registry:** Internal Python tools and external **Model Context Protocol (MCP)** tool servers are exposed behind one unified execution interface with per-agent allowlists.
3. **Zero-SaaS Telemetry Pipeline:** OpenTelemetry spans emitted from graph nodes, LLM providers, and tool calls flow through a local OTel Collector straight into PostgreSQL (`trace_spans`), keeping prompt payloads private and eliminating third-party observability costs.
4. **Memory-Augmented Planning:** Before decomposing a request, the Supervisor queries ChromaDB for relevant prior outcomes, domain facts, and user preferences to improve plan accuracy.

---

## Agent Roster & Tool Permissions

Each agent operates under a dedicated system prompt and a strict tool allowlist to enforce least privilege and prevent uncontrolled tool invocation:

| Agent | Responsibilities | Allowed Tools | LLM Routing |
| :--- | :--- | :--- | :--- |
| **Supervisor** | Task decomposition, dependency ordering, final response synthesis | Memory Read | Gemini `gemini-3.6-flash` (Default) / Claude / Groq |
| **Research Specialist** | Web lookups, document inspection, and fact extraction | `web_search`, `file_read` | Multi-provider fallback |
| **Data Analysis Specialist** | SQL querying, dataset inspection, and metric computation | `db_query`, `sandboxed_code_exec` | Multi-provider fallback |
| **Writing Specialist** | Report structuring, formatting, and executive summaries | Memory Read | Multi-provider fallback |
| **Code Execution Specialist** | Python script execution and algorithmic validation | `sandboxed_code_exec` | Multi-provider fallback |
| **Reviewer Agent** | Schema/quality rubric verification, retry feedback, and HITL escalation | Validation Engine | Multi-provider fallback |

---

## E2E Test Suite

An end-to-end integration test suite verifies the full orchestration stack against live PostgreSQL, Redis, and ChromaDB containers:

```bash
docker exec agent_api pytest tests/e2e -v --asyncio-mode=auto
```

| Test Suite | Verified Workflow | Status |
| :--- | :--- | :---: |
| `test_plan_decomposition.py` | Supervisor converts natural-language input into a dependency-ordered execution plan | **PASS** |
| `test_specialist_tool_use.py` | Research specialist invokes `web_search` and attaches attributes to OTel spans | **PASS** |
| `test_reviewer_rejection_retry.py` | Low-quality output triggers Reviewer rejection and routes feedback for subtask retry | **PASS** |
| `test_memory_informs_planning.py` | Semantic records from ChromaDB are injected into the Supervisor's planning context | **PASS** |
| `test_human_escalation_timing.py` | Sensitive action pauses execution and resumes cleanly once an operator posts a decision | **PASS** |
| `test_agent_failure_recovery.py` | Unhandled tool exception transitions task status cleanly to `failed` | **PASS** |

---

## API Reference

Interactive OpenAPI (Swagger) documentation is available at `http://localhost:8000/docs` once the stack is running.

### 1. Submit a Task (`POST /tasks`)

```bash
curl -X POST "http://localhost:8000/tasks" \
  -H "Content-Type: application/json" \
  -d '{
    "request_text": "Analyze quarterly customer retention metrics from the database, compare against SaaS benchmarks, and compile an executive brief."
  }'
```

### 2. Retrieve Trace Tree & Cost Rollup (`GET /tasks/{id}/trace`)

```bash
curl -X GET "http://localhost:8000/tasks/8c4f21a0-91b7-4e2d-a512-3f9b7d6e1042/trace"
```

**Example Response:**

```json
{
  "task_id": "8c4f21a0-91b7-4e2d-a512-3f9b7d6e1042",
  "spans": [
    {
      "span_id": "f4a91c20",
      "name": "NODE plan",
      "duration_ms": 847,
      "cost_usd": 0.000142,
      "attributes": {
        "checkpoint_id": "9b21e67c-41ad-49f3-8c11-7e50d23a901b",
        "llm.prompt_tokens": 1842,
        "llm.completion_tokens": 312
      }
    }
  ],
  "total_cost_usd": 0.000432
}
```

### 3. Replay Task from Checkpoint (`POST /tasks/{id}/replay`)

```bash
curl -X POST "http://localhost:8000/tasks/8c4f21a0-91b7-4e2d-a512-3f9b7d6e1042/replay" \
  -H "Content-Type: application/json" \
  -d '{
    "checkpoint_id": "9b21e67c-41ad-49f3-8c11-7e50d23a901b",
    "input_override": {
      "t1_input": "Limit the benchmark comparison to B2B developer tools."
    }
  }'
```

---

## Web Dashboard & Operational Consoles

The React + TypeScript frontend (`http://localhost:3000`) includes three dedicated views for real-time operations and debugging:

1. **Human Review Queue (`/reviews`):** Subscribes to live WebSocket alerts when a policy rule halts execution. Operators inspect the proposed action and issue `APPROVE_ACTION`, `REJECT`, `MODIFY`, or `TAKE_OVER` decisions.
2. **Trace Explorer (`/traces`):** Renders hierarchical OTel span trees with color-coded node types, prompt/response payload drawers, token usage breakdowns, USD cost rollups, and interactive checkpoint replay triggers.
3. **Memory Inspector (`/memory`):** Displays active short-term Redis cache entries alongside long-term ChromaDB semantic memories, importance scores, and Celery decay status.

---

## Quickstart & Docker Setup

### Prerequisites
- Docker and Docker Compose
- A Google Gemini API key (or set `MOCK_PROVIDERS=true` for offline dry runs)

### 1. Clone and Configure Environment

```bash
git clone https://github.com/rajsinghal830/multi-agent-orchestrator.git
cd multi-agent-orchestrator
cp .env.example .env
```

Update `.env` with your credentials:

```env
GEMINI_API_KEY="your-gemini-api-key-here"
DEFAULT_MODEL_GEMINI="gemini-3.6-flash"
MOCK_PROVIDERS=false
```

### 2. Launch the Full Stack

```bash
docker-compose up --build
```

This starts **PostgreSQL 15**, **Redis 7**, **ChromaDB**, the **OTel Collector**, **Celery Worker**, **Celery Beat**, the **FastAPI Backend** (`http://localhost:8000`), and the **Vite React Frontend** (`http://localhost:3000`).

---

## Running the Demo

Run the scripted end-to-end demo to observe task decomposition, tool invocation, reviewer rejection-and-retry, HITL pause/resume, semantic memory injection, and checkpoint replay:

```bash
bash demo/demo.sh
```

Or run the Python scenario directly:

```bash
python demo/demo_scenario.py
```

---

## Engineering Design Decisions

- **LangGraph over a Custom State Machine:** LangGraph provides typed state definitions, conditional edges, and built-in PostgreSQL checkpointing (`AsyncPostgresSaver`). Saving state at every node transition keeps HITL pause/resume resilient across API restarts without custom serialization boilerplate.
- **Native MCP Support:** Implementing the Model Context Protocol makes it straightforward to plug in external tool servers (filesystems, browsers, external APIs) without modifying specialist agent logic.
- **React + TypeScript over Streamlit:** Real-time WebSocket review notifications, interactive span trees, and side-by-side checkpoint replay comparisons require persistent client state that clashes with Streamlit's full-script rerun lifecycle.
- **Self-Hosted OpenTelemetry in PostgreSQL:** Persisting spans locally removes third-party telemetry costs, keeps sensitive prompt payloads within your infrastructure, and works in air-gapped or local environments.

---

## Known Limitations

1. **Subprocess-Level Code Sandboxing (`sandboxed_exec`):** Code execution currently enforces subprocess timeouts and stripped environment variables rather than Linux `seccomp`/`nsjail` namespace isolation. Multi-tenant production deployments should isolate execution inside ephemeral containers.
2. **JSON-Parsed Supervisor Planning:** Due to nested dictionary schema constraints in the Gemini `response_schema` API, Supervisor plans are parsed via `json.loads` and validated with `Plan(**plan_dict)` rather than native structured output enforcement.
3. **Process-Local Span-to-Task Mapping:** `_SPAN_TASK_MAP` currently resolves `span_id` to `task_id` in process memory. Scaling specialists across distributed worker nodes requires migrating this lookup table to Redis.
4. **Free-Tier LLM Rate Limits:** Running repeated live E2E runs against Gemini's free tier (500 req/day) can trigger HTTP `429` responses. Exponential backoff (up to 10 retries, 120s max delay) is implemented in `app/providers/gemini.py`, and local development can bypass live API calls with `MOCK_PROVIDERS=true`.

---

## Repository Structure

```text
multi-agent-orchestrator/
├── backend/
│   ├── app/
│   │   ├── agents/          # Supervisor, Specialist, and Reviewer agents
│   │   ├── api/routes/      # FastAPI routers (Tasks, Reviews, Memory, Traces)
│   │   ├── core/            # Configuration, Pydantic schemas, cost tracking
│   │   ├── graph/           # LangGraph nodes, graph builder, Postgres checkpointer
│   │   ├── hitl/            # Escalation policy engine & approval queue
│   │   ├── memory/          # Redis short-term, ChromaDB long-term, Celery decay
│   │   ├── observability/   # OpenTelemetry setup & PostgresSpanProcessor
│   │   ├── providers/       # Gemini, Claude, and Groq client wrappers
│   │   ├── replay/          # Checkpoint replay engine
│   │   └── tools/           # Tool registry, web_search, db_query, sandboxed_exec, MCP client
│   ├── db/                  # SQLAlchemy models & migrations
│   └── tests/e2e/           # 6 E2E integration test suites
├── frontend/                # React + TypeScript Vite dashboard
├── demo/                    # Scripted demo scenario & bash wrapper
├── docs/                    # Architecture documentation assets
├── .github/workflows/       # CI & security scanning pipelines
├── docker-compose.yml       # Full multi-container deployment
└── README.md
```

---

<div align="center">
  <sub>Built by <a href="https://github.com/rajsinghal830">Raj Singhal</a> — Multi-Agent Orchestration Framework</sub>
</div>