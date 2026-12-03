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
    <li><a href="#real-world-machine-learning-pipeline">Real-World ML Pipeline</a></li>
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
| **Predictive Risk & Drift Monitoring** | A locally trained churn-risk model scores customer records through the `predict_risk` tool, while KS-based feature drift monitoring and a retrain endpoint keep model health observable. |
| **Real-Data ML Pipeline** | Reproducible UCI Iranian Churn training with five algorithms, stratified CV, validation-based champion selection, untouched test evaluation, calibration, model registry, and per-model drift monitoring. |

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
| **Data Analysis Specialist** | SQL querying, dataset inspection, metric computation, and churn-risk scoring | `db_query`, `file_read`, `file_write`, `predict_risk` | Multi-provider fallback |
| **Writing Specialist** | Report structuring, formatting, and executive summaries | Memory Read | Multi-provider fallback |
| **Code Execution Specialist** | Python script execution and algorithmic validation | `sandboxed_code_exec` | Multi-provider fallback |
| **Reviewer Agent** | Schema/quality rubric verification, retry feedback, and HITL escalation | Validation Engine | Multi-provider fallback |

---

## E2E Test Suite

An end-to-end integration test suite verifies the full orchestration stack against live PostgreSQL, Redis, and ChromaDB containers. The production API image does not include dev test dependencies, so install them in the running container before executing the test commands below:

```bash
docker exec agent_api pip install --no-cache-dir pytest pytest-asyncio pytest-timeout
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

### Machine Learning Unit Tests

The synthetic model, real-data pipeline, model registry, drift isolation, and `/models` API endpoints have isolated unit coverage:

```bash
docker exec agent_api pytest tests/unit -q
```

Local equivalent:

```bash
cd backend
python -m pytest tests/unit -q
```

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

### 4. Model Health (`GET /models/health`)

Returns the active model version, accuracy, F1 score, latest KS drift statistics, per-feature drift details, sample-window status, and whether retraining is enabled.

```bash
curl -X GET "http://localhost:8000/models/health"
```

**Example Response:**

```json
{
  "model_version": 1,
  "accuracy": 0.7133,
  "f1_score": 0.4691,
  "latest_drift_score": 0.0,
  "latest_drift_p_value": 1.0,
  "latest_feature_drift": {},
  "drift_status": "insufficient_samples",
  "drift_alpha": 0.05,
  "drift_insufficient_data": true,
  "latest_drift_computed_at": null,
  "drift_window_size": 0,
  "drift_min_samples": 5,
  "trained_at": "2026-12-01T18:44:01.238222+00:00",
  "training_samples": 1200,
  "feature_count": 8,
  "retrain_enabled": false
}
```

### 5. Retrain Risk Model (`POST /models/retrain`)

Retrains on a fresh synthetic sample, increments the model version, resets the drift window, and returns the updated metrics. This endpoint requires a server-side admin bearer token. It is disabled with `403` when `MODEL_ADMIN_TOKEN` is empty; missing or invalid tokens receive `401`. Set the token in the API environment (for Docker, `.env`) and restart the API before calling it.

```bash
# Use the same value that the API process reads from MODEL_ADMIN_TOKEN.
export MODEL_ADMIN_TOKEN="your-long-random-admin-token"
curl -X POST "http://localhost:8000/models/retrain" \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN"
```

### 6. Predict Customer Risk (`POST /models/predict`)

Scores a customer record with the active model. All eight features are required, numeric values must be finite, and `contract_type` must be `0` (month-to-month), `1` (one year), or `2` (two year). The response is produced by the real model; the endpoint does not fabricate predictions.

```bash
curl -X POST "http://localhost:8000/models/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 8,
    "monthly_charges": 110.5,
    "total_charges": 884.0,
    "support_calls": 5,
    "payment_delay_days": 14,
    "contract_type": 0,
    "usage_growth": -0.12,
    "num_services": 2
  }'
```

**Example Response:**

```json
{
  "risk_score": 0.8432,
  "churn_probability": 0.8432,
  "risk_label": "high",
  "threshold": 0.5,
  "model_version": 1,
  "drift_score": 0.0,
  "drift_p_value": 1.0,
  "feature_drift": {},
  "drift_status": "insufficient_samples",
  "drift_alpha": 0.05,
  "drift_insufficient_data": true,
  "drift_window_size": 1
}
```

### 7. Available Models (`GET /models/available`)

Lists the synthetic demo model and every registered real-data model, including active/default status, algorithm, version, threshold, and summary metrics. Use the returned `model_id` with the model-specific endpoints below.

```bash
curl -X GET "http://localhost:8000/models/available"
```

### 8. Model Comparison (`GET /models/comparison`)

Returns validation and test metrics for all real-data models. Synthetic demo metrics are returned separately under `synthetic_demo` because they are not directly comparable to the UCI dataset.

```bash
curl -X GET "http://localhost:8000/models/comparison"
```

### 9. Dataset Information (`GET /models/dataset`)

Returns dataset provenance, license, citation, checksum verification, row counts, class distribution, duplicate/missing-value statistics, feature schema, leakage warnings, and limitations. No filesystem path is exposed.

```bash
curl -X GET "http://localhost:8000/models/dataset"
```

### 10. Model Metrics (`GET /models/{model_id}/metrics`)

Returns the selected model's validation/test/CV metrics, calibration report, confusion matrix, training duration, prediction latency, feature schema, active status, and provenance.

```bash
curl -X GET "http://localhost:8000/models/iranian-churn-lightgbm-v1/metrics"
```

### 11. Predict With a Selected Model (`POST /models/{model_id}/predict`)

Runs a model-specific prediction. The `features` object is validated against that model's exact schema; missing, extra, non-finite, out-of-range, or invalid categorical values return `422` with structured details. Inputs are never imputed or invented at the API boundary.

```bash
curl -X POST "http://localhost:8000/models/iranian-churn-lightgbm-v1/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "call_failure": 5,
      "complains": 1,
      "subscription_length": 24,
      "charge_amount": 4,
      "seconds_of_use": 1800,
      "frequency_of_use": 80,
      "frequency_of_sms": 40,
      "distinct_called_numbers": 25,
      "age_group": 3,
      "tariff_plan": 1,
      "status": 1,
      "age": 35,
      "customer_value": 420.5
    }
  }'
```

### 12. Train Real-Data Models (`POST /models/train`)

Admin-protected. Trains Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and LightGBM on the real dataset, selects the champion by validation PR-AUC, evaluates it once on the untouched test split, and registers all models. Requires `Authorization: Bearer $MODEL_ADMIN_TOKEN`.

```bash
curl -X POST "http://localhost:8000/models/train" \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"activate": true, "quick": false, "cv_folds": 5, "tune": true}'
```

### 13. Activate a Model (`POST /models/{model_id}/activate`)

Admin-protected. Marks a registered real-data model active and resets that model's drift monitoring window.

```bash
curl -X POST "http://localhost:8000/models/iranian-churn-random-forest-v1/activate" \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN"
```

---

## Web Dashboard & Operational Consoles

The React + TypeScript frontend (`http://localhost:3000`) includes four dedicated views for real-time operations and debugging:

1. **Human Review Queue (`/reviews`):** Subscribes to live WebSocket alerts when a policy rule halts execution. Operators inspect the proposed action and issue `APPROVE_ACTION`, `REJECT`, `MODIFY`, or `TAKE_OVER` decisions.
2. **Trace Explorer (`/traces`):** Renders hierarchical OTel span trees with color-coded node types, prompt/response payload drawers, token usage breakdowns, USD cost rollups, and interactive checkpoint replay triggers.
3. **Memory Inspector (`/memory`):** Displays active short-term Redis cache entries alongside long-term ChromaDB semantic memories, importance scores, and Celery decay status.
4. **Model Intelligence (`/models`):** Shows the synthetic demo metrics, drift statistic/p-value, sample-window progress, and per-feature drift bars, plus a real-data portfolio with model selector, dataset provenance, validation/test comparison, accuracy/F1/ROC-AUC/PR-AUC charts, confusion matrix, calibration, training metadata, dynamic schema-driven prediction, and admin-token-gated training/activation.

---

## Real-World Machine Learning Pipeline

The repository now includes a reproducible, CPU-friendly pipeline for the **UCI Iranian Churn Dataset**. The original synthetic demo model remains available separately and is never silently substituted for the real dataset.

### Dataset Attribution

| Property | Value |
| :--- | :--- |
| Dataset | Iranian Churn Dataset |
| Source | [UCI Machine Learning Repository, dataset 563](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) |
| DOI | `10.24432/C5JW3Z` |
| License | **CC BY 4.0** |
| Citation | Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z. |
| Local file | `backend/data/raw/iranian_churn.csv` |
| CSV SHA-256 | `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1` |
| Raw rows / columns | 3,150 / 14 |
| Rows after duplicate removal | 2,850 |
| Features | 13 |
| Target | `churn` (0 = retained, 1 = churned) |
| Class distribution after deduplication | 2,404 retained / 446 churned (15.65% churn) |
| Missing values | 0 |
| Exact duplicate rows removed | 300 |

The dataset contains first-nine-month customer aggregates and an end-of-twelve-month churn label. See `backend/data/README.md` for the download/checksum instructions and full leakage review.

### Feature Schema

| Feature | Type | Description |
| :--- | :--- | :--- |
| `call_failure` | numeric | Number of call failures during the first 9 months. |
| `complains` | categorical (0/1) | Whether the customer complained during the first 9 months. |
| `subscription_length` | numeric | Number of months subscribed. |
| `charge_amount` | ordinal numeric | Charge band; 0 is the lowest band, 10 appears in the released data. |
| `seconds_of_use` | numeric | Total call duration in seconds. |
| `frequency_of_use` | numeric | Number of calls. |
| `frequency_of_sms` | numeric | Number of SMS messages. |
| `distinct_called_numbers` | numeric | Number of distinct phone numbers called. |
| `age_group` | categorical (1-5) | Ordinal age band. |
| `tariff_plan` | categorical (1/2) | 1 = pay-as-you-go, 2 = contractual. |
| `status` | categorical (1/2) | 1 = active, 2 = non-active; temporal leakage risk is documented. |
| `age` | numeric | Customer age in years. |
| `customer_value` | numeric | Calculated customer value supplied by the dataset authors. |

### Preprocessing and Leakage Controls

- Target `churn` is excluded from every feature matrix.
- Exact duplicate rows are removed before splitting.
- Numeric features use training-only median imputation and standardization.
- Categorical features use training-only most-frequent imputation and one-hot encoding with unknown-category tolerance.
- The split is stratified **70% train / 15% validation / 15% test** with `random_state=42`.
- The preprocessing pipeline is fit on training data only; validation is used for model selection and threshold tuning; the test split is untouched until the champion is selected.
- `status` is flagged for temporal leakage review, and `customer_value` is flagged as a calculated field whose production definition should be verified.

### Models, Selection, and Evaluation

The pipeline trains and compares Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and LightGBM. Class balancing is applied where supported. Lightweight hyperparameter grids are evaluated with stratified cross-validation on the training split. The champion is selected by **validation PR-AUC**, with ROC-AUC and F1 as deterministic tie-breakers. The decision threshold is tuned only on validation data.

The following are actual results from the full UCI training run:

| Model | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC | Val PR-AUC | CV PR-AUC (mean ± std) | Test PR-AUC | Test ROC-AUC | Test F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9182 | 0.7581 | 0.7015 | 0.7287 | 0.9483 | 0.8005 | 0.7564 ± 0.0312 | — | — | — |
| Random Forest | 0.9533 | 0.8507 | 0.8507 | 0.8507 | 0.9767 | 0.8869 | 0.9196 ± 0.0105 | — | — | — |
| Gradient Boosting | 0.9579 | 0.8182 | 0.9403 | 0.8750 | 0.9827 | 0.9220 | 0.9291 ± 0.0052 | — | — | — |
| XGBoost | 0.9579 | 0.8451 | 0.8955 | 0.8696 | 0.9826 | 0.9283 | 0.9443 ± 0.0063 | — | — | — |
| **LightGBM (champion)** | **0.9673** | **0.9077** | **0.8806** | **0.8939** | **0.9845** | **0.9457** | **0.9529 ± 0.0050** | **0.9671** | **0.9921** | **0.8992** |

Champion test evaluation (`iranian-churn-lightgbm-v1`):

- Accuracy **0.9696**, precision **0.9355**, recall **0.8657**, F1 **0.8992**.
- ROC-AUC **0.9921**, PR-AUC **0.9671**.
- Confusion matrix: `[[357, 4], [9, 58]]` (TN, FP, FN, TP).
- Test Brier score **0.02577**; validation Brier score **0.03748**.
- Test metrics are reported only for the champion; the other models were not evaluated on the test split after selection.

### Training and Reproducibility

```bash
cd backend

# Download and verify the official UCI CSV (no synthetic fallback).
python scripts/download_dataset.py

# Full training: 5 models, stratified CV, tuning, champion selection.
python scripts/train_models.py \
  --activate \
  --json-output data/model_registry/training_report.json

# Fast local smoke run.
python scripts/train_models.py \
  --quick --max-rows 400 --cv-folds 2 --no-tune \
  --registry-dir data/model_registry_smoke
```

The full structured report is written to `backend/data/model_registry/training_report.json`. The active registry, model artifacts, drift baselines, and report are gitignored because they are generated artifacts.

**Pinned ML runtime:** `numpy==2.3.2`, `pandas==2.3.1`, `scikit-learn==1.7.1`, `scipy==1.16.0`, `joblib==1.5.1`, `xgboost-cpu==3.0.2`, and `lightgbm==4.7.0`. The `xgboost-cpu` distribution exposes the normal `xgboost` import while avoiding the large NVIDIA NCCL dependency. Retrain after changing any of these versions: joblib artifacts embed runtime metadata, and incompatible artifacts are rejected with a clear retrain error instead of producing a prediction.

### Model Registry and Drift Monitoring

- The registry tracks model id, version, algorithm, dataset/checksum, timestamp, validation/test/CV metrics, calibration, feature schema, artifact checksum, and active status.
- Artifacts are written atomically, with a checksum and model-id check before loading. A file lock prevents concurrent training runs.
- Each artifact records the Python and ML library versions used to create it. Loading verifies `library_versions`; missing or mismatched versions raise a clear `ModelArtifactError` that instructs the operator to retrain, rather than returning a generic prediction failure.
- The existing synthetic model is stored separately and is never overwritten by real-data training.
- Real-model drift uses KS tests for numeric features and chi-square goodness-of-fit for categorical features, with Benjamini-Hochberg correction and a configurable minimum window of 100 samples.
- Drift baselines and sample windows are isolated per model id/version. Below 100 samples the API reports `insufficient_samples`; it does not claim “no drift.”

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
# Optional: set a long random value to enable POST /models/retrain.
MODEL_ADMIN_TOKEN=""
```

### 2. Launch the Full Stack

```bash
docker-compose up --build
```

This starts **PostgreSQL 15**, **Redis 7**, **ChromaDB**, the **OTel Collector**, **Celery Worker**, **Celery Beat**, the **FastAPI Backend** (`http://localhost:8000`), and the **Vite React Frontend** (`http://localhost:3000`).

On first boot the backend trains the customer-risk model if no artifact exists at `backend/app/tools/artifacts/churn_risk_model.pkl`; later restarts load the saved artifact. Set `PREDICTIVE_MODEL_PATH` to store it elsewhere.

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
5. **Synthetic Risk Model:** `predict_risk` is trained on a reproducible synthetic churn dataset for demonstration and drift-monitoring workflows; it is not fitted on production customer data.
6. **Process-Local Drift Windows:** Drift statistics for both the synthetic demo and real-data models are maintained in memory per API worker, so multi-worker deployments observe independent windows until a retrain/activation or restart.
7. **Single Shared Admin Secret:** `POST /models/retrain`, `POST /models/train`, and model activation use one operator-supplied `MODEL_ADMIN_TOKEN`, not per-user RBAC. These operations are disabled by default until that environment variable is configured.
8. **Real Dataset Scope:** The UCI Iranian Churn dataset is a single-operator, 12-month sample. It contains 3,150 raw rows and 300 exact duplicates (2,850 remain). Results may not transfer to other markets or time periods, and it is not suitable as a production eligibility or credit decision system.
9. **Temporal Leakage Risk:** The `status` feature may describe account state near or after the churn window. `customer_value` is a calculated field whose production definition should be verified. The pipeline documents these risks rather than claiming they are resolved.
10. **Champion-Only Test Evaluation:** To keep the test split untouched, test metrics are computed only for the validation-selected champion. Non-champion models have validation/CV metrics only.
11. **CPU-Friendly Training:** Full training is intentionally lightweight and runs on a normal laptop CPU. The Docker image uses the CPU-only `xgboost-cpu==3.0.2` distribution (it exposes the normal `xgboost` import and avoids the 206 MB NVIDIA NCCL dependency), plus `lightgbm==4.7.0`, `scikit-learn==1.7.1`, and the pinned NumPy/Pandas/SciPy versions. The image installs `libgomp1` for the gradient-boosting runtimes and exposes training through the admin API and scripts.
12. **No Production Monitoring Backend:** Drift monitoring is in-process and does not yet persist every prediction or support distributed alerting. Production use would require a durable feature store, monitoring service, and access controls.
13. **Frontend Dev-Tool Audit:** `npm audit` reports two remaining development-tool advisories (esbuild moderate and Vite high) that require a Vite 8 major upgrade. The `source-map-js` high advisory was fixed with a non-breaking `npm audit fix` (1.3.0). `npm audit fix --force` was intentionally not run because it would replace the existing Vite 5 toolchain. These packages are build-time tooling, not shipped in the production API bundle.

---

## Contributions

Original project attribution and license notices remain unchanged; see `LICENSE` and the repository footer. New work in this repository is documented separately:

- **Model Intelligence Dashboard (December 2026):** Added the `/models` React view, validated `POST /models/predict` endpoint, per-feature KS drift reporting, and bearer-token-protected retraining with disabled-by-default behavior.
- **Real-World ML Pipeline (December 2026):** Added the reproducible UCI Iranian Churn dataset loader/downloader, training-only preprocessing, five-model comparison pipeline, validation-based champion selection, untouched test evaluation, calibration reports, atomic model registry, model-specific inference API, per-model drift monitoring, Data Analysis agent tools, and the real-data dashboard portfolio.

---

## Repository Structure

```text
multi-agent-orchestrator/
├── backend/
│   ├── app/
│   │   ├── agents/          # Supervisor, Specialist, and Reviewer agents
│   │   ├── api/routes/      # FastAPI routers (Tasks, Reviews, Memory, Traces, Models)
│   │   ├── core/            # Configuration, Pydantic schemas, cost tracking
│   │   ├── graph/           # LangGraph nodes, graph builder, Postgres checkpointer
│   │   ├── hitl/            # Escalation policy engine & approval queue
│   │   ├── memory/          # Redis short-term, ChromaDB long-term, Celery decay
│   │   ├── ml/              # Dataset, preprocessing, training, evaluation, registry, inference, drift
│   │   ├── observability/   # OpenTelemetry setup & PostgresSpanProcessor
│   │   ├── providers/       # Gemini, Claude, and Groq client wrappers
│   │   ├── replay/          # Checkpoint replay engine
│   │   └── tools/           # Tool registry, web_search, db_query, sandboxed_exec, predictive_ml, model_intelligence, MCP client
│   ├── data/                # UCI dataset docs/raw CSV and gitignored model registry artifacts
│   ├── scripts/             # Dataset download and model training entry points
│   ├── db/                  # SQLAlchemy models & migrations
│   └── tests/
│       ├── e2e/             # 7 E2E integration test suites
│       └── unit/            # Predictive ML and real-data pipeline unit tests
├── frontend/                # React + TypeScript Vite dashboard
│   └── src/components/      # ModelPortfolio real-data dashboard component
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