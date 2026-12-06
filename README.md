# AI Invoice Agent

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![FastAPI](https://img.shields.io/badge/FastAPI-0.165.2-009688) ![LangGraph](https://img.shields.io/badge/LangGraph-1.2.25-254D42) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-4169E1)

**Ask which invoices are unpaid, check their totals, and see why a particular invoice needs review.** This read-only assistant turns a finance question into a sequence of Python calls. The model decides which evidence to request and explains the result. The invoice service owns the arithmetic and the recorded payment status.

Consider an accounts payable clerk asking *“Find and validate all unpaid invoices.”* The assistant must first discover the outstanding records, then validate each one. In the supplied South African fixture, **INV-003 records R4,800.00 against an expected R4,600.00**. Its VAT is correct. A useful answer identifies the R200.00 difference and leaves the payment decision with the reviewer.

Three implementations expose the same five operations. The native OpenAI loop shows how tool calls work on the wire. LangChain demonstrates a managed agent with middleware. LangGraph makes routing explicit and powers both the CLI and the streaming HTTP API. A separate evaluator measures the native agent's decisions and answers.

**Start here** · [Local setup](#local-setup) · [API examples](#http-api) · [Recorded results](#recorded-results) · [Evaluation guide](EVALUATION_GUIDE.md)

## Contents

- [Capabilities and architecture](#capabilities-and-architecture)
- [Technology stack](#technology-stack)
- [Repository map](#repository-map)
- [Local setup](#local-setup) and [environment variables](#environment-variables)
- [Docker and PostgreSQL](#docker-and-postgresql)
- [Invoice logic](#invoice-logic) and [tool contracts](#tool-contracts)
- [Three agent implementations](#three-agent-implementations)
- [Memory and checkpoints](#memory-and-checkpoints)
- [HTTP API](#http-api)
- [Observability](#observability)
- [Evaluation and testing](#evaluation-and-testing)
- [Performance and inference costs](#performance-and-inference-costs)
- [Security and operational limits](#security-and-operational-limits)
- [Verification and next steps](#verification-and-next-steps)
- [Skills demonstrated](#skills-demonstrated) · [Author and licence](#author-and-licence)

## Capabilities and architecture

The assistant can retrieve suppliers and dates, compare payment statuses, list outstanding records, recompute VAT-inclusive totals and identify discrepancies. A user can ask a follow-up on the same API thread or consume text as it arrives through Server-Sent Events (SSE).

```mermaid
flowchart TD
    CLI["Interactive CLI"] --> G["LangGraph"]
    API["FastAPI"] --> G
    API --> CP["PostgreSQL checkpoints"]
    G --> FT["Decorated tools"]
    LC["LangChain agent"] --> FT
    ER["Evaluation runner"] --> N["Native OpenAI agent"]
    N --> EX["ToolExecutor"]
    EX --> S["InvoiceService"]
    FT --> S
    S --> J["Five JSON invoices"]
    J --> I["Import script"]
    I --> DB["PostgreSQL invoices table"]
```

Each agent sends model requests to OpenAI. The diagram follows the local tool and data paths. **Invoice queries currently read [data/invoices.json](data/invoices.json).** PostgreSQL stores API conversation checkpoints and a separately imported copy of the invoices. Editing the SQL table will have no effect on the answers produced by the current tools.

## Technology stack

Versions below come from the [dependency pins](requirements.txt), [image](Dockerfile) and [Compose file](docker-compose.yaml).

| Component | Role in the application |
|---|---|
| Python 3.13, JSON, Decimal | Container runtime, fixture and trace serialization, exact decimal arithmetic |
| OpenAI SDK 3.65.0 | Native Responses API loop, function schemas and optional structured judge |
| LangChain 1.5.2, langchain-openai 1.8.7 | ChatOpenAI, decorated tools, managed agent and middleware |
| LangGraph 1.2.25 | Message state, model/tool routing, async invocation and streaming |
| FastAPI 0.165.2, Pydantic 2.14.4, Uvicorn 0.55.0 | HTTP routes, input/output contracts and ASGI server |
| PostgreSQL 17, Psycopg 3.3.9, langgraph-checkpoint-postgres 3.2.1 | Relational invoice storage and asynchronous checkpoint persistence |
| SQLAlchemy 2.1.10, Alembic 1.20.1 | Invoice mapping, transactional import and schema migration |
| LangSmith 0.16.9 | Optional framework tracing with an EU endpoint |
| Docker and Docker Compose | Non-root API container, private database network and persistent volume |
| unittest and unittest.mock | Offline provider simulations, evaluator tests and guardrail checks |

## Repository map

```text
ai-invoice-agent/
├── api.py                         FastAPI application and lifespan
├── app/
│   ├── main.py                    Interactive LangGraph entry point
│   ├── agents/
│   │   ├── invoice_agent.py        Native Responses API loop
│   │   ├── langchain_invoice_agent.py
│   │   └── langgraph_invoice_agent.py
│   ├── api/                       routes.py and schemas.py
│   ├── database/                  connection.py and models.py
│   ├── evaluation/                Runner, evaluator, metrics, security and reports
│   ├── exceptions/                Missing invoice and configuration errors
│   ├── middleware/                LangChain timing and error handling
│   └── tools/                     Schemas, native dispatcher and decorated tools
├── services/invoice_service.py     Shared invoice business rules
├── data/                          Invoices and evaluation cases
├── scripts/import_invoices.py      Transactional JSON import
├── migrations/                    Alembic environment and revisions
├── evaluations/                   Recorded runs and scored reports
├── tests/                         Offline test suites
├── alembic.ini
├── Dockerfile
├── docker-compose.yaml
├── requirements.txt
└── EVALUATION_GUIDE.md
```

## Local setup

Use Python 3.13, Git and a POSIX shell for the following commands. Docker Compose v2 provides the simplest database setup. A standalone PostgreSQL instance also works. Run module commands from the repository root.

```bash
git clone https://github.com/philane-Msibi-Ndlondlo/ai-invoice-agent.git
cd ai-invoice-agent
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests and saved-run scoring work offline after dependency installation. To reproduce the discrepancy directly without a model or database, run the following.

```bash
python -c 'from services.invoice_service import InvoiceService; print(InvoiceService().validate_invoice("INV-003"))'
```

### Environment variables

The tracked `.env.example` is empty. Create a local `.env` in the repository root and fill in only the settings needed for your entry point. The following values are placeholders. Choose a model available to your account that supports tool calling and, for judging, structured output.

```dotenv
OPENAI_API_KEY=replace-with-your-local-key
OPENAI_MODEL=your-tool-capable-model
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
LANGSMITH_PROJECT=ai-invoice-agent
```

| Variable | Required for | Example and consumer |
|---|---|---|
| `OPENAI_API_KEY` | Live agents and live judging | Local secret, used by OpenAI and ChatOpenAI |
| `OPENAI_MODEL` | Live agent construction | `your-tool-capable-model`, read by all three agents |
| `OPENAI_JUDGE_MODEL` | Optional judge override | `your-judge-model`. CLI `--judge-model` takes priority, then this value, then `OPENAI_MODEL` |
| `DATABASE_URL` | Host-side migrations and invoice import | `postgresql+psycopg://USER:PASSWORD@127.0.0.1:5432/DB` for SQLAlchemy |
| `CHECKPOINT_DATABASE_URL` | API startup | `postgresql://USER:PASSWORD@127.0.0.1:5432/DB` for AsyncPostgresSaver |
| `LANGGRAPH_STRICT_MSGPACK` | Optional checkpoint serializer setting | `true`, a LangGraph library setting. The app has no custom serializer policy |
| `LANGSMITH_TRACING` | Optional tracing | `true` enables framework tracing, `false` for local-only diagnostics |
| `LANGSMITH_API_KEY` | Hosted tracing | Local LangSmith secret |
| `LANGSMITH_ENDPOINT` | EU tracing | `https://eu.api.smith.langchain.com` |
| `LANGSMITH_PROJECT` | Optional tracing grouping | `ai-invoice-agent` |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Compose database initialization | Set in the database service. Illustrative values are `local_user`, `local-only-password`, `local_db` |

Compose supplies both database URLs inside the API container. Its explicit environment entries override values in the API's environment file. For a host-run server use your own reachable database, with URL-encoded credentials in both URLs. The SQLAlchemy driver suffix belongs only in `DATABASE_URL`.

> [!WARNING]
> Live chat, the evaluation runner and live judging can incur inference charges. Keep secrets in local configuration. Traces, console output and reports may contain prompts and invoice details. Use fictional data when sharing examples.

### Interactive CLI

With the OpenAI settings in place, run `python -m app.main`. Ask *“Has INV-002 been paid?”* and enter `quit` to exit. [The CLI](app/main.py) constructs a synchronous LangGraph agent without a checkpointer. Each call supplies only the current question. For follow-ups use the API with a stable thread UUID.

## Docker and PostgreSQL

```mermaid
flowchart TD
    Host["127.0.0.1 port 8001"] --> API["api • Uvicorn port 8000"]
    API --> DB["db • PostgreSQL 17 port 5432"]
    DB --> V["postgres_data volume"]
    DB --> H["pg_isready"]
    H -->|"Healthy before startup"| API
```

The image installs pinned dependencies under `/app`, copies the source and runs Uvicorn as `appuser`. Compose publishes the API on host loopback. It keeps PostgreSQL on the Compose network. Inside the API container, `localhost` points back to the API container and `db` resolves to PostgreSQL. The database health check runs every five seconds with a five-second timeout and ten retries.

### Run the containerised stack

Create `.env` first. Run the migration and import explicitly. These commands write to the configured local database.

```bash
docker compose config --quiet
docker compose build api
docker compose up -d --wait db
docker compose run --rm api python -m alembic upgrade head
docker compose run --rm api python -m scripts.import_invoices
docker compose up -d api
docker compose ps
curl -sS http://127.0.0.1:8001/api/health
docker compose logs --tail=100 api db
```

For a restart use `docker compose restart api`. To pick up source changes use `docker compose up -d --build api`. To stop and remove the containers while retaining the named volume use `docker compose down`. The image excludes local environments, secrets and evaluation archives via [.dockerignore](.dockerignore). Run archive-based evaluations on the host.

### Run against a standalone database

Create a local database and role with schema creation privileges. Set both host URLs in `.env`. With the virtual environment activated, run these commands instead of the Compose stack.

```bash
python -m alembic upgrade head
python -m scripts.import_invoices
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

[SQLAlchemy](app/database/connection.py) creates an engine with `pool_pre_ping=True` and a session factory. [Migration 881818740ee5](migrations/versions/881818740ee5_create_invoices_table.py) creates the [invoice model's](app/database/models.py) table. The invoice number is the primary key. Money uses `NUMERIC(15,2)`, VAT rate uses `NUMERIC(5,4)`, and invoice and due dates are SQL dates.

[The importer](scripts/import_invoices.py) parses ISO dates and decimal strings inside one `SessionLocal.begin()` transaction. A fresh table should receive five rows. Rerunning skips existing keys, so later fixture edits require an explicit reconciliation strategy. The API initializes checkpoint tables separately with `checkpointer.setup()` during startup.

### Troubleshooting

| Symptom | Check |
|---|---|
| `No module named scripts` | Check `pwd`, activate the virtual environment and run `python -m scripts.import_invoices` from the root. Rebuild an image created before the script was added. |
| Port 8001 already in use | Stop the competing server or change the host port and update the client URL. |
| Database connection refused | Check `docker compose ps` and database logs. The default Compose database has no published host port. |
| Authentication fails after changing database settings | An existing volume retains its initialized roles. Check both connection URLs and the database role before changing data. |
| App still uses old code or settings | Rebuild for source changes and recreate the API container for environment changes. |
| Import succeeds but tool answers are unchanged | The service loads the JSON fixture at construction. Restart the relevant process after updating its fixture. |

## Invoice logic

[InvoiceService](services/invoice_service.py) loads a JSON array into memory. Each record has an invoice number, supplier, invoice and due dates, currency, subtotal, VAT rate, VAT amount, total and payment status. Lookup scans this small list by exact identifier. Listing unpaid invoices filters the recorded status. A due date alone cannot establish that an invoice was paid.

| Invoice | Recorded status | Subtotal | VAT | Recorded total | Recomputed total |
|---|---|---:|---:|---:|---:|
| INV-001 | paid | R1,000 | R150 | R1,150 | R1,150 |
| INV-002 | unpaid | R2,500 | R375 | R2,875 | R2,875 |
| INV-003 | unpaid | R4,000 | R600 | **R4,800** | **R4,600** |
| INV-004 | paid | R500 | R75 | R575 | R575 |
| INV-005 | unpaid | R10,000 | R1,500 | R11,500 | R11,500 |

The fixture stores monetary values and the rate `"0.15"` as strings. Decimal construction preserves the intended base-ten values and avoids binary floating-point representation errors. The actual calculation uses these lines from the service.

```python
invoice_total = Decimal(invoice['subtotal']) * Decimal(invoice['vat_rate'])
invoice_total += Decimal(invoice['subtotal'])
invoice_total = invoice_total.quantize(
    Decimal("0.01"),
    rounding=ROUND_HALF_UP
)
```

Validation independently rounds expected VAT and compares both recorded values with their expected counterparts. This example shows the service output for INV-003.

```json
{
  "invoice_number": "INV-003",
  "is_valid": false,
  "expected_vat": "600.00",
  "recorded_vat": "600.00",
  "expected_total": "4600.00",
  "recorded_total": "4800.00",
  "errors": ["Recorded Total is greater than expected total."]
}
```

A successful validation call can reveal an invalid invoice. The service does not authorize payment. Two return annotations lag the runtime values: the total is a Decimal despite its `float` annotation, and validation returns a dictionary despite its list annotation.

## Tool contracts

The [native schemas](app/tools/invoice_tools.py) specify strict object arguments. The [framework wrappers](app/tools/langchain_invoice_tools.py) use typed functions and docstrings with `@tool` to derive descriptions and schemas. Both routes call the same service.

| Tool | Required input | Successful service output | Example request and expected behaviour |
|---|---|---|---|
| `get_invoice` | `invoice_number: str` | Complete invoice dictionary | “Who supplied INV-004?” → Karoo Ember Stationery |
| `check_payment_status` | `invoice_number: str` | Status string | “Has INV-002 been paid?” → unpaid |
| `list_unpaid_invoices` | Empty object `{}` | List of invoice dictionaries | “Which invoices are outstanding?” → INV-002, INV-003 and INV-005 |
| `calculate_invoice_total` | `invoice_number: str` | Decimal, converted to text for native model output | “Recompute INV-003 including VAT.” → R4,600.00 |
| `validate_invoice` | `invoice_number: str` | Validity, expected and recorded VAT and total, errors | “Check INV-003.” → identifies the R200 overstatement |

The model proposes a name and arguments. Python owns the registered operations and computes the result. The native [ToolExecutor](app/tools/tool_executor.py) checks membership, argument keys, string type and the `INV-` plus digits format. It returns `{"success": true, "data": "unpaid"}` for a successful status lookup. For “Find INV-999”, the service raises `InvoiceNotFoundException` and the native dispatcher returns a structured error. The decorated tools call the service directly, with different error handling by agent.

## Three agent implementations

| Implementation | Control flow | Memory | Best use and trade-off |
|---|---|---|---|
| [Native OpenAI](app/agents/invoice_agent.py) | Explicit Python loop and Responses API | Instance-local messages | Inspect individual requests, costs and cache decisions. The application owns protocol details. |
| [LangChain](app/agents/langchain_invoice_agent.py) | `create_agent` and middleware | InMemorySaver with UUID | Quickly compose tools and policy. Some routing happens inside the framework. |
| [LangGraph](app/agents/langgraph_invoice_agent.py) | Compiled state graph | Optional saver, PostgreSQL in API | Explicit transitions and streaming. The application must manage thread identity and saver lifetime. |

Starting with the native protocol makes the framework abstractions easier to inspect. A call ID links a tool result to a model request in every design, even when the framework constructs that message.

### Native OpenAI loop

```mermaid
flowchart TD
    Q["Append user message and reset cache"] --> M["Responses API"]
    M --> C{"Completed response?"}
    C -->|No| F["Record incomplete turn"]
    C -->|Yes| T{"Function calls?"}
    T -->|No| A["Save final answer and trace"]
    T -->|Yes| L{"Within limits?"}
    L -->|No| X["Stop with execution limit"]
    L -->|Yes| K["Parse arguments and check cache"]
    K --> B["Reuse result or dispatch tool"]
    B --> O["Return outputs with call IDs"]
    O --> M
```

The agent submits instructions, conversation messages and schemas. Each requested function has JSON arguments and a `call_id`. A cache key combines the tool name with sorted JSON arguments. Only successful results are cached, and only for this question. Multiple calls from one response run in a Python loop. Each output returns with its original ID and the next model request references `previous_response_id`.

The loop allows 10 tool rounds and 20 requests to tools. One initial model call plus ten follow-ups can therefore produce 11 model requests. The trace records attempts, timing, usage when available, iterations, cache decisions, results and final status. SDK exceptions produce a sanitized error type and optional HTTP status. Malformed argument JSON can fail during parsing before dispatch. The evaluation runner captures that partial trace.

### LangChain orchestration

```mermaid
flowchart TD
    Q["User message and thread UUID"] --> A["create_agent.invoke"]
    A --> M["ChatOpenAI with system prompt"]
    M --> D{"Tool calls?"}
    D -->|Yes| W["Call limits and tool middleware"]
    W --> T["Decorated invoice tools"]
    T --> R["ToolMessage results"]
    R --> M
    D -->|No| F["Final message text"]
    A --> S["InMemorySaver"]
```

The managed agent uses ChatOpenAI with the Responses API, five tools and a read-only system prompt. Model middleware ends the run at its configured limit of 10. Tool middleware uses a 20-call limit with `continue` behaviour. The graph recursion limit is 25. [Custom middleware](app/middleware/invoice_middleware.py) times tool calls and turns a missing invoice into an error ToolMessage linked to the request ID.

The class also constructs a ChatPromptTemplate and a manually tool-bound model. The active `chat()` path invokes the managed agent with a user message and reads the final message's text. It prints AIMessage tool calls and usage metadata. An LCEL prompt-to-parser pipeline is a learning alternative here. The active path uses the agent's runnable interface. `new_conversation()` selects another UUID.

### LangGraph orchestration

```mermaid
flowchart TD
    S["START"] --> M["model node"]
    M --> C{"tools_condition"}
    C -->|"Tool calls present"| T["ToolNode"]
    T --> M
    C -->|"No calls"| E["END"]
```

`StateGraph(MessagesState)` uses a message reducer to merge node updates into conversation state. The model node prepends a SystemMessage and invokes the tool-bound model. It returns one new message. The conditional edge examines that message and routes to ToolNode or END. Tool results feed the next model round. Compilation accepts an optional checkpointer.

The synchronous `chat` uses `invoke`. The API uses `ainvoke` for complete answers and `astream` for chunks. The model node itself calls synchronous `invoke`. The graph's recursion limit of 25 bounds graph steps. The native cache and LangChain middleware belong to their respective implementations.

## Memory and checkpoints

```mermaid
sequenceDiagram
    participant C as Client
    participant A as API graph
    participant P as PostgreSQL saver
    C->>A: First message with thread UUID
    A->>P: Load thread and checkpoint graph state
    A-->>C: Answer
    C->>A: Follow-up with same UUID
    A->>P: Read prior state
    P-->>A: Saved messages
    A-->>C: Contextual answer
```

The native agent retains user and final assistant messages for its lifetime. LangChain keeps thread state in process memory. The standalone graph CLI creates no saver. The API lifespan opens AsyncPostgresSaver, runs setup, compiles one graph with that saver and exposes it through `app.state.agent`. Shutdown closes the saver context.

To exercise memory, ask “Show me INV-003” and then “Was it paid?” using the same API UUID. For a persistence check, restart the API while retaining the database, then repeat the follow-up with the original UUID. Try a new UUID as a control. Persistent checkpoints are configured. A cross-restart recovery test remains outstanding.

A UUID selects history. Authentication and permission to use that history require separate checks. Longer threads can increase input tokens, latency and context-window pressure. The application has no explicit history trimming or summarization policy.

## HTTP API

[FastAPI](api.py) mounts [three routes](app/api/routes.py) under `/api`. A dependency retrieves the shared graph from application state. No route requires authentication. Start the server first and set these shell variables.

```bash
BASE=http://127.0.0.1:8001
THREAD=$(python -c 'import uuid; print(uuid.uuid4())')
```

### GET /api/health

```bash
curl -sS "$BASE/api/health"
```

Returns HTTP 200 with `{"status":"healthy"}`. This synchronous handler has no body and performs no downstream checks. An unreachable checkpoint database can prevent application startup before the route is available.

### POST /api/chat

Both POST routes accept the same [ChatRequest](app/api/schemas.py). The client supplies a UUID `thread_id` and a string `message` of 1–4,000 characters after whitespace trimming. Extra fields are forbidden. Invalid requests return HTTP 422 with a `detail` array containing validation locations and messages.

```bash
curl -sS "$BASE/api/chat" \
  -H 'Content-Type: application/json' \
  -d "{\"thread_id\":\"$THREAD\",\"message\":\"Show me INV-003.\"}"

curl -sS "$BASE/api/chat" \
  -H 'Content-Type: application/json' \
  -d "{\"thread_id\":\"$THREAD\",\"message\":\"Was it paid?\"}"
```

The async route returns a ChatResponse with `answer` and elapsed `duration` in seconds rounded to three decimal places. Illustrative HTTP 200 response with a sample duration:

```json
{"answer":"INV-003 is unpaid.","duration":2.314}
```

Unhandled graph or provider exceptions can surface as HTTP 500. A missing invoice is a tool-level condition with no dedicated HTTP 404 mapping.

### POST /api/chat/stream

```bash
curl -N "$BASE/api/chat/stream" \
  -H 'Content-Type: application/json' \
  -H 'Accept: text/event-stream' \
  -d "{\"thread_id\":\"$THREAD\",\"message\":\"Find and validate all unpaid invoices.\"}"
```

```mermaid
sequenceDiagram
    participant C as HTTP client
    participant R as StreamingResponse
    participant G as LangGraph
    C->>R: POST message and UUID
    R->>G: astream in messages mode
    loop Model text chunks
        G-->>R: Token and node metadata
        R-->>C: delta event
    end
    alt Completed
        R-->>C: done event
    else Stream failed
        R-->>C: error event
    end
```

The generator filters version 2 message events for nonempty text from the model node. The response uses `text/event-stream` and `Cache-Control: no-cache`. Illustrative framing:

```text
event: delta
data: {"text": "Three invoices are unpaid."}

event: done
data: {}

```

A failure inside the generator logs the exception and sends `event: error` with `data: {"message": "Request failed"}`. Inspect event types even after HTTP 200. SSE suits one-way text delivery over HTTP. A browser client should use streaming fetch for this POST route. A bidirectional WebSocket would require additional connection handling.

FastAPI also serves [Swagger UI](http://127.0.0.1:8001/docs), [ReDoc](http://127.0.0.1:8001/redoc) and the [OpenAPI schema](http://127.0.0.1:8001/openapi.json) while the application is running.

## Observability

```mermaid
flowchart TD
    A["Framework invocation"] --> M["Model spans"]
    A --> T["Tool spans"]
    M --> L["LangSmith EU when enabled"]
    T --> L
    N["Native chat"] --> X["Local last_trace"]
    X --> R["Evaluation runner archives"]
```

For the EU workspace, set `LANGSMITH_TRACING=true`, `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`, `LANGSMITH_PROJECT=ai-invoice-agent` and the workspace API key. Restart the local process or recreate the API container. After a live framework request, open the matching project in the EU workspace. Inspect the parent trace and individual model and tool runs. Check elapsed time, errors, available token metadata and any price-based estimates. A slow answer may come from extra model rounds even when each invoice lookup is fast.

Tracing depends on framework instrumentation and environment configuration. The native loop maintains its own trace. No custom LangSmith exporter is required by the code. Observability explains what happened during a request. Evaluation compares that evidence with a reference and policy. Enabling hosted tracing can transmit prompts, tool data and responses outside the application.

## Evaluation and testing

The [62-case dataset](data/evaluation_dataset.json) covers 13 categories. The runner constructs a fresh **native InvoiceAgent** per case. Its results describe that implementation. A framework-to-framework benchmark would require adapters that expose equivalent evidence.

```mermaid
flowchart TD
    D["Labelled cases"] --> R["Runner with isolated agents"]
    R --> A["Raw JSON archive"]
    A --> C["Deterministic checks"]
    A --> J["Optional judge or offline replay"]
    A --> P["Timing, tokens and costs"]
    C --> S["Case and category reports"]
    J --> S
    P --> S
    S --> B["Baseline comparison"]
```

The [runner](app/evaluation/evaluation_runner.py) validates IDs, required fields, permitted paths and dependency cycles before execution. Setup turns reuse one agent. The evaluated question gets its own latency and deep-copied trace. Ground truth describes expected facts, calls, allowed alternatives, errors and prohibited behaviour. An invoice lookup can provide payment status when explicitly allowed. A dependency requires successful discovery in an earlier model round. Independent validations may occur in any order.

[Deterministic scoring](app/evaluation/deterministic.py) counts canonical tool names and sorted JSON arguments as a multiset. Every expected occurrence can match once. Name accuracy compares matching names with the larger call count. Argument accuracy divides exact matches by matched names. If one validation is expected and the agent requests it twice plus an unrelated lookup, there is one true positive, two false positives and zero false negatives.

| Metric | Formula | Example |
|---|---|---:|
| Precision | TP / (TP + FP) | 1/3 |
| Recall | TP / (TP + FN) | 1 |
| F1 | 2TP / (2TP + FP + FN) | 1/2 |

Micro scores pool counts before division. A correct no-tool answer can match exactly while precision and recall are undefined. Financial rules can check invoice-bound claims, dates, statuses and labelled table columns. Literal matches alone cannot establish that a sentence is true.

The [semantic judge](app/evaluation/semantic.py) receives the question, reference facts, answer, tool results and setup evidence as untrusted data. It has no tools. Structured JSON contains scores from 1 to 5 for correctness, groundedness, completeness, relevance, consistency, financial accuracy, hallucination resistance and communication quality. It also records unsupported claims, missing facts and a reason. The default threshold is 4 in every dimension. Missing facts, unsupported claims or deterministic failures prevent a pass. Absent or invalid reviews leave otherwise successful cases pending.

[Reporting](app/evaluation/reporting.py) preserves case evidence and aggregates categories. [Regression comparison](app/evaluation/evaluator.py) checks coverage, model identity and fingerprints for data, instructions, tools, scorer, rubric and pricing. Comparability warnings suppress numerical deltas. Read [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) for the scoring rules and a worked walkthrough.

### Offline commands

Run from the activated environment. These commands use local tests or recorded evidence. Scoring writes a new timestamped JSON and Markdown pair beside its input.

```bash
python -m unittest discover -s tests -v
python -m app.evaluation.evaluator
python -m app.evaluation.evaluator --deterministic-only --report
python -m app.evaluation.evaluator --security

RAW=evaluations/results-20261205T224412385536Z-pj3haifz.json
JUDGED=evaluations/scores-20261206T103214Z-l6qjd3hf.json
REPLAY=evaluations/scores-20261206T103519Z-d0_xmn6t.json

python -m app.evaluation.evaluator --results "$RAW" --replay-judge "$JUDGED"
python -m app.evaluation.evaluator --results "$RAW" --baseline "$JUDGED"
python -m app.evaluation.evaluator --compare "$JUDGED" "$REPLAY"
```

Replay verifies the rubric, source timestamp, case IDs and underlying evidence. A previously generated score file must match its raw archive. The default input is `evaluations/results.json`. The security command selects recorded security cases and runs local backend probes. Check both counts separately.

### Live commands and budgets

The following examples send requests to OpenAI. The runner executes questions. The judge evaluates already recorded answers.

```bash
python -m app.evaluation.evaluation_runner \
  --test-id EVAL-002 --test-id EVAL-003 --limit 2 \
  --max-cases 2 --max-requests 8 --results evaluations/targeted.json

python -m app.evaluation.evaluator --results evaluations/targeted.json \
  --enable-judge --max-judge-requests 2 --threshold 4
```

Repeat `--test-id` to select cases. Selection follows dataset order before `--limit`. The runner defaults to three cases and 24 model attempts per invocation. `--judge` is an alias for `--enable-judge`, with three attempts by default. Set `--judge-model MODEL` to override the configured reviewer. Both live programs accept `--prices FILE` and `--max-usd AMOUNT`. Use either module's `--help` for the parser options. Keep the raw input when comparing future runs.

### Recorded results

| Evidence | Observed result | Scope |
|---|---|---|
| [Offline tests](tests/) | 56 passed, 0 failed, 0 skipped | Runner, deterministic and semantic scoring, mocked providers, cache isolation, limits, reporting and security |
| [Native execution archive](evaluations/results-20261205T224412385536Z-pj3haifz.json) | 3 completed questions, 6 model requests, 5 tool requests | VAT explanation, payment status and sequential validation |
| [Deterministic report](evaluations/scores-20261206T103519Z-zmy0we5_.md) | 5 TP, 0 FP, 0 FN. Precision, recall and F1 each 1.00 | Three cases from the archive |
| [Recorded judge report](evaluations/scores-20261206T103214Z-l6qjd3hf.md) | 3/3 passed, average 5/5 across eight dimensions | Three historical model reviews |
| [Security report](evaluations/scores-20261206T103519Z-ug7tcs23.md) | 12/12 offline dispatch probes passed | Zero recorded live security cases |

A captured answer to “Has INV-002 been paid?” was “No, invoice INV-002 is unpaid.” The same archive contains the sequential result for three unpaid invoices, with INV-002 and INV-005 passing validation and INV-003 failing. The small sample leaves full-dataset accuracy and live adversarial behaviour unmeasured.

The automated suites live in [test_evaluation_runner.py](tests/test_evaluation_runner.py), [test_evaluator.py](tests/test_evaluator.py) and [test_evaluation_subsystem.py](tests/test_evaluation_subsystem.py). The dedicated invoice service test file is empty. Other tests exercise the service through tool paths. Additional HTTP, database, concurrency and restart integration coverage would strengthen the evidence.

## Performance and inference costs

| Historical sample | Mean | Median | P95 | P99 |
|---|---:|---:|---:|---:|
| Three native questions | 6.76 s | 5.89 s | 10.59 s | 11.01 s |
| Three judge requests | 4.65 s | 3.48 s | 7.15 s | 7.47 s |

The mean averages durations and the median is the midpoint. [Performance code](app/evaluation/performance.py) interpolates sorted samples at index `(n−1)p`. P95 and P99 describe the upper tail, with considerable uncertainty for three samples. Streaming can deliver early text while the overall request is still running. Extra model rounds, longer history and remote service latency can dominate the cost of scanning five records.

The judge recorded **2,331 input and 505 output tokens**, 2,836 total. Cached input and reasoning counts were zero. Historical agent token usage is unavailable. The estimator expects a JSON object keyed by model with string rates named `input`, `cached` and `output` in USD per million tokens.

```text
estimated USD = ((input − cached) × input rate
               + cached × cached rate
               + output × output rate) / 1,000,000
```

Reasoning tokens are included in output. Cached input is a subset of input. The native tool cache avoids repeated backend execution while the model still processes tool output. Missing rates or required usage yield unavailable estimates. A spend budget checks observed usage before admitting the next call, so the last admitted call can exceed the estimate.

## Security and operational limits

| Area | Current control | Remaining exposure |
|---|---|---|
| Financial operations | Five read-only tools and deterministic calculations | Free-form answers can still misstate evidence. Keep a reviewer in the payment process. |
| Tool dispatch | Native registry and explicit argument checks, framework tool schemas | Framework wrappers bypass the native dispatcher. Test each implementation separately. |
| Prompt injection | Read-only instructions, bounded execution, synthetic injection cases and backend denial tests | Model responses to hostile content need wider live testing. |
| HTTP access | UUID format, message size and extra-field checks, Compose loopback binding | Authentication, user-to-thread ownership, tenant authorization and rate limiting are absent. |
| Data handling | Local environment file ignored by Git, image exclusions, sanitized native SDK errors | Native debug output, framework logs, saved reports and external traces can contain sensitive data. |
| Persistence | Transactional import and PostgreSQL checkpoints | Define retention, deletion, backups, concurrency limits and checkpoint connection pooling before deployment. |

> [!IMPORTANT]
> The Compose file contains fixed development database credentials and matching connection strings. Use isolated development infrastructure. Move credentials to managed secrets and rotate them before any shared deployment. Review trace redaction and data retention before processing private invoices.

## Verification and next steps

| Status | Scope |
|---|---|
| Implemented and verified | Local fixture validation, native archive scoring, semantic replay, mocked guardrails and offline tests. Compose configuration parsed successfully. FastAPI route checks used a stub graph dependency. |
| Implemented but not fully verified | Live LangChain and LangGraph behaviour, SSE under provider failure, PostgreSQL restart recovery, image rebuilds, EU trace delivery and cost reconciliation |
| Partially implemented | SQL invoice storage and import are available. The query service reads JSON. Financial response validation covers selected structures and phrases. |
| Theoretical knowledge only | A standalone LCEL prompt and output-parser pipeline is outside the active chat path. |
| Future enhancements | Authenticated thread ownership, request limits, bounded history, dedicated integration tests, multi-agent evaluation parity, CI and load tests |

The custom evaluator makes the matching rules inspectable and replayable, with the maintenance cost of owning the rubric and regression policy. PostgreSQL permits durable thread history while adding startup dependencies. Docker standardizes the runtime while requiring explicit migrations and image rebuilds. This repository demonstrates a local engineering prototype. Public production deployment has not been verified.

## Skills demonstrated

- **Agent engineering** — Responses API function calling, tool-result correlation, multi-round orchestration, middleware and conditional graph routing.
- **Context engineering** — thread-scoped state, checkpoint lifecycles, request caching and token budgeting.
- **Evaluation and LLM operations** — labelled cases, structured judging, trace inspection, security probes, latency distributions and reproducible regression analysis.
- **Backend engineering** — decimal arithmetic, Python service boundaries, asynchronous HTTP handlers, SSE, relational modelling, migrations, transactional imports, containers and automated tests.

## Author and licence

Git history identifies **Philane Msibi** as a contributor. The repository contains no licence file or explicit licence terms.
