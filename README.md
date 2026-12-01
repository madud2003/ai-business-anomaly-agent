# AI Business Anomaly Agent

[![CI](https://github.com/madud2003/ai-business-anomaly-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/madud2003/ai-business-anomaly-agent/actions/workflows/ci.yml)

An offline-capable business monitoring application that loads daily business
metrics, detects unusual behavior, explains cross-metric patterns, and
optionally uses NVIDIA AI to investigate findings.

## Problem statement

Business teams need to spot unusual changes in revenue, orders, traffic,
conversion, marketing spend, and refunds without relying on a single anomaly
algorithm or manually inspecting every data point. This project combines
statistical detectors, deterministic business rules, alerts, and an optional
AI agent to support that workflow. It runs without provider credentials using
local analysis and deterministic fallback.

## Architecture

```mermaid
flowchart TD
    Workbook["Configured Excel workbook"] --> Loader["Load and validate data"]
    Loader --> Analysis["Rolling baseline, Z-score, MAD and hybrid detection"]
    Analysis --> Reasoning["Rule-based business reasoning"]
    Analysis --> Storage["SQLite anomaly history and alerts"]
    Reasoning --> Dashboard["Streamlit dashboard"]
    Storage --> Dashboard
    Scheduler["Daily local scheduler"] --> Pipeline["Batch analysis pipeline"]
    Workbook --> Pipeline
    Pipeline --> Analysis
    Pipeline --> Storage
    Pipeline --> Summary["Business summary and evidence"]
    Summary --> Email["SMTP anomaly alert"]
    Dashboard --> Agent["MultiProviderAgent"]
    Agent --> Tools["Allowlisted tools with schema validation"]
    Agent --> Router["ProviderRouter, retries and monitoring"]
    Router --> NVIDIA["NVIDIA API adapter"]
    Agent -->|"Provider unavailable or request fails"| Fallback["Deterministic local fallback"]
    Fallback --> Tools
    Dashboard -->|"One-off AI investigation"| Router
    Dashboard -->|"Provider unavailable"| LocalInsight["Deterministic evidence summary"]
```

The provider interfaces remain reusable, but NVIDIA is currently the only
configured external provider; there is no secondary provider to fail over to.
Providerless operation uses local analysis and deterministic responses.

## Core features

- Streamlit monitoring dashboard and batch pipeline entry points.
- Excel data loading, input validation, metric analysis, rolling statistical
  detection, MAD detection, hybrid detection, and cross-metric analysis.
- Deterministic cross-metric explanations and recommended actions.
- SQLite persistence for anomaly history and alerts.
- Alert acknowledgement/resolution, retryable SMTP email alerts, and a
  configurable daily local scheduler.
- NVIDIA provider adapter with shared routing and monitoring abstractions,
  bounded retries, allowlisted tool calls, and deterministic local fallback.

## Screenshots

No screenshots are included yet. Follow the [demo guide](docs/demo_guide.md)
to capture genuine screens from a local run. Add images under
`docs/screenshots/` and link only the captures you actually create.

## Project scope

The project has local reliability safeguards suitable for demonstrating a
portfolio application: validated input data, bounded agent and provider
operations, parameterized SQLite access, controlled tool errors, provider
retry/cooldown behavior, deterministic fallback, and offline tests. Only the
NVIDIA adapter is currently configured, so cross-provider failover is not
exercised. This is a local project, not a cloud deployment template.

## Technology stack

- Python (validated with Python 3.12)
- Streamlit, pandas, NumPy, Plotly, and openpyxl
- SQLite for local anomaly and alert storage
- OpenAI Python SDK configured for NVIDIA's compatible API
- JSON Schema validation for agent tools
- python-dotenv for local configuration

## Project structure

```text
.
├── dashboard.py                 # Streamlit application
├── main.py                      # Batch analysis and alert pipeline
├── run_pipeline.sh              # Local pipeline wrapper
├── create_dataset.py            # Synthetic Excel dataset generator
├── Dockerfile                   # Container image and health check
├── docker-compose.yml           # Application service and persistent volumes
├── .github/workflows/ci.yml     # Offline checks and Docker build on GitHub
├── data/business_metrics.xlsx   # Application input data
├── src/                         # Production analysis, agent, tools and providers
│   ├── providers/               # Adapters, router, monitoring and analytics
│   └── evaluation/              # Deterministic offline evaluation
├── tests/                       # Offline unit and integration tests
├── evals/                       # Synthetic golden dataset
├── reports/                     # Local logs and generated reports (ignored)
├── requirements.txt
└── .env.example                 # Configuration template with placeholders
```

## Installation

Use Python 3.12 and create a virtual environment:

```bash
git clone https://github.com/madud2003/ai-business-anomaly-agent.git
cd ai-business-anomaly-agent
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `venv\Scripts\activate`.

## Configuration

Copy `.env.example` to `.env` and set only the credentials for services you
intend to use:

```bash
cp .env.example .env
```

`NVIDIA_API_KEY` and `NVIDIA_MODEL` enable NVIDIA. Set `NVIDIA_MODEL` to an
exact NVIDIA API Catalog model ID; the example configuration uses
`nvidia/nemotron-3.5-bolt-e4b`. NVIDIA is optional for deterministic analysis
and offline tests. Manual pipeline runs can operate without SMTP, but the
daily scheduled monitor requires `SMTP_EMAIL`, `SMTP_PASSWORD` (a Gmail app
password), and `ALERT_RECEIVER` before it analyzes the workbook. Never commit
`.env` or paste credentials into source code.

Runtime settings have safe defaults and are validated at startup:

| Setting | Default | Purpose |
| --- | --- | --- |
| `BUSINESS_DATA_PATH` | `data/business_metrics.xlsx` | Local Excel workbook path |
| `BUSINESS_DATA_HOST_PATH` | `./data/business_metrics.xlsx` | Host workbook mounted read-only by Compose |
| `ANOMALY_DB_PATH` | `anomaly_history.db` | SQLite database location |
| `SQLITE_BUSY_TIMEOUT_SECONDS` | `10` | Maximum SQLite lock wait |
| `PIPELINE_RUN_TIME` | `08:00` | Daily scheduled run time in 24-hour local time |
| `BUSINESS_TIMEZONE` | `Asia/Kolkata` | IANA timezone used by the daily scheduler |
| `PROVIDER_TIMEOUT_SECONDS` | `30` | Provider request timeout; maximum `120` |
| `PROVIDER_MAX_ATTEMPTS` | `2` | Retry attempts; maximum `5` |
| `AGENT_MAX_ITERATIONS` | `5` | Agent loop bound; maximum `10` |
| `AGENT_MAX_HISTORY_MESSAGES` | `20` | Conversation history limit |
| `AGENT_MAX_QUERY_CHARS` | `8000` | User query character limit |
| `AGENT_MAX_CONTEXT_CHARS` | `32000` | Combined query/history character limit |
| `AGENT_MAX_TOOL_CALLS_PER_ITERATION` | `10` | Tool-call batch limit |
| `AGENT_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `AGENT_LOG_DIR` | `reports` | Rotating application log location |

The agent settings have additional upper bounds; invalid values fail clearly
rather than silently removing those limits. Provider secrets are not logged.
Logs are emitted to the console and, when writable, to `agent.log`, rotated at
2 MB with three backups. If the log directory is unavailable, console logging
continues with a warning.

The bundled `data/business_metrics.xlsx` is the default dashboard and pipeline
input. Set `BUSINESS_DATA_PATH` to use a different local workbook. In Docker,
set `BUSINESS_DATA_HOST_PATH` to the host file to mount; Compose maps it to the
container data path. Running `python create_dataset.py` regenerates the
synthetic sample workbook.

## Run the application

Launch the dashboard:

```bash
streamlit run dashboard.py
```

The dashboard is organized into Overview, Data, Anomaly Analysis, Business
Insights, Alerts, AI Agent, and History. It uses the configured workbook path
(the bundled sample by default) and does not offer a file-upload control.
Anomaly explanations distinguish
measured evidence from unverified hypotheses; AI requests use configured
providers when available and deterministic local fallback otherwise.

For a reproducible 5–10 minute walkthrough, see the
[local demo guide](docs/demo_guide.md).

Run the batch analysis and alert pipeline:

```bash
python main.py
```

Manual runs send email when SMTP is configured; without SMTP, email delivery
is skipped while local analysis and alert history still work. The report
includes measured anomalies, rule-based observations, explicitly labeled
hypotheses, and suggested actions. `run_pipeline.sh` wraps this command and
writes local logs.

Run the built-in daily scheduler in the foreground:

```bash
python -m src.scheduler
```

It runs the pipeline once per day at `PIPELINE_RUN_TIME` in
`BUSINESS_TIMEZONE` (default: 08:00 Asia/Kolkata). Scheduled runs require SMTP
configuration and report a clear error without analyzing if it is missing.
Failed email deliveries remain pending and are retried on the next scheduled
run. The scheduler does not call the NVIDIA provider.

## Agent workflow

The agent receives the user's question and, in the dashboard, a short
statistical summary for the selected date range. The NVIDIA adapter may
request one of the allowlisted metric-summary, anomaly-history, or active-alert
tools. Tool names and arguments are validated before dispatch, and the agent
loop and tool-call count are bounded.

If NVIDIA is not configured or a provider request fails, the agent uses a
deterministic local fallback. It can answer supported summary, history, alert,
and rule-based pattern queries using local data; this fallback is not another
language model and does not provide free-form LLM reasoning. The one-off AI
investigation in Business Insights also displays a deterministic evidence
summary when NVIDIA is unavailable.

## Anomaly detection

Metric analysis compares each value with a rolling baseline built from prior
observations and calculates rolling Z-scores and modified Z-scores based on
the median absolute deviation (MAD). The hybrid detector combines percentage
deviation, Z-score, and MAD votes into severity levels. Rule-based business
reasoning highlights selected cross-metric patterns and labels potential
causes as hypotheses rather than established facts.

## Continuous integration

GitHub Actions runs [CI](.github/workflows/ci.yml) on pushes to `main` and pull
requests targeting `main`. It installs the pinned dependencies with Python
3.12, compiles the Python sources, runs the offline `unittest` suite and
synthetic evaluation, then builds the Docker image without pushing it. The
workflow uses blank provider and SMTP credentials; tests and evaluation use
mocks or local deterministic logic and do not call NVIDIA or email services.

Open the repository's **Actions** tab and select **CI** to inspect a run.
For failures, expand the failed step's log: dependency errors usually indicate
an install or Python-version issue; test/evaluation errors identify failing
cases; Docker errors include the image build output.

Run the same checks locally from the project root after activating the virtual
environment:

```bash
ANOMALY_DB_PATH=/tmp/ai-business-anomaly-agent-tests.db \
NVIDIA_API_KEY= SMTP_EMAIL= SMTP_PASSWORD= ALERT_RECEIVER= \
python -m unittest discover -s tests -v

ANOMALY_DB_PATH=/tmp/ai-business-anomaly-agent-eval.db \
NVIDIA_API_KEY= \
python -m src.evaluation.evaluator

docker build --tag ai-business-anomaly-agent:ci .
```

The evaluation uses synthetic fixtures and writes reports under `reports/`,
which is ignored by Git. Docker validation only builds a local image; it does
not publish or deploy it.

## Offline evaluation

The checked-in golden dataset contains 50 synthetic cases across detection
(14), reasoning (11), tool behavior (10), reliability (13), and data
validation (2). The benchmark runs the existing detectors against labeled
series and reports precision, recall, F1, accuracy, specificity, and false
positive rate where labels permit. It also scores rule-based reasoning with a
deterministic rubric, exercises tools with scripted providers, and checks
simulated provider failure/recovery behavior.

The aggregate scorecard weights detection, reasoning, tool use, and
reliability. It is an internal synthetic benchmark only: it is not an
industry-standard rating, a measure of live NVIDIA model quality, or evidence
of real-world detection performance. The tool benchmark does not assess live
model tool-selection quality, and no latency claim is made.

Run it offline with blank provider credentials:

```bash
NVIDIA_API_KEY= python -m src.evaluation.evaluator
```

Reports are generated locally under `reports/`; the benchmark makes no
external provider calls.

## Docker

### Prerequisites and configuration

Install Docker Engine or Docker Desktop with the Compose v2 plugin. From the
project root, create a local environment file:

```bash
cp .env.example .env
```

Leave provider keys blank for deterministic/offline operation, or configure
the provider and SMTP values described above. The `.env` file is passed to the
container at runtime and is not copied into the image.

### Build, start, and stop

```bash
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501). To use another host port,
set `STREAMLIT_PORT` in `.env`, for example `STREAMLIT_PORT=8502`. Compose
starts both the dashboard and the daily scheduler. Set
`PIPELINE_RUN_TIME` and `BUSINESS_TIMEZONE` in `.env` to choose the schedule.
The scheduler requires SMTP configuration for its daily analysis; the
dashboard itself remains usable without SMTP or NVIDIA credentials.

To monitor a different host workbook, set `BUSINESS_DATA_HOST_PATH` in `.env`
to its path. Compose mounts that file read-only into the app and scheduler.
The default is `./data/business_metrics.xlsx`.

Stop the service with:

```bash
docker compose down
```

`docker compose down` preserves named volumes. `docker compose down -v`
deletes the persisted database and report data; use it only when that data is
no longer needed.

### Persistent storage

- `anomaly-data` stores SQLite at
  `/var/lib/ai-business-anomaly-agent/anomaly_history.db`.
- `agent-reports` stores application logs under `/app/reports`.
- The configured workbook is mounted read-only at
  `/app/data/business_metrics.xlsx`.
- `ANOMALY_DB_PATH` selects the SQLite location; it defaults to
  `anomaly_history.db` outside Compose for backward compatibility.

The container health check verifies the local Streamlit health endpoint only.
It does not initialize or check the SQLite schema and does not contact NVIDIA.
The dashboard initializes SQLite when its app script runs for a browser
session; the scheduled pipeline also initializes it before its first run.
SQLite uses a bounded busy timeout and serializes alert lifecycle writes; a
database failure is reported in the dashboard or batch output without
returning raw database errors to the agent.

To check the container and persisted database on macOS:

```bash
docker compose up --build -d
curl -fsS http://localhost:8501/_stcore/health

docker compose exec \
  -e NVIDIA_API_KEY= \
  -e SMTP_EMAIL= \
  -e SMTP_PASSWORD= \
  -e ALERT_RECEIVER= \
  app python main.py

docker compose exec app python -c \
  "import sqlite3; c=sqlite3.connect('/var/lib/ai-business-anomaly-agent/anomaly_history.db'); print(c.execute('SELECT COUNT(*) FROM anomalies').fetchone()[0]); c.close()"
docker compose restart app
curl -fsS http://localhost:8501/_stcore/health
docker compose exec app python -c \
  "import sqlite3; c=sqlite3.connect('/var/lib/ai-business-anomaly-agent/anomaly_history.db'); print(c.execute('SELECT COUNT(*) FROM anomalies').fetchone()[0]); c.close()"

docker compose down
```

Compare the two anomaly counts to verify persistence across a restart. `docker
compose down` preserves the named volume; do not add `-v` unless you intend to
delete its data.

Back up SQLite using its online backup command, substituting the configured
database path as needed:

```bash
sqlite3 anomaly_history.db ".backup 'anomaly_history-backup.db'"
```

For Compose, preserve the `anomaly-data` named volume and arrange a separate
backup of that volume according to the host's backup policy. No automatic
backup or restore mechanism is provided.

### Run tests and evaluation in the container

The same image can run offline tests without starting a second service. The
test database is pointed at `/tmp` so tests do not alter the persistent
application database:

```bash
docker compose run --rm \
  -e ANOMALY_DB_PATH=/tmp/anomaly-agent-tests.db \
  app python -m unittest discover -s tests -v
```

Run the implemented offline evaluation separately:

```bash
docker compose run --rm \
  -e ANOMALY_DB_PATH=/tmp/anomaly-agent-eval.db \
  app python -m src.evaluation.evaluator
```

Evaluation reports are written to the persistent `agent-reports` volume.
Neither command runs automatically during normal application startup or calls
an external LLM provider.

The test and evaluation directories are tracked with the application so the
same offline checks can run locally, in Docker, and on GitHub Actions.

### Troubleshooting and security

- If Compose reports that `.env` is missing, copy `.env.example` as shown
  above.
- If port 8501 is already in use, set `STREAMLIT_PORT` to an available port.
- If the scheduler logs that SMTP settings are missing, configure
  `SMTP_EMAIL`, `SMTP_PASSWORD`, and `ALERT_RECEIVER` in the ignored local
  `.env`; do not put credentials in the image or commit them.
- If the workbook cannot be read, check `BUSINESS_DATA_HOST_PATH` and ensure
  the file exists and is readable by Docker.
- If the health check is still starting, inspect `docker compose ps` and
  `docker compose logs app`.
- The image runs as a non-root user. It contains no local `.env`, database,
  logs, or generated reports; credentials are supplied only at runtime.
- The health check checks Streamlit's local endpoint only; it makes no
  provider requests. Open the dashboard to initialize SQLite on first run.

## Security considerations

- Keep provider and SMTP credentials in a local `.env`, which is ignored by
  Git. `.env.example` contains placeholders only.
- Do not commit logs, local databases, generated reports, or real business
  data. The bundled workbook contains synthetic data.
- Provider requests require external network access and are subject to
  provider quotas. Do not send sensitive business or personal data unless
  authorized.
- Tool calls are centrally validated and allowlisted; do not broaden the
  allowlist without reviewing the associated validation and SQL safeguards.

## Current limitations

- The bundled workbook is a small synthetic dataset; production data sources
  and real-world detector thresholds require project-specific validation.
- NVIDIA investigations require an NVIDIA API key, network access, and
  available provider quota. The only configured external adapter is NVIDIA.
- The application uses local SQLite storage. Its daily scheduler runs only
  while the host/container is running and does not backfill missed runs.
- The evaluation data is synthetic and cannot establish real-world model or
  detector performance.
- There is no automated backup, multi-user authorization, or centralized
  operational monitoring.

## Future improvements

- Validate detector thresholds against representative, labeled business data.
- Add genuine dashboard screenshots after completing the local demo.
