# AI Business Anomaly Agent

[![CI](https://github.com/madud2003/ai-business-anomaly-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/madud2003/ai-business-anomaly-agent/actions/workflows/ci.yml)

An offline-capable business monitoring application that loads daily business
metrics, detects unusual behavior, explains cross-metric patterns, and
optionally uses configured language-model providers to answer investigations.

## Problem statement

Business teams need to spot unusual changes in revenue, orders, traffic,
conversion, marketing spend, and refunds without relying on a single anomaly
algorithm or manually inspecting every data point. This project combines
statistical detectors, deterministic business rules, alerts, and an optional
multi-provider AI agent to support that workflow.

## Architecture overview

```text
Excel metrics
  -> loading and validation
  -> rolling statistics, Z-score, MAD, hybrid and cross-metric analysis
  -> deterministic insights and business reasoning
  -> SQLite anomaly history and alert management
  -> Streamlit dashboard

AI investigation requests
  -> MultiProviderAgent and allowlisted tool dispatcher
  -> ProviderRouter (NVIDIA), retry policy and ProviderMonitor
  -> deterministic local fallback when providers are unavailable
```

## Core features

- Streamlit monitoring dashboard and batch pipeline entry points.
- Excel data loading, input validation, metric analysis, rolling statistical
  detection, MAD detection, hybrid detection, and cross-metric analysis.
- Deterministic business explanations and insight generation.
- SQLite persistence for anomaly history and alerts.
- Alert acknowledgement/resolution and optional SMTP email notifications.
- NVIDIA provider adapter with unified tool schemas, centralized
  validation/allowlisting, provider routing, monitoring, retry and
  deterministic fallback.

## Production-readiness status

The project has local reliability safeguards for a portfolio application:
validated input data, bounded agent and provider operations, parameterized
SQLite access, controlled tool errors, provider failover, and offline tests.
It is not a production deployment template: it has no multi-user
authentication, centralized secrets manager, high-availability database,
automated backup service, or external monitoring.

## Technology stack

- Python (validated with Python 3.12)
- Streamlit, pandas, NumPy, Plotly, and openpyxl
- SQLite for local anomaly and alert storage
- Google Gen AI SDK and the OpenAI-compatible NVIDIA API client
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
and offline tests. Email notifications are also optional and require `SMTP_EMAIL`,
`SMTP_PASSWORD` (a Gmail app password), and `ALERT_RECEIVER`. Never commit
`.env` or paste credentials into source code.

Runtime settings have safe defaults and are validated at startup:

| Setting | Default | Purpose |
| --- | --- | --- |
| `ANOMALY_DB_PATH` | `anomaly_history.db` | SQLite database location |
| `SQLITE_BUSY_TIMEOUT_SECONDS` | `10` | Maximum SQLite lock wait |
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

The bundled `data/business_metrics.xlsx` is the dashboard input. Running
`python create_dataset.py` regenerates it with synthetic data.

## Run the application

Launch the dashboard:

```bash
streamlit run dashboard.py
```

The dashboard is organized into Overview, Data, Anomaly Analysis, Business
Insights, Alerts, AI Agent, and History. It currently uses the bundled sample
workbook rather than accepting custom uploads. Anomaly explanations distinguish
measured evidence from unverified hypotheses; AI requests use configured
providers when available and deterministic local fallback otherwise.

Run the batch analysis and alert pipeline:

```bash
python main.py
```

The batch pipeline may send email when new alerts are created and SMTP is
configured. `run_pipeline.sh` wraps this command and writes local logs. There
is no built-in scheduler; use an operating-system scheduler to invoke the
wrapper if recurring runs are needed.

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
set `STREAMLIT_PORT` in `.env`, for example `STREAMLIT_PORT=8502`.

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
- `./data` is mounted read-only at `/app/data`, keeping the workbook available
  without masking application source files.
- `ANOMALY_DB_PATH` selects the SQLite location; it defaults to
  `anomaly_history.db` outside Compose for backward compatibility.

The container health check requires both the local Streamlit health endpoint
and the initialized SQLite schema. It does not contact NVIDIA.
SQLite uses a bounded busy timeout and serializes alert lifecycle writes; a
database failure is reported in the dashboard or batch output without
returning raw database errors to the agent.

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
- If the health check is still starting, inspect `docker compose ps` and
  `docker compose logs app`.
- The image runs as a non-root user. It contains no local `.env`, database,
  logs, or generated reports; credentials are supplied only at runtime.
- The health check checks Streamlit and local SQLite only; it makes no
  provider requests.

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
- Provider availability depends on credentials, network access, and quota.
- The application uses local SQLite storage and has no built-in scheduler.
- There is no automated backup, multi-user authorization, or centralized
  operational monitoring; deploy only after adding controls appropriate to
  the data and environment.

## Roadmap

- Add deployment-specific data connectors and operational monitoring.
- Improve detector calibration with domain-specific production data.
