# AI Business Anomaly Agent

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
  -> ProviderRouter (Gemini / NVIDIA), failover and ProviderMonitor
  -> deterministic local fallback when providers are unavailable

Offline quality checks
  -> synthetic golden dataset and existing business components
  -> detection, reasoning, tool, reliability and data-validation scores
  -> JSON/Markdown reports and optional regression baselines
```

The evaluation framework is separate from production execution and never
calls external providers.

## Core features

- Streamlit monitoring dashboard and batch pipeline entry points.
- Excel data loading, input validation, metric analysis, rolling statistical
  detection, MAD detection, hybrid detection, and cross-metric analysis.
- Deterministic business explanations and insight generation.
- SQLite persistence for anomaly history and alerts.
- Alert acknowledgement/resolution and optional SMTP email notifications.
- Gemini and NVIDIA provider adapters with unified tool schemas, centralized
  validation/allowlisting, provider routing, monitoring, failover, and
  deterministic fallback.
- Offline synthetic evaluation, regression comparisons, and report history.

## Technology stack

- Python (validated with Python 3.12)
- Streamlit, pandas, NumPy, Plotly, and openpyxl
- SQLite for local anomaly and alert storage
- Google Gen AI SDK and the OpenAI-compatible NVIDIA API client
- python-dotenv for local configuration
- `unittest` for offline tests

## Project structure

```text
.
├── dashboard.py                 # Streamlit application
├── main.py                      # Batch analysis and alert pipeline
├── run_pipeline.sh              # Local pipeline wrapper
├── create_dataset.py            # Synthetic Excel dataset generator
├── data/business_metrics.xlsx   # Application input data
├── src/                         # Production analysis, agent, tools and providers
│   ├── providers/               # Adapters, router, monitoring and analytics
│   └── evaluation/              # Offline evaluation and reporting
├── evals/                       # Synthetic golden dataset and category indexes
├── tests/                       # Offline unit and integration tests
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

`GEMINI_API_KEY` enables Gemini; `NVIDIA_API_KEY` and `NVIDIA_MODEL` enable
NVIDIA. Both providers are optional for deterministic analysis and offline
tests. Email notifications are also optional and require `SMTP_EMAIL`,
`SMTP_PASSWORD` (a Gmail app password), and `ALERT_RECEIVER`. Never commit
`.env` or paste credentials into source code.

The bundled `data/business_metrics.xlsx` is the dashboard input. Running
`python create_dataset.py` regenerates it with synthetic data.

## Run the application

Launch the dashboard:

```bash
streamlit run dashboard.py
```

Run the batch analysis and alert pipeline:

```bash
python main.py
```

The batch pipeline may send email when new alerts are created and SMTP is
configured. `run_pipeline.sh` wraps this command and writes local logs. There
is no built-in scheduler; use an operating-system scheduler to invoke the
wrapper if recurring runs are needed.

## Tests and offline evaluation

Run the existing offline test suite (no Gemini or NVIDIA API calls):

```bash
python -m unittest discover -s tests -v
```

Run the synthetic evaluation benchmark:

```bash
python -m src.evaluation.evaluator
```

The benchmark covers 50 synthetic cases across detection, reasoning, tool
behavior, provider reliability, and data validation. It writes generated
reports under `reports/evaluations/` and the compatibility report at
`reports/evaluation_report.json`; these outputs are intentionally ignored by
Git. To create or compare a regression baseline, see the CLI options in
`src/evaluation/evaluator.py`.

## Security considerations

- Keep provider and SMTP credentials in a local `.env`, which is ignored by
  Git. `.env.example` contains placeholders only.
- Do not commit logs, local databases, generated reports, or real business
  data. The bundled workbook and evaluation fixtures are synthetic.
- Provider requests require external network access and are subject to
  provider quotas. Do not send sensitive business or personal data unless
  authorized.
- Tool calls are centrally validated and allowlisted; do not broaden the
  allowlist without reviewing the associated validation and SQL safeguards.

## Current limitations

- The bundled workbook is a small synthetic dataset; production data sources
  and real-world detector thresholds require project-specific validation.
- The evaluation rubric is deterministic and does not measure every aspect
  of free-form language quality. Tool-selection cases are scripted and do not
  evaluate an LLM's intent recognition.
- Provider availability depends on credentials, network access, and quota.
- The application uses local SQLite storage and has no built-in scheduler.
- Performance benchmarks are omitted because timings from the synthetic suite
  are not representative.

## Roadmap

- Containerization is a future milestone and is not included in this version.
- Add deployment-specific data connectors and operational monitoring.
- Expand validated real-world evaluation datasets and detector calibration.
