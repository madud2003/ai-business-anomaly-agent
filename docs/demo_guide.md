# Local demo guide (5–10 minutes)

This walkthrough uses the checked-in synthetic workbook and local SQLite
storage. It does not require NVIDIA credentials, call an AI API, or send
email. The deterministic agent fallback supports a limited set of local
summary, alert, and history questions; it is not a replacement for free-form
LLM responses.

## Prepare the demo

From a terminal, clone the repository and enter its directory:

```bash
git clone https://github.com/madud2003/ai-business-anomaly-agent.git
cd ai-business-anomaly-agent
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `.env` does not already exist, you may create it from `.env.example`.
Do not overwrite an existing `.env`; this walkthrough sets its demo values in
the current terminal instead:

```bash
export ANOMALY_DB_PATH="$PWD/demo_history.db"
export NVIDIA_API_KEY=
export SMTP_EMAIL=
export SMTP_PASSWORD=
export ALERT_RECEIVER=
```

`demo_history.db` is a local ignored database. If you already have a demo
database you want to keep, choose a different filename. Run the batch pipeline
once to persist the latest detected anomalies and create alert records:

```bash
python main.py
```

The sample workbook contains 90 daily rows from 2026-09-01 through
2026-11-29 and passes the current data validator. With the checked-in sample,
the latest date produces a marketing-spend anomaly and a moderate refunds
finding. With SMTP blank, a manual pipeline run skips email delivery and does
not connect to a mail server.

Start the dashboard in the same terminal so it uses the same database:

```bash
streamlit run dashboard.py
```

Open the local URL printed by Streamlit, usually
`http://localhost:8501`.

## Walkthrough

### 1. Introduction — 30 seconds

Explain that the application compares business metrics with recent history,
flags unusual changes, and presents statistical evidence separately from
possible business explanations.

### 2. Overview — 45 seconds

Show revenue, orders, traffic, weighted conversion rate, available spend and
refund totals, and the anomaly status for the selected date range. Start with
the full sample range.

### 3. Data — 45 seconds

Open **Data** to show the bundled Excel workbook, successful validation,
90-row summary, date range, and preview. The dashboard loads the configured
workbook path; it does not offer a file-upload control.

### 4. Anomaly Analysis — 90 seconds

Set the sidebar date range to **2026-11-25** through **2026-11-25**. Select
revenue, traffic, conversion rate, or refunds to inspect the trend, prior
seven-day baseline, detector votes, and anomaly details.

The bundled workbook's 2026-11-25 rows include a strong revenue increase
(about 97.9%, 3/3 detector votes), a strong traffic increase (about 108.8%,
3/3), a strong conversion-rate decrease (about 46.6%, 3/3), and an anomalous
refund increase (about 86.2%, 2/3). These values are from the current sample
workbook and detector output, not a claim about real business data.

### 5. Business Insights — 60 seconds

Keep the date range ending on **2026-11-25** and open **Business Insights**.
The rule-based findings identify a traffic/conversion mismatch and recommend
reviewing traffic sources and the customer funnel. Explain that the suggested
cause is explicitly a hypothesis, not a proven cause. The **Generate AI
insight** button requires configured NVIDIA credentials and can make an
external provider request; skip it for this offline walkthrough.

### 6. Alerts — 60 seconds

Restore the full date range, **2026-09-01** through **2026-11-29**, then open
**Alerts**. The batch run persists the latest date's flagged metrics, so the
active table should show the resulting alert records. Demonstrate
acknowledging or resolving an alert if desired. These actions change the
local demo database.

### 7. AI Agent — 75 seconds

With `NVIDIA_API_KEY` blank, ask a supported local question such as:

- `Summarize revenue`
- `List active alerts`
- `Show recent anomalies for marketing spend`

The response should identify itself as deterministic fallback output. The
fallback uses the local workbook and SQLite tools; it is not a general
language model and may not answer arbitrary natural-language questions.
Configuring `NVIDIA_API_KEY` and `NVIDIA_MODEL` enables NVIDIA-backed
investigations, which require network access and may consume provider quota.

### Optional daily monitoring

The local scheduler runs once per day at 08:00 Asia/Kolkata by default. Change
`PIPELINE_RUN_TIME` or `BUSINESS_TIMEZONE` in `.env` to adjust it. Scheduled
analysis requires valid SMTP settings; manual `python main.py` runs remain
offline-capable without SMTP. To run the scheduler in a terminal:

```bash
python -m src.scheduler
```

In Docker Compose, the scheduler starts with the dashboard and shares its
database volume. If SMTP is missing or delivery fails, inspect
`docker compose logs scheduler`; undelivered alerts remain eligible for the
next scheduled retry.

### 8. History — 45 seconds

Open **History** and retain the full date range. Show the metric and severity
filters and the anomaly records saved by the batch run. The current pipeline
saves flagged metrics from the latest dataset date; it does not backfill every
historical date into SQLite.

### 9. Architecture — 45 seconds

Summarize the flow shown in the README diagram: Excel loading and validation,
rolling/Z-score/MAD/hybrid analysis, rule-based reasoning, SQLite persistence,
then the Streamlit dashboard. Agent requests use allowlisted, validated tools;
NVIDIA is optional and a deterministic fallback handles supported local
queries.

## Screenshot checklist

No screenshots are currently included in the repository. Capture only the
real running dashboard, for example with macOS Screenshot (`Shift-Command-5`)
or the selection shortcut (`Shift-Command-4`). Before sharing, make sure the
image contains no private data, credentials, or unrelated desktop content.

Recommended captures:

1. **Overview:** full sample date range and summary metrics.
2. **Anomaly Analysis:** date range ending 2026-11-25 with an anomalous metric
   and its detector details visible.
3. **Business Insights:** the traffic/conversion finding and its
   hypothesis/action labels.
4. **Alerts:** active sample alerts and lifecycle controls.
5. **AI Agent:** a response to a supported query with NVIDIA credentials
   blank, showing the deterministic-fallback label.
6. **History:** persisted rows with metric/severity filters visible.

After capturing genuine images, create `docs/screenshots/`, save the selected
captures there, and add Markdown image links to the README. Do not add
placeholder images or screenshots from another application.

## Optional Docker smoke check on macOS

If Docker Desktop and Compose v2 are installed, ensure a local `.env` exists.
Copy `.env.example` only if you do not already have one, then follow the
build/health/persistence commands in the README's Docker section. Those
commands run the batch pipeline with NVIDIA and SMTP credentials blank,
compare the SQLite anomaly count before and after a container restart, and
stop Compose without deleting its volumes.

## GitHub Actions check

The workflow runs on pushes to `main` and pull requests targeting `main`.
After pushing a branch update or opening/updating a pull request, open the
repository's **Actions** tab, choose **CI**, select the run for that commit or
pull request, and confirm the quality job's compile, offline test, evaluation,
and Docker build steps all pass. No GitHub Actions run is claimed by this
guide.
