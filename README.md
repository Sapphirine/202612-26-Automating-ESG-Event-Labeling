# ESGnews Daily Report

> [!IMPORTANT]
> $\color{red}{\textbf{READ THIS FIRST: this is the daily branch. This repository has two branches, and each holds one half of the project.}}$
>
> | Branch | What it holds | README |
> |---|---|---|
> | `daily` (the branch you are on) | The daily report system: Airflow pipeline, REST API and web page | this file |
> | `main` | The research pipeline: data, teacher labeling, student training, threshold, evaluation | the `README.md` on that branch |
>
> $\color{red}{\textbf{To see the research pipeline, switch branch: open the branch menu on GitHub and choose main, or run}}$ `git clone -b main https://github.com/Sapphirine/Automating-ESG-Event-Labeling.git` (an existing clone: `git checkout main`).
>
> The two branches share no files and are never merged. Each is a complete uv project: run its commands from the root of that branch, after reading its README. The daily report needs the trained student model, which is not stored in Git (see Deploy below).

Every hour: fetch financial news (Alpaca), keep what carries ESG information (student prefilter), label and summarise it (LLM), store it, serve it read-only over a REST API and a web page. The design is in `docs/spec.pdf` (architecture, frontend scope, API v1).

Three parts that share nothing but `db/schema.sql` and HTTP/JSON; none imports another's code. One uv project (`pyproject.toml` in the root, one `.venv`); the parts are folders.

```
Alpaca news API -> Airflow DAG (fetch, dedup, score, label, load) -> SQLite -> FastAPI (read-only) -> web page
```

```
db/schema.sql            the database: tables, constraints, the 35 issues. The contract between pipeline and API
pipeline/                writes the database
  esgnews_daily/           config, alpaca (fetch + clean), student (prefilter), teacher (LLM), db, run (steps + CLI), prompt.toml
  dags/daily_report.py     the Airflow DAG: fetch -> dedup -> score -> label -> load
api/                     reads the database (read-only connection)
  app/main.py, config.py, database.py, schemas.py
  app/routers/system.py (/health, /meta), reports.py (/reports), articles.py (/articles)
  tests/                   pytest, on a small database made from db/schema.sql
frontend/                static web app (index.html, app.js, config.js, style.css), no build; the API serves it at /
models/student/          the student model folder (you provide it; git-ignored)
data/                    created at run time: daily.db, work/ (files between steps), airflow/ (Airflow's own state)
docs/spec.tex, spec.pdf  the spec for the frontend
.env.example             keys and settings; copy to .env
```

## Deploy

All commands run from the repository root. Steps 1-7 get everything running on one machine (a laptop with WSL, or a server); "Run as services" makes it survive logouts and reboots.

### 1. Requirements

| Need | Why |
|---|---|
| Linux, or Windows with WSL2 (Ubuntu) | Airflow does not run on native Windows. Keep the repository inside the Linux file system (`~/esgnews-daily`), not under `/mnt/c` |
| [uv](https://docs.astral.sh/uv/) | installs Python 3.12/3.13 and every dependency: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| [gcloud CLI](https://cloud.google.com/sdk/docs/install) | credentials for Gemini on Vertex AI |
| Alpaca account | a key id and secret with access to the news API |
| Google Cloud project, billing on, **Vertex AI API enabled** | the LLM step is billed to it (about USD 1 per day at 400 articles) |
| the student model folder | a `save_pretrained` folder (ModernBERT, one output), see step 3 |
| about 5 GB disk, 8 GB RAM | torch and the model; the student runs on CPU, a GPU is used when present |

### 2. Install

```
git clone <repository-url> esgnews-daily && cd esgnews-daily
uv sync
```

`uv sync` creates `.venv` with the API, the pipeline and Airflow. The first run downloads torch and takes several minutes. Run every command below with `uv run ...`; no need to activate the environment.

### 3. Configure

```
cp .env.example .env
```

Edit `.env` (it is git-ignored; never commit it):

| Variable | Required | Meaning |
|---|---|---|
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | yes | Alpaca keys |
| `GEMINI_PROJECT` | yes | Google Cloud project id that pays for the LLM calls |
| `AIRFLOW_USER`, `AIRFLOW_PASSWORD` | no | login of the Airflow web page; default `admin` / `admin`. Plain text, local use only: choose a password you use nowhere else |
| everything else | no | listed and commented out in `.env.example`, with defaults (student folder, threshold, model, threads, paths) |

Put the student model in `models/student/` (it must contain `config.json`, the weights and the tokenizer files). From the research project: copy `data/models/<run>` to `models/student`.

### 4. Sign in to Google (LLM)

```
gcloud auth application-default login
gcloud services enable aiplatform.googleapis.com --project <your-project-id>
```

The pipeline uses these credentials automatically. On a server without a browser, use a service account instead (see "Run as services").

### 5. First run by hand

Do this once before Airflow, so that a mistake shows up with a readable error and not inside a scheduler.

```
uv run esgnews-daily init-db
uv run esgnews-daily run $(TZ=America/New_York date +%F)
```

`init-db` creates `data/daily.db`. `run DATE` goes through the five steps for one New York date and prints one line per step (`[fetch ...]`, `[dedup ...]`, `[score ...]`, `[label ...]`, `[load ...]`). `label` shows a progress bar and retries failed calls by itself. A date with no news yet (early morning, weekend) simply loads zero articles.

Optional check: `uv run pytest` runs the API and database tests.

### 6. Start the API and the web page

```
uv run fastapi dev api/app/main.py                              # development: reloads on edit, 127.0.0.1:8000
uv run fastapi run api/app/main.py --host 0.0.0.0 --port 8000   # production-style, reachable from other machines
```

Open http://127.0.0.1:8000 (the web page) or http://127.0.0.1:8000/docs (API docs). Check: `curl http://127.0.0.1:8000/api/v1/health` answers, and `/api/v1/reports` lists the day from step 5. After changing the frontend files, hard-reload once (Ctrl+Shift+R); the server already sends `Cache-Control: no-cache`.

### 7. Start the scheduler (Airflow)

```
uv run esgnews-daily airflow
```

This starts Airflow `standalone` (scheduler, DAG processor, API server and a SQLite metadata database) with this project's DAG folder and the login from `.env`. Open http://localhost:8080 and sign in with `AIRFLOW_USER` / `AIRFLOW_PASSWORD`.

1. Airflow pauses every new DAG. In **Dags**, switch `esgnews_daily` on (the toggle on the right of its row).
2. It then runs at the start of every hour (New York time) and adds the new articles of the current New York day to that day's report. In the first 3 hours of a day it also looks at yesterday, for late articles. Missed hours are not caught up as runs, but the next run fetches everything the day has so far, so nothing is lost.
3. To test now, press the play button on the DAG row and trigger it. The `report_date` parameter can stay at its default.
4. Open the DAG and the run to see the tasks (`report_dates`, then `fetch`, `dedup`, `score`, `label`, `load` for each date). Click a task, then **Logs**, for its output.

Other Airflow commands go through the same entry point, for example `uv run esgnews-daily airflow dags list-import-errors`.

### Verify that it works

- [ ] `curl http://127.0.0.1:8000/api/v1/meta` shows the issue list and the report dates.
- [ ] The web page shows today's report with non-zero Fetched and Passed.
- [ ] In Airflow, the `esgnews_daily` run of the last full hour is green.
- [ ] The Fetched number on the page grows at the next hour (only on a day with new articles).

### Run as services (server)

The two long-running processes are the API and Airflow. Example systemd units; replace `USER` and the path, keep `--no-sync` so that a restart never changes the environment. They are a template: adapt them to your server.

`/etc/systemd/system/esgnews-api.service`

```
[Unit]
Description=ESGnews API
After=network.target

[Service]
User=USER
WorkingDirectory=/home/USER/esgnews-daily
ExecStart=/home/USER/.local/bin/uv run --no-sync fastapi run api/app/main.py --host 127.0.0.1 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

`/etc/systemd/system/esgnews-airflow.service`

```
[Unit]
Description=ESGnews Airflow
After=network.target

[Service]
User=USER
WorkingDirectory=/home/USER/esgnews-daily
ExecStart=/home/USER/.local/bin/uv run --no-sync esgnews-daily airflow
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```
sudo systemctl daemon-reload
sudo systemctl enable --now esgnews-api esgnews-airflow
journalctl -u esgnews-airflow -f
```

- **Credentials without a browser**: create a service account with the role *Vertex AI User*, download its key, and add `Environment=GOOGLE_APPLICATION_CREDENTIALS=/home/USER/gemini-key.json` to the Airflow unit (`chmod 600` the file).
- **Public access**: put a reverse proxy (nginx, Caddy) with HTTPS in front of port 8000 only. The API is read-only and has no login. Do not expose Airflow (port 8080) to the internet; reach it through an SSH tunnel (`ssh -L 8080:localhost:8080 server`).
- **Backup**: the database is one file in WAL mode. `sqlite3 data/daily.db ".backup 'daily-backup.db'"` makes a consistent copy while the pipeline runs; do not use `cp`.
- **Update**: `git pull && uv sync`, then `sudo systemctl restart esgnews-api esgnews-airflow`. A change of `db/schema.sql` does not alter an existing `data/daily.db` (the file only creates a new database), so it needs a migration.

## Operations

```
uv run esgnews-daily run DATE [--step label]     # one New York date, all steps or one; only new articles are added
uv run esgnews-daily backfill 2026-12-01 2026-12-08
uv run esgnews-daily reset DATE                  # forget a date (report, articles, processed), then run it again
```

To redo a day with a new prompt or threshold: `reset DATE`, then `run DATE`. The files between steps are in `data/work/<date>/` and can be deleted at any time.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `uv sync` fails on resolution | the project pins `requires-python >=3.12,<3.14` and Linux only; run it inside WSL/Linux, not Windows |
| Warning that `VIRTUAL_ENV` does not match | another environment is active; run `deactivate`, or ignore it, `uv run` uses the project's `.venv` |
| Airflow login rejected | the password file is rewritten from `.env` at each start: change `.env`, then restart `uv run esgnews-daily airflow` |
| DAG not listed | `uv run esgnews-daily airflow dags list-import-errors` shows why |
| DAG listed but nothing runs | it is paused: switch it on |
| `fetch` fails with 401/403 | wrong Alpaca keys in `.env` |
| `label` fails with a permission or auth error | step 4 not done, `GEMINI_PROJECT` wrong, or Vertex AI API not enabled |
| `label` fails: "answers are invalid" | more than 10% of the LLM answers were unusable; run `run DATE --step label` and then `--step load`. Articles without a valid answer are retried automatically at the next hour |
| `score` fails: student not found | `models/student/` is missing or incomplete |
| API returns 503 | `data/daily.db` does not exist yet: run `init-db` |
| The page shows an old design or script | hard-reload (Ctrl+Shift+R); restart the API once |
| The page is empty | no report yet: run step 5 or trigger the DAG |

## Decisions

- **Student** is a `save_pretrained` folder; the pipeline loads it with `transformers` only. Threshold 0.7025.
- **Prompt** `pipeline/esgnews_daily/prompt.toml` is a copy of `[task]` in the research project's `configs/label.toml`, plus a `summary` field; the step fails if its 35 issue names differ from `issues` in the database.
- **Dates**: `report_date` is the New York date of `created_at`; `published_at` is UTC.
- **Incremental**: every article that went through the student (and the LLM, when it passed) is recorded in `processed`, kept or not, so an hourly run handles only new articles and never calls the LLM twice for one. An article the LLM could not answer is not recorded and is tried again next hour.
- **Counts of a report** (they grow through the day): `fetched` = distinct articles processed (not counted: same Alpaca id, same text, text under 100 characters); `passed` = above the threshold; `article_count` = those the LLM kept.
- **Not stored**: the article text; only title, link, our summary and labels.
