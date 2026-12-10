# ESGnews Daily Report

Every day: fetch financial news (Alpaca), keep what carries ESG information (student prefilter), label and summarise it (LLM), store it, serve it read-only over a REST API for a separate frontend. The design is in `docs/spec.pdf` (architecture, frontend scope, API v1).

Three parts that share nothing but `db/schema.sql` and HTTP/JSON; none imports another's code. One uv project (`pyproject.toml` in the root, one `.venv`); the parts are folders.

```
db/schema.sql            the database: tables, constraints, the 35 issues. The contract between pipeline and API
pipeline/                writes the database
  esgnews_daily/           config, alpaca (fetch + clean), student (prefilter), teacher (LLM), db, run (steps + CLI), prompt.toml
  dags/daily_report.py     the Airflow DAG: fetch -> dedup -> score -> label -> load
api/                     reads the database (read-only connection)
  app/main.py, config.py, database.py, schemas.py
  app/routers/system.py (/health, /meta), reports.py (/reports), articles.py (/articles)
  tests/                   pytest, on a small database made from db/schema.sql
frontend/                static web app (index.html, app.js, config.js, style.css), no build; talks to the API only (config.js holds its address). The API serves it at / for local use; on a server it can be hosted anywhere
docs/spec.tex, spec.pdf  the spec for the frontend
.env.example             keys and settings; copy to .env
```

## Run (all from the root)

```
cp .env.example .env                       # fill in the Alpaca keys and the Gemini project; put the student folder in models/student
uv sync
uv run esgnews-daily init-db               # creates data/daily.db
uv run esgnews-daily run 2026-12-08        # all steps for one New York date; --step label runs one step again
uv run esgnews-daily backfill 2026-12-01 2026-12-08

uv run pytest
uv run fastapi dev api/app/main.py         # the frontend at http://127.0.0.1:8000 , the API docs at /docs
```

Scheduling: `uv run esgnews-daily airflow` starts Airflow with this project's DAG folder and data folder, no variables to export (the folders can be changed with AIRFLOW_HOME and DAGS_FOLDER in `.env`; other arguments go to the airflow command, e.g. `uv run esgnews-daily airflow dags list-import-errors`). The DAG runs every hour and adds the new articles of the current New York day to that day's report (in the first 3 hours of a day it also looks at yesterday for late articles). Airflow needs Linux/WSL. Its web page is at http://localhost:8080; unpause the DAG `esgnews_daily` there.

## Decisions

- **Student** is a `save_pretrained` folder; the pipeline loads it with `transformers` only. Copy `data/models/<run>` of the research project to `models/student`. Threshold 0.7025.
- **Prompt** `pipeline/esgnews_daily/prompt.toml` is a copy of `[task]` in the research project's `configs/label.toml`, plus a `summary` field; the step fails if its 35 issue names differ from `issues` in the database.
- **Dates**: `report_date` is the New York date of `created_at`; `published_at` is UTC.
- **Incremental**: every article that went through the student (and the LLM, when it passed) is recorded in `processed`, kept or not, so an hourly run handles only new articles and never calls the LLM twice for one. An article the LLM could not answer is not recorded and is tried again next hour. To redo a day with a new prompt or threshold: `uv run esgnews-daily reset DATE`, then run it.
- **Counts of a report** (they grow through the day): `fetched` = distinct articles processed (not counted: same Alpaca id, same text, text under 100 characters); `passed` = above the threshold; `article_count` = those the LLM kept.
- **Not stored**: the article text; only title, link, our summary and labels.
