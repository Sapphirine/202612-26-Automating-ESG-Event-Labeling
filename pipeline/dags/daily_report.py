"""The hourly DAG: every hour it adds the new articles of the current New York day to that day's report; five tasks that each call one step of esgnews_daily.run (the same code as the command line).

A run handles only the articles no earlier run has processed (the database remembers them), so the report of today grows through the day and an hour with no news costs almost nothing.
In the first hours after midnight the run also handles yesterday, to pick up articles that reached the provider late. Past days: trigger the DAG by hand with the parameter report_date, or
`uv run esgnews-daily backfill FROM TO` without Airflow. To redo a day from scratch (a new prompt or threshold): `uv run esgnews-daily reset DATE`, then run it.
"""
from datetime import timedelta

import pendulum
from airflow.sdk import Param, dag, task

NEW_YORK = "America/New_York"
LATE_HOURS = 3  # the runs of the first hours of a day also look at the day before


@dag(schedule="0 * * * *", start_date=pendulum.datetime(2026, 12, 1, tz=NEW_YORK), catchup=False, max_active_runs=1, tags=["esgnews"],
     default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
     params={"report_date": Param("", type="string", description="New York date YYYY-MM-DD to process; empty: today (and yesterday in the first hours of a day)")})
def esgnews_daily():
    @task
    def report_dates(params=None, data_interval_end=None, logical_date=None) -> list[str]:
        """The New York dates this run handles: the parameter when it is given (a manual run), else today, and yesterday too in the first hours of the day."""
        if params and params.get("report_date"):
            return [params["report_date"]]
        now = pendulum.instance(data_interval_end or logical_date or pendulum.now(NEW_YORK)).in_timezone(NEW_YORK)
        days = [now.date()] + ([now.date() - timedelta(days=1)] if now.hour < LATE_HOURS else [])
        return [d.isoformat() for d in reversed(days)]

    def step(name: str):
        @task(task_id=name, max_active_tis_per_dag=1)  # one date at a time: the database has one writer
        def run(day: str) -> str:
            from datetime import date

            from esgnews_daily.run import STEP
            STEP[name](date.fromisoformat(day))
            return day
        return run

    days = report_dates()
    fetch, dedup, score, label, load = (step(n) for n in ("fetch", "dedup", "score", "label", "load"))
    load.expand(day=label.expand(day=score.expand(day=dedup.expand(day=fetch.expand(day=days)))))


esgnews_daily()
