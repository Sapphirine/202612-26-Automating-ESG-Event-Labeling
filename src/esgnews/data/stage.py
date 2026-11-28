"""Stage a news source: raw CSV -> cleaned, deduplicated Parquet partitioned by ticker, plus a JSON report.

Two passes over the CSV. Pass 1 counts how many rows break each rule (and samples some of their titles) without writing anything;
pass 2 writes the rows that pass every rule, with exact duplicates removed within a ticker. One article tagged with several tickers
stays as one row per ticker. Near-duplicates are not removed here: the train/validation/test split keeps them in one split, and whether a
company is really the subject of an article is decided at the labeling stage. The raw file is never modified, and the output is built in <output>.tmp and renamed at the end,
so an interrupted run leaves no half-written output.
"""

import json
import re
import shutil
import sys
import threading
import time
from datetime import date
from pathlib import Path

import duckdb

from ..paths import NEWS, TMP
from .config import CFG
from .registry import Source

ST, FL, SUB = CFG["stage"], CFG["filter"], CFG["subset"]

# canonical column -> column of the raw file (the raw file's row index and four summary columns are not used)
RAW_COLUMNS = {"date": "Date", "title": "Article_title", "ticker": "Stock_symbol", "url": "Url",
               "publisher": "Publisher", "author": "Author", "body": "Article"}
CYRILLIC = r"\x{0400}-\x{04FF}"  # character range, RE2 syntax
EMPTY = "'', 'null', 'none', 'nan'"  # spellings of a missing value in the raw file


def _clean(col: str) -> str:
    return f"CASE WHEN lower(trim({col})) IN ({EMPTY}) THEN NULL ELSE trim({col}) END"


def _run(con: duckdb.DuckDBPyConnection, sql: str, label: str) -> list:
    """Run a query in a worker thread and show DuckDB's progress estimate until it finishes.

    The estimate follows the scan of the input; at 100 % the query may still be sorting or writing, which the display says.
    """
    box: dict = {}

    def work() -> None:
        try:
            box["rows"] = con.execute(sql).fetchall()
        except BaseException as e:  # re-raised in the calling thread
            box["err"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    tty = sys.stdout.isatty()
    t0 = time.time()
    try:
        while t.is_alive():
            pct = con.query_progress()
            el = int(time.time() - t0)
            frac = min(max(pct, 0.0), 100.0) / 100
            bar = "#" * int(24 * frac) + "." * (24 - int(24 * frac))
            note = f"{pct:5.1f}%" if 0 <= pct < 99.95 else "finishing (sorting / writing)" if pct >= 99.95 else "starting"
            line = f"  {label} [{bar}] {note}  elapsed {el // 60}m{el % 60:02d}s"
            print("\r" + line + "\033[K" if tty else line, end="" if tty else "\n", flush=True)
            t.join(0.5 if tty else 30)
    except KeyboardInterrupt:
        con.interrupt()
        raise
    if "err" not in box and tty:  # the estimate is only a scan heuristic; a finished query is complete by definition
        el = int(time.time() - t0)
        print("\r" + f"  {label} [{'#' * 24}] 100.0%  elapsed {el // 60}m{el % 60:02d}s" + "\033[K", end="")
    if tty:
        print()
    if "err" in box:
        raise box["err"]
    return box["rows"]


def _normalize(con: duckdb.DuckDBPyConnection, files: str, rejects: bool) -> None:
    """Define the view n: the raw CSV with canonical column names, trimmed text, missing values as NULL and the timestamp as a date."""
    c = {k: _clean(f'"{v}"') for k, v in RAW_COLUMNS.items()}
    opts = "store_rejects=true" if rejects else "ignore_errors=true"  # pass 1 counts rows that fail to parse; pass 2 reads the same rows
    con.execute(f"""CREATE OR REPLACE TEMP VIEW n AS SELECT
        try_cast(substr({c['date']}, 1, 10) AS DATE) AS date, {c['title']} AS title, upper({c['ticker']}) AS ticker,
        {c['url']} AS url, {c['publisher']} AS publisher, {c['author']} AS author, {c['body']} AS body
        FROM read_csv('{files.replace("'", "''")}', header=true, all_varchar=true, {opts})""")


def _rules() -> dict[str, str]:
    """The enabled filter rules as SQL conditions that are true for a row to DROP."""
    r: dict[str, str] = {}
    if FL["require_ticker"]:
        r["no_ticker"] = "ticker IS NULL"
    if FL["min_title_chars"] > 0:
        r["short_title"] = f"coalesce(length(title), 0) < {int(FL['min_title_chars'])}"
    if FL["min_body_chars"] > 0:
        r["short_body"] = f"coalesce(length(body), 0) < {int(FL['min_body_chars'])}"
    if FL["max_cyrillic_share"] < 1:
        txt = "(coalesce(title, '') || ' ' || substr(coalesce(body, ''), 1, 1000))"
        r["cyrillic"] = f"length(regexp_replace({txt}, '[^{CYRILLIC}]', '', 'g')) > {float(FL['max_cyrillic_share'])} * length({txt})"
    if FL["date_min"] or FL["date_max"]:
        cond = ["date IS NULL"]
        if FL["date_min"]:
            cond.append(f"date < DATE '{date.fromisoformat(FL['date_min'])}'")
        if FL["date_max"]:
            cond.append(f"date > DATE '{date.fromisoformat(FL['date_max'])}'")
        r["bad_date"] = " OR ".join(cond)
    if SUB["tickers"]:
        if not all(re.fullmatch(r"[A-Z0-9.\-]+", t) for t in SUB["tickers"]):
            raise SystemExit("subset.tickers must be upper-case ticker symbols")
        r["not_in_subset"] = "coalesce(ticker NOT IN (" + ", ".join(f"'{t}'" for t in SUB["tickers"]) + "), true)"
    return r


def _count(con: duckdb.DuckDBPyConnection, rules: dict[str, str], drop: str) -> dict:
    """Pass 1: one scan that counts the rows in, the rows failing each rule (independently), the rows passing all, and the distinct (ticker, url) keys among them."""
    k = int(ST["sample_titles"])
    sel = ["count(*)", f"count(*) FILTER (WHERE NOT ({drop}))",
           f"count(DISTINCT coalesce(ticker, '') || '|' || coalesce(url, title, '')) FILTER (WHERE NOT ({drop}))"]
    for e in rules.values():
        sel += [f"count(*) FILTER (WHERE {e})", f"arg_min(title, hash(coalesce(url, title, '')), {k}) FILTER (WHERE {e})"]
    row = _run(con, "SELECT " + ", ".join(sel) + " FROM n", "pass 1")[0]
    out = {"rows_in": row[0], "rows_pass": row[1], "keys": row[2], "rules": {}}
    for i, name in enumerate(rules):
        samples = [t[:120] for t in (row[4 + 2 * i] or []) if t]
        out["rules"][name] = {"rows_failing": row[3 + 2 * i], "sample_titles": samples}
    try:
        out["csv_rejects"] = con.execute("SELECT count(*) FROM reject_errors").fetchone()[0]
    except duckdb.CatalogException:  # no rejects table: nothing failed to parse
        out["csv_rejects"] = 0
    return out


def _write(con: duckdb.DuckDBPyConnection, drop: str, cols: list[str], dest: Path) -> int:
    """Pass 2: drop rule violations, remove exact duplicates in two chained steps, and write Parquet partitioned by ticker.

    Step 1: same ticker and URL (the title stands in when there is no URL). Step 2: same ticker, date and normalized title.
    Within a group the row with the longest body wins, then the earliest date; the choice does not depend on file order.
    """
    title_key = "trim(regexp_replace(lower(title), '[^a-z0-9]+', ' ', 'g'))"
    sql = f"""COPY (
        SELECT substr(md5(coalesce(ticker, '') || '|' || dkey), 1, 16) AS article_id, {", ".join(cols)}
        FROM (
            SELECT * FROM (
                SELECT *, coalesce(url, title, '') AS dkey FROM n WHERE NOT ({drop})
                QUALIFY row_number() OVER (PARTITION BY ticker, dkey
                                           ORDER BY length(body) DESC NULLS LAST, date, title, hash(body)) = 1
            )
            QUALIFY row_number() OVER (PARTITION BY ticker, date, coalesce({title_key}, dkey)
                                       ORDER BY length(body) DESC NULLS LAST, url, hash(body)) = 1
        )
    ) TO '{dest}' (FORMAT parquet, PARTITION_BY (ticker), WRITE_PARTITION_COLUMNS true,
                   COMPRESSION {ST['compression']}, ROW_GROUP_SIZE {int(ST['row_group_size'])})"""
    return _run(con, sql, "pass 2")[0][0]


def _check(con: duckdb.DuckDBPyConnection, dest: Path, expected: int, cols: list[str]) -> dict:
    """Read the output back: the row count must match and article_id must be unique. Returns summary statistics for the report."""
    src = f"read_parquet('{dest}/*/*.parquet', hive_partitioning=false)"
    rows, ids = con.execute(f"SELECT count(*), count(DISTINCT article_id) FROM {src}").fetchone()
    if rows != expected or ids != rows:
        raise SystemExit(f"self-check failed: {rows} rows read back, {expected} written, {ids} distinct article_id")
    per = "SELECT ticker, count(*) c FROM " + src + " GROUP BY 1"
    t = con.execute(f"SELECT count(*), min(c), median(c), max(c) FROM ({per})").fetchone()
    stats = {"tickers": t[0], "rows_per_ticker": {"min": t[1], "median": t[2], "max": t[3]}}
    if "date" in cols:
        stats["date_range"] = [str(x) for x in con.execute(f"SELECT min(date), max(date) FROM {src}").fetchone()]
    if "body" in cols:
        b = con.execute(f"SELECT avg(length(body)), median(length(body)), quantile_cont(length(body), 0.9) FROM {src}").fetchone()
        stats["body_chars"] = {"mean": round(b[0]), "median": round(b[1]), "p90": round(b[2])}
    return stats


def stage(src: Source, input_files: str | None, output: Path | None, redo: bool) -> None:
    files = input_files or str(src.path)
    if not input_files and not src.path.exists():
        raise SystemExit(f"{src.path} not found; run: esgnews data download {src.name}")
    out = output or NEWS
    tmp = out.with_name(out.name + ".tmp")
    if out.exists():
        if not redo:
            print(f"{out} already exists; use --redo to rebuild it")
            return
        shutil.rmtree(out)
    shutil.rmtree(tmp, ignore_errors=True)

    cols = list(ST["keep_columns"])
    if "ticker" not in cols or not set(cols) <= set(RAW_COLUMNS):
        raise SystemExit(f"stage.keep_columns must include ticker and only use: {', '.join(RAW_COLUMNS)}")
    rules = _rules()
    drop = " OR ".join(f"({e})" for e in rules.values()) or "false"

    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"threads": str(ST["threads"]), "memory_limit": ST["memory_limit"],
                                 "temp_directory": str(TMP), "preserve_insertion_order": "false"})
    con.execute("SET enable_progress_bar = true")
    con.execute("SET enable_progress_bar_print = false")  # progress is read by _run, not printed by DuckDB
    t0 = time.time()
    print(f"[{src.name}] pass 1/2: counting rule violations in {files}")
    _normalize(con, files, rejects=True)
    r = _count(con, rules, drop)
    print(f"  {r['rows_in']:,} rows read, {r['rows_pass']:,} pass the rules ({time.time() - t0:.0f} s)")

    print(f"[{src.name}] pass 2/2: removing duplicates and writing {out}")
    _normalize(con, files, rejects=False)
    n_out = _write(con, drop, cols, tmp)
    stats = _check(con, tmp, n_out, cols)
    tmp.replace(out)

    report = {"source": src.name, "input": files, "output": str(out), "seconds": round(time.time() - t0),
              "settings": {"filter": FL, "subset": SUB, "keep_columns": cols},
              "rows_in": r["rows_in"], "csv_rows_rejected": r["csv_rejects"], "rules": r["rules"],
              "rows_after_rules": r["rows_pass"],
              "duplicates_removed": {"same_ticker_url": r["rows_pass"] - r["keys"], "same_ticker_date_title": r["keys"] - n_out},
              "rows_out": n_out, **stats}
    rp = out.with_name(out.name + ".report.json")
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"  rows failing each rule (independent counts; a row can fail several):")
    for k, v in r["rules"].items():
        print(f"    {k:<14}{v['rows_failing']:>12,}")
    d = report["duplicates_removed"]
    print(f"  duplicates removed: {d['same_ticker_url']:,} same ticker+URL, {d['same_ticker_date_title']:,} same ticker+date+title")
    print(f"  rows out: {n_out:,} in {stats['tickers']:,} tickers; report: {rp}")
