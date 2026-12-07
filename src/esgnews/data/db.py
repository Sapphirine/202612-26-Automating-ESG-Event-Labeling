"""The query engine of the data stages: the connection setup shared by stage, embeddings and sample, and a runner that shows DuckDB's progress estimate."""
import sys
import threading
import time

import duckdb

from ..paths import TMP
from .config import CFG


def connect(preserve_order: bool = True) -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with the memory and thread limits of [stage], spilling to data/tmp; its progress is read by `run`, not printed by DuckDB."""
    ST = CFG.stage
    TMP.mkdir(parents=True, exist_ok=True)
    config = {"threads": str(ST.threads), "memory_limit": ST.memory_limit, "temp_directory": str(TMP)}
    if not preserve_order:
        config["preserve_insertion_order"] = "false"
    con = duckdb.connect(config=config)
    con.execute("SET enable_progress_bar = true")
    con.execute("SET enable_progress_bar_print = false")
    return con


def run(con: duckdb.DuckDBPyConnection, sql: str, label: str) -> list:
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
