"""The Alpaca news archive as a data set for the student: fetched day by day, then drawn as a sample that has the same number of articles from every week.

  data/raw/alpaca/<YYYY-MM-DD>.jsonl  every article Alpaca returns for that UTC day, as returned; one file per finished day
  data/samples/alpaca.parquet         the sample, in the columns of the sample: article_id, body_id, ticker, date, year, title, url, body, part, cluster, order
  data/samples/alpaca.report.json     parameters, candidates, what was dropped, the draw per week

`download` asks the Alpaca market data API (https://data.alpaca.markets/v1beta1/news) for the articles of each day from [alpaca] start until yesterday, 50 per request, and keeps
the day in one file; days that have a file are skipped, so an interrupted download resumes. [alpaca] threads days are fetched at the same time, and one limiter spaces the requests of
all threads to [alpaca] requests_per_minute. The keys are read from the file .env in the root of the repository (APCA_API_KEY_ID, APCA_API_SECRET_KEY).

`sample` reads the files and keeps one article per distinct text (an article with the same Alpaca id or the same text as an earlier one is dropped; the article url is not a key, because
a url can be the page of a company that lists several articles). The text is the `content` of the article with its markup removed, the title is the headline, and the date is the New York
date of `created_at`. A text shorter than [alpaca] min_body_chars is not a candidate. The sample takes the same number of articles from every ISO week (a week with fewer candidates gives
all of them, and the others make up the difference), at random within the week. `order` ranks the articles so that any prefix has the same spread over the weeks, as label expects.
"""
import hashlib
import html
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ..paths import RAW, ROOT, SAMPLES, sample_file
from .config import CFG

AL = CFG.alpaca
KEYS = ROOT / ".env"  # the Alpaca keys; ignored by git
URL = "https://data.alpaca.markets/v1beta1/news"
RAW_DIR = RAW / "alpaca"
PAGE = 50  # articles per request, the most Alpaca returns
NEW_YORK = ZoneInfo("America/New_York")


def _headers() -> dict[str, str]:
    """The request headers with the keys of the file .env in the root of the repository (lines KEY=value)."""
    if not KEYS.exists():
        raise SystemExit(f"{KEYS} not found; create it with the lines APCA_API_KEY_ID=... and APCA_API_SECRET_KEY=...")
    keys = dict(line.split("=", 1) for line in KEYS.read_text(encoding="utf-8").splitlines() if "=" in line and not line.lstrip().startswith("#"))
    keys = {k.strip(): v.strip().strip("'\"") for k, v in keys.items()}
    missing = [k for k in ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY") if not keys.get(k)]
    if missing:
        raise SystemExit(f"{', '.join(missing)} missing in {KEYS}")
    return {"APCA-API-KEY-ID": keys["APCA_API_KEY_ID"], "APCA-API-SECRET-KEY": keys["APCA_API_SECRET_KEY"], "User-Agent": "esgnews/0.1"}


class _Limiter:
    """Spaces the starts of all requests of all threads by 60 / requests_per_minute seconds; a pause after an error holds every thread back."""

    def __init__(self, per_minute: int):
        self.gap, self.next, self.lock = 60 / per_minute, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next)
            self.next = at + self.gap
        time.sleep(max(0.0, at - now))

    def pause(self, seconds: float) -> None:
        with self.lock:
            self.next = max(self.next, time.monotonic() + seconds)


def _get(params: dict, headers: dict[str, str], limiter: _Limiter) -> dict:
    """One request; a rate limit or a server error is retried after a pause that grows, the same for all threads."""
    req = urllib.request.Request(f"{URL}?{urllib.parse.urlencode(params)}", headers=headers)
    for attempt in range(6):
        limiter.wait()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise SystemExit(f"Alpaca answered {e.code}: {e.read()[:300].decode(errors='replace')}") from None
        except OSError:
            pass
        limiter.pause(5 * (attempt + 1))
    raise SystemExit("Alpaca does not answer; run the command again to continue")


def _day(day: date, headers: dict[str, str], limiter: _Limiter) -> int:
    """Fetch all articles created on a UTC day, oldest first, into its file; the number of articles."""
    params = {"start": f"{day}T00:00:00Z", "end": f"{day}T23:59:59Z", "limit": PAGE, "sort": "asc", "include_content": "true"}
    out: list[dict] = []
    while True:
        body = _get(params, headers, limiter)
        out += body["news"]
        if not body.get("next_page_token"):
            break
        params["page_token"] = body["next_page_token"]
    tmp = RAW_DIR / f"{day}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(a) + "\n" for a in out), encoding="utf-8")
    tmp.replace(RAW_DIR / f"{day}.jsonl")
    return len(out)


def download() -> None:
    headers = _headers()
    first, last = date.fromisoformat(AL.start), datetime.now(UTC).date() - timedelta(days=1)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [d for d in days if not (RAW_DIR / f"{d}.jsonl").exists()]
    print(f"[alpaca] {len(days)} days from {first} to {last}: {len(days) - len(todo)} done, {len(todo)} to do; {AL.threads} threads, at most {AL.requests_per_minute} requests a minute")
    limiter, t0 = _Limiter(AL.requests_per_minute), time.time()
    ex = ThreadPoolExecutor(AL.threads)
    try:
        futures = {ex.submit(_day, d, headers, limiter): d for d in todo}
        for n, f in enumerate(as_completed(futures), 1):
            left = int((time.time() - t0) / n * (len(todo) - n))
            print(f"  {futures[f]}  {f.result():>6} articles  {n}/{len(todo)}  ETA {left // 3600}h{left % 3600 // 60:02d}m", flush=True)
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)  # days under way finish and are kept; the others are not started
        raise
    ex.shutdown()
    print(f"[alpaca] {len(days)} days in {RAW_DIR}")


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _equal_quotas(avail: dict[str, int], total: int) -> dict[str, int]:
    """The same quota for every key, except that a key never gets more than it has and the others make up the difference."""
    quota, free, left = {}, dict(avail), total
    while free and left > 0:
        share = left / len(free)
        small = {k: n for k, n in free.items() if n <= share}
        if not small:
            base, extra = divmod(left, len(free))
            for i, k in enumerate(sorted(free)):
                quota[k] = base + (i < extra)
            return quota
        for k, n in small.items():
            quota[k] = n
            left -= n
            del free[k]
    return {**quota, **{k: 0 for k in free}}


def sample(size: int | None, redo: bool) -> None:
    files = sorted(RAW_DIR.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"{RAW_DIR} has no files; run: uv run esgnews data download alpaca")
    out = sample_file("alpaca")
    if out.exists() and not redo:
        raise SystemExit(f"{out} exists; use --redo to draw it again")
    size = int(size or AL.size)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    dropped: Counter = Counter()
    sources: Counter = Counter()
    seen_id, seen_text = set(), set()
    rows: list[tuple] = []  # article_id, body_id, ticker, date, title, url, body, week
    for f in files:
        for line in f.open(encoding="utf-8"):
            a = json.loads(line)
            if a["id"] in seen_id:
                dropped["same_id"] += 1
                continue
            seen_id.add(a["id"])
            title, body = _plain(a["headline"]), _plain(a["content"])
            if not title or len(body) < AL.min_body_chars:
                dropped["too_short"] += 1
                continue
            body_id = hashlib.md5(body.encode()).hexdigest()[:16]
            if body_id in seen_text:
                dropped["same_text"] += 1
                continue
            seen_text.add(body_id)
            day = datetime.fromisoformat(a["created_at"]).astimezone(NEW_YORK).date()
            iso = day.isocalendar()
            sources[a["source"]] += 1
            rows.append((f"alpaca-{a['id']}", body_id, (a.get("symbols") or [None])[0], day, title, a.get("url"), body, f"{iso.year}-W{iso.week:02d}"))
    print(f"[alpaca] {len(rows)} candidates of {len(seen_id)} articles in {len(files)} files; dropped {dict(dropped)}  {int(time.time() - t0)}s")

    week = np.array([r[7] for r in rows])
    weeks, counts = np.unique(week, return_counts=True)
    quota = _equal_quotas(dict(zip(weeks.tolist(), counts.tolist(), strict=True)), size)
    rng = np.random.default_rng(AL.seed)
    pick, spread = [], []
    for w in weeks.tolist():
        idx = rng.permutation(np.flatnonzero(week == w))[:quota[w]]
        pick += idx.tolist()
        spread += [(p + 0.5) / quota[w] for p in range(len(idx))]
    pick = np.array(pick, dtype=np.int64)
    order = np.empty(len(pick), dtype=np.int64)
    order[np.lexsort((rng.random(len(pick)), np.array(spread)))] = np.arange(len(pick))

    chosen = [rows[i] for i in pick]
    t = pa.table({
        "article_id": [r[0] for r in chosen], "body_id": [r[1] for r in chosen], "ticker": [r[2] for r in chosen], "date": pa.array([r[3] for r in chosen], type=pa.date32()),
        "year": pa.array([r[3].year for r in chosen], type=pa.int32()), "title": [r[4] for r in chosen], "url": [r[5] for r in chosen], "body": [r[6] for r in chosen],
        "part": ["alpaca"] * len(chosen), "cluster": pa.array([None] * len(chosen), type=pa.int32()), "order": pa.array(order, type=pa.int32())})
    t = t.take(pc.sort_indices(t["article_id"]))
    tmp = out.with_name(out.name + ".tmp")
    pq.write_table(t, tmp, compression=CFG.stage.compression)
    tmp.replace(out)

    report = {"size": size, "drawn": len(chosen), "candidates": len(rows), "articles_read": len(seen_id), "dropped": dict(dropped), "params": AL.model_dump(exclude={"size"}),
              "first_date": str(min(r[3] for r in rows)), "last_date": str(max(r[3] for r in rows)), "candidate_sources": dict(sources.most_common(10)),
              "per_week": {w: {"candidates": int(c), "drawn": int(quota[w])} for w, c in zip(weeks.tolist(), counts.tolist(), strict=True)}}
    (SAMPLES / "alpaca.report.json").write_text(json.dumps(report, indent=1))
    print(f"[alpaca] {len(chosen)} articles from {len(weeks)} weeks in {out}  ({int(time.time() - t0)}s); report: {SAMPLES / 'alpaca.report.json'}")
