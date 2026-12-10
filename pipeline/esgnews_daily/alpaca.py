"""The Alpaca news API (https://data.alpaca.markets/v1beta1/news): the articles of one report date, and their cleaning into `Article`."""
import hashlib
import html
import re
import time
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from .config import settings
from .models import Article

URL = "https://data.alpaca.markets/v1beta1/news"
PAGE = 50  # articles per request, the most Alpaca returns
NEW_YORK = ZoneInfo("America/New_York")


def window(day: date) -> tuple[datetime, datetime]:
    """The New York calendar day as a half-open interval in UTC."""
    start = datetime(day.year, day.month, day.day, tzinfo=NEW_YORK)
    return start.astimezone(UTC), (start + timedelta(days=1)).astimezone(UTC)


def _get(client: httpx.Client, params: dict) -> dict:
    """One request; a rate limit, a server error or a lost connection is retried after a pause that grows."""
    for attempt in range(6):
        try:
            r = client.get(URL, params=params)
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r.json()
        except httpx.TransportError:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("Alpaca does not answer")


def fetch(day: date) -> list[dict]:
    """Every article Alpaca has created in the New York day `day` (up to now, for today), oldest first, as returned."""
    if not (settings.apca_api_key_id and settings.apca_api_secret_key):
        raise SystemExit("APCA_API_KEY_ID and APCA_API_SECRET_KEY are not set; put them in the .env file in the root of the repository")
    start, end = window(day)
    end = min(end, datetime.now(UTC))  # today: the articles so far
    if end <= start:  # the day has just begun
        return []
    params = {"start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": (end - timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": PAGE, "sort": "asc", "include_content": "true"}
    headers = {"APCA-API-KEY-ID": settings.apca_api_key_id, "APCA-API-SECRET-KEY": settings.apca_api_secret_key, "User-Agent": "esgnews-daily/0.1"}
    out: list[dict] = []
    with httpx.Client(headers=headers, timeout=60) as client:
        while True:
            body = _get(client, params)
            out += body["news"]
            if not body.get("next_page_token"):
                return out
            params["page_token"] = body["next_page_token"]


def plain(text: str | None) -> str:
    """The text without markup, entities and runs of white space."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def parse(raw: dict) -> Article | None:
    """The article of an Alpaca record; None when it has no title or its text is shorter than min_body_chars."""
    title, body = plain(raw.get("headline")), plain(raw.get("content"))
    if not title or len(body) < settings.min_body_chars:
        return None
    at = datetime.fromisoformat(raw["created_at"]).astimezone(UTC)
    return Article(id=f"alpaca-{raw['id']}", body_hash=hashlib.md5(body.encode()).hexdigest()[:16], title=title, body=body, source=raw.get("source"), url=raw.get("url") or "",
                   published_at=at.strftime("%Y-%m-%dT%H:%M:%SZ"), report_date=at.astimezone(NEW_YORK).date())
