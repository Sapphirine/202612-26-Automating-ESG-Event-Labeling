API = "/api/v1"


def ids(response) -> list[str]:
    return [a["id"] for a in response.json()["items"]]


def test_health(client):
    assert client.get(f"{API}/health").json() == {"status": "ok", "latest_report_date": "2026-12-09", "model_version": "test"}


def test_meta(client):
    body = client.get(f"{API}/meta").json()
    assert len(body["issues"]) == 35
    assert {"id": "carbon_emissions", "name": "Carbon Emissions", "pillar": "E"} in body["issues"]
    assert body["scopes"] == ["company", "industry", "general"]
    assert body["impact_types"] == ["opportunity", "risk", "cannot_distinguish"]


def test_reports_list(client):
    body = client.get(f"{API}/reports").json()
    assert body["total"] == 3
    assert [r["date"] for r in body["items"]] == ["2026-12-09", "2026-12-08", "2026-12-07"]
    assert [r["date"] for r in client.get(f"{API}/reports", params={"from": "2026-12-08", "to": "2026-12-08"}).json()["items"]] == ["2026-12-08"]


def test_report_header(client):
    body = client.get(f"{API}/reports/2026-12-07").json()
    assert body["fetched"] == 120 and body["passed"] == 30 and body["article_count"] == 2
    assert body["by_issue"] == {"carbon_emissions": 1, "board": 1, "labor_management": 1}
    assert body["by_scope"] == {"company": 2}
    assert body["by_impact"] == {"opportunity": 1, "risk": 1}


def test_report_missing_and_invalid(client):
    assert client.get(f"{API}/reports/2026-01-01").status_code == 404
    assert client.get(f"{API}/reports/yesterday").status_code == 422


def test_articles_order_and_object(client):
    r = client.get(f"{API}/articles")
    assert ids(r) == ["a3", "a2", "a1"]  # newest first
    a = next(x for x in r.json()["items"] if x["id"] == "a1")
    assert a["issues"] == ["carbon_emissions", "board"] and a["pillars"] == ["E", "G"]
    assert a["report_date"] == "2026-12-07" and a["url"] == "https://example.com/a1" and a["student_score"] == 0.91


def test_articles_filters(client):
    get = lambda **p: ids(client.get(f"{API}/articles", params=p))  # noqa: E731
    assert get(report_date="2026-12-07") == ["a2", "a1"]
    assert get(**{"from": "2026-12-08"}) == ["a3"]
    assert get(pillar="S") == ["a2"]
    assert get(scope="general") == ["a3"]
    assert get(impact_type="risk") == ["a2"]
    assert get(source="other") == ["a3"]
    assert get(q="strike") == ["a2"]
    assert get(q="100%") == ["a2"]  # % is not a wildcard
    assert get(q="nothing like this") == []
    assert get(sort="score_desc") == ["a1", "a2", "a3"]
    assert sorted(client.get(f"{API}/articles", params=[("issue", "board"), ("issue", "accounting")]).json()["items"], key=lambda a: a["id"])[0]["id"] == "a1"


def test_articles_paging(client):
    body = client.get(f"{API}/articles", params={"limit": 1, "offset": 1}).json()
    assert body["total"] == 3 and body["limit"] == 1 and body["offset"] == 1 and [a["id"] for a in body["items"]] == ["a2"]


def test_articles_invalid(client):
    assert client.get(f"{API}/articles", params={"issue": "no_such_issue"}).status_code == 422
    assert client.get(f"{API}/articles", params={"scope": "world"}).status_code == 422
    assert client.get(f"{API}/articles", params={"limit": 1000}).status_code == 422


def test_database_missing(client, tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "daily_db", tmp_path / "none.db")
    assert client.get(f"{API}/health").status_code == 503


def test_frontend_served_and_api_first(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert client.get("/config.js").status_code == 200
    assert client.get("/style.css").headers["cache-control"] == "no-cache"  # an edit of the frontend must show without a forced reload
    assert client.get(f"{API}/health").status_code == 200  # the mount at / does not hide the API


def test_parallel_requests(db_path):
    """The page asks for /health, /meta and /reports at the same time."""
    from concurrent.futures import ThreadPoolExecutor

    from fastapi.testclient import TestClient

    from app.main import app

    def get(path):
        with TestClient(app) as c:
            return c.get(f"{API}{path}").status_code

    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(get, ["/health", "/meta", "/reports", "/articles"] * 6))
    assert set(codes) == {200}
