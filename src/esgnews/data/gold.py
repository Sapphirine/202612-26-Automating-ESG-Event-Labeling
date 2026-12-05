"""The ML-ESG gold set: the raw English test set in data/raw/mlesg1/ (`data download mlesg1`) normalized to data/gold/mlesg1.parquet, in the columns of the sample.

Labeling reads it like the sample (`label batch submit --source mlesg1`), and evaluation compares the teacher's and the student's answers with its `issue`.
The set is paragraphs with one MSCI key issue each: no title, date or ticker, and no article without an ESG event. It is never split or trained on.
"""
import hashlib
import json
from collections import Counter

import duckdb

from ..label.prompt import ISSUES
from ..paths import GOLD, RAW

REPO = "TheFinAI/en-mlesg"
HOWTO = """data/raw/mlesg1/ has no parquet file. The English ML-ESG test set is gated on Hugging Face: open https://huggingface.co/datasets/TheFinAI/en-mlesg,
sign in, accept the terms (CC BY-NC-ND 4.0, research use, cite the ML-ESG paper), sign in here once with `uv run hf auth login`, and run:
uv run esgnews data download mlesg1"""


def download() -> None:
    """Download the parquet files of the gated dataset into data/raw/mlesg1/; needs a Hugging Face login (or HF_TOKEN) of an account that accepted the terms."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalTokenNotFoundError

    try:
        path = snapshot_download(REPO, repo_type="dataset", allow_patterns=["*.parquet"], local_dir=RAW / "mlesg1")
    except LocalTokenNotFoundError:
        raise SystemExit("not signed in to Hugging Face; run: uv run hf auth login   (or set HF_TOKEN)") from None
    except GatedRepoError:
        raise SystemExit(f"access to {REPO} is not granted for this account; accept the terms at https://huggingface.co/datasets/{REPO}") from None
    except HfHubHTTPError as e:
        raise SystemExit(f"download failed: {e}") from None
    files = sorted(RAW.joinpath("mlesg1").rglob("*.parquet"))
    print(f"{len(files)} parquet file(s) in {path}; next: uv run esgnews data gold")


def gold(redo: bool) -> None:
    """Normalize the raw file into data/gold/mlesg1.parquet and data/gold/mlesg1.report.json; an existing output is kept unless redo is set."""
    out = GOLD / "mlesg1.parquet"
    if out.exists() and not redo:
        print(f"{out} exists; use --redo to make it again")
        return
    files = sorted((RAW / "mlesg1").rglob("*.parquet"))
    if not files:
        raise SystemExit(HOWTO)
    rows = duckdb.sql("SELECT text, answer FROM read_parquet([" + ", ".join(f"'{f}'" for f in files) + "])").fetchall()
    unknown = sorted({a for _, a in rows if a not in ISSUES})
    if unknown:
        raise SystemExit(f"labels that are not key issues of configs/label.toml: {unknown}; map them to its names before using the set")
    seen: dict[str, str] = {}
    kept, duplicates, conflicts = [], 0, 0
    for text, issue in rows:
        text = text.strip()
        if not text:
            continue
        if text in seen:
            duplicates, conflicts = duplicates + 1, conflicts + (seen[text] != issue)
            continue
        seen[text] = issue
        kept.append({"article_id": hashlib.md5(text.encode()).hexdigest()[:16], "body": text, "issue": issue, "order": len(kept)})
    GOLD.mkdir(parents=True, exist_ok=True)
    tmp = GOLD / "mlesg1.tmp.json"
    tmp.write_text("\n".join(json.dumps(r) for r in kept))
    duckdb.sql(f"""COPY (SELECT article_id, article_id AS body_id, NULL::VARCHAR AS ticker, NULL::DATE AS date, NULL::BIGINT AS year, '' AS title, '' AS url, body,
                  'gold' AS part, "order"::BIGINT AS "order", issue FROM read_json('{tmp}', format='newline_delimited')) TO '{out}' (FORMAT parquet)""")
    tmp.unlink()
    counts = Counter(r["issue"] for r in kept)
    report = {"articles": len(kept), "duplicates_dropped": duplicates, "duplicates_with_another_label": conflicts,
              "issues_present": len(counts), "issues_missing": [i for i in ISSUES if i not in counts], "by_issue": dict(counts.most_common())}
    (GOLD / "mlesg1.report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(kept)} articles in {out} ({duplicates} duplicate texts dropped, {conflicts} of them with another label); {len(counts)} of the {len(ISSUES)} key issues present")
    print(f"missing issues: {', '.join(report['issues_missing']) or 'none'}")
