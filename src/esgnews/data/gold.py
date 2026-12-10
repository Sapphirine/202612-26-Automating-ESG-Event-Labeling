"""The gold sets of data/gold/: raw files of data/raw/ normalized into the columns of the sample plus the gold label, so that labeling reads them like the sample (`label batch submit --source <set>`).

mlesg1: the ML-ESG English test set, paragraphs with one MSCI key issue each (`issue`); no article without an ESG event.
esgftse: the ESG-FTSE corpus, whole articles about ten large UK companies, each judged ESG-relevant or not (`relevant`); only that binary label is kept.
A gold set has no title, date or ticker, is never split and never trained on; evaluation compares the teacher's and the student's answers with its label.
"""
import hashlib
import json
import urllib.request
from collections import Counter

import duckdb

from ..label.prompt import ISSUES
from ..paths import GOLD, RAW
from .registry import GOLD_SETS

MLESG_REPO = "TheFinAI/en-mlesg"
MLESG_HOWTO = """data/raw/mlesg1/ has no parquet file. The English ML-ESG test set is gated on Hugging Face: open https://huggingface.co/datasets/TheFinAI/en-mlesg,
sign in, accept the terms (CC BY-NC-ND 4.0, research use, cite the ML-ESG paper), sign in here once with `uv run hf auth login`, and run:
uv run esgnews data download mlesg1"""
FTSE_URL = "https://raw.githubusercontent.com/mariavpavlova/ESG-FTSE-Corpus/main/esg_ftse_corpus.json"
FTSE_FILE = RAW / "esgftse" / "esg_ftse_corpus.json"


def download(name: str) -> None:
    """Fetch the raw file of a gold set into data/raw/<name>/."""
    {"mlesg1": _download_mlesg1, "esgftse": _download_esgftse}[name]()


def _download_mlesg1() -> None:
    """Download the parquet files of the gated dataset into data/raw/mlesg1/; needs a Hugging Face login (or HF_TOKEN) of an account that accepted the terms."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        LocalTokenNotFoundError,
    )

    try:
        path = snapshot_download(MLESG_REPO, repo_type="dataset", allow_patterns=["*.parquet"], local_dir=RAW / "mlesg1")
    except LocalTokenNotFoundError:
        raise SystemExit("not signed in to Hugging Face; run: uv run hf auth login   (or set HF_TOKEN)") from None
    except GatedRepoError:
        raise SystemExit(f"access to {MLESG_REPO} is not granted for this account; accept the terms at https://huggingface.co/datasets/{MLESG_REPO}") from None
    except HfHubHTTPError as e:
        raise SystemExit(f"download failed: {e}") from None
    files = sorted(RAW.joinpath("mlesg1").rglob("*.parquet"))
    print(f"{len(files)} parquet file(s) in {path}; next: uv run esgnews data gold mlesg1")


def _download_esgftse() -> None:
    """Download the corpus file (12 MB) of the ESG-FTSE repository into data/raw/esgftse/."""
    FTSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FTSE_FILE.with_suffix(".part")
    try:
        urllib.request.urlretrieve(FTSE_URL, tmp)
        json.loads(tmp.read_text())
    except (OSError, ValueError) as e:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"download of {FTSE_URL} failed: {e}") from None
    tmp.replace(FTSE_FILE)
    print(f"{FTSE_FILE} ({FTSE_FILE.stat().st_size / 1e6:.1f} MB); next: uv run esgnews data gold esgftse")


def gold(name: str | None, redo: bool) -> None:
    """Normalize the raw file of a gold set (of every gold set whose raw file exists when no name is given) into data/gold/<name>.parquet and <name>.report.json; an existing output is kept unless redo is set."""
    have = {"mlesg1": any(RAW.joinpath("mlesg1").rglob("*.parquet")), "esgftse": FTSE_FILE.exists()}
    names = [name] if name else [n for n in GOLD_SETS if have[n]]
    if not names:
        raise SystemExit("no raw gold set in data/raw/; run: uv run esgnews data download " + " ".join(GOLD_SETS))
    for n in names:
        out = GOLD / f"{n}.parquet"
        if out.exists() and not redo:
            print(f"{out} exists; use --redo to make it again")
        elif n == "mlesg1":
            _gold_mlesg1(out)
        else:
            _gold_esgftse(out)


def _write(kept: list[dict], out, label: str) -> None:
    """Write the rows (article_id, body, the label column, order) as a parquet file in the columns of the sample plus the label."""
    GOLD.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text("\n".join(json.dumps(r) for r in kept))
    duckdb.sql(f"""COPY (SELECT article_id, article_id AS body_id, NULL::VARCHAR AS ticker, NULL::DATE AS date, NULL::BIGINT AS year, '' AS title, '' AS url, body,
                  'gold' AS part, "order"::BIGINT AS "order", {label} FROM read_json('{tmp}', format='newline_delimited')) TO '{out}' (FORMAT parquet)""")
    tmp.unlink()


def _dedupe(rows: list[tuple[str, object]]) -> tuple[list[dict], int, int]:
    """The rows (text, label) as dicts with an article_id and an order, the first of identical texts only; also the number of duplicates and of those with another label."""
    seen: dict[str, object] = {}
    kept, duplicates, conflicts = [], 0, 0
    for text, label in rows:
        text = text.strip()
        if not text:
            continue
        if text in seen:
            duplicates, conflicts = duplicates + 1, conflicts + (seen[text] != label)
            continue
        seen[text] = label
        kept.append({"article_id": hashlib.md5(text.encode()).hexdigest()[:16], "body": text, "label": label, "order": len(kept)})
    return kept, duplicates, conflicts


def _gold_mlesg1(out) -> None:
    files = sorted((RAW / "mlesg1").rglob("*.parquet"))
    if not files:
        raise SystemExit(MLESG_HOWTO)
    rows = duckdb.sql("SELECT text, answer FROM read_parquet([" + ", ".join(f"'{f}'" for f in files) + "])").fetchall()
    unknown = sorted({a for _, a in rows if a not in ISSUES})
    if unknown:
        raise SystemExit(f"labels that are not key issues of configs/label.toml: {unknown}; map them to its names before using the set")
    kept, duplicates, conflicts = _dedupe(rows)
    _write([{**{k: v for k, v in r.items() if k != "label"}, "issue": r["label"]} for r in kept], out, "issue")
    counts = Counter(r["label"] for r in kept)
    report = {"articles": len(kept), "duplicates_dropped": duplicates, "duplicates_with_another_label": conflicts,
              "issues_present": len(counts), "issues_missing": [i for i in ISSUES if i not in counts], "by_issue": dict(counts.most_common())}
    (GOLD / "mlesg1.report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(kept)} articles in {out} ({duplicates} duplicate texts dropped, {conflicts} of them with another label); {len(counts)} of the {len(ISSUES)} key issues present")
    print(f"missing issues: {', '.join(report['issues_missing']) or 'none'}")


def _gold_esgftse(out) -> None:
    """The file is a table written column by column ({column: {row: value}}): `text`, `Relevance label` (0 or 1) and `Primary label` (0, or E, S or G for a relevant article).
    An article is relevant when it has a primary label; a row whose relevance label says otherwise is counted in the report and follows the primary label, which the paper's counts match."""
    raw = json.loads(FTSE_FILE.read_text())
    missing = {"text", "Relevance label", "Primary label"} - set(raw)
    if missing:
        raise SystemExit(f"{FTSE_FILE} has no column {sorted(missing)}; its columns are {sorted(raw)}")
    primary = [raw["Primary label"][k] for k in raw["text"]]
    unknown = sorted({str(p) for p in primary} - {"0", "E", "S", "G"})
    if unknown:
        raise SystemExit(f"primary labels that are not 0, E, S or G: {unknown}")
    disagree = sum(bool(raw["Relevance label"][k]) != (p != 0) for k, p in zip(raw["text"], primary))
    kept, duplicates, conflicts = _dedupe([(raw["text"][k], p != 0) for k, p in zip(raw["text"], primary)])
    _write([{**{k: v for k, v in r.items() if k != "label"}, "relevant": r["label"]} for r in kept], out, "relevant")
    lengths = [len(r["body"]) for r in kept]
    report = {"articles": len(kept), "relevant": sum(r["label"] for r in kept), "irrelevant": sum(not r["label"] for r in kept),
              "duplicates_dropped": duplicates, "duplicates_with_another_label": conflicts, "relevance_label_disagrees_with_primary_label": disagree,
              "chars": {"min": min(lengths), "mean": round(sum(lengths) / len(lengths)), "max": max(lengths)}}
    (GOLD / "esgftse.report.json").write_text(json.dumps(report, indent=1))
    print(f"{len(kept)} articles in {out}: {report['relevant']} relevant, {report['irrelevant']} irrelevant ({duplicates} duplicate texts dropped, {conflicts} of them with another label; "
          f"{disagree} rows whose relevance label disagrees with the primary label)")
