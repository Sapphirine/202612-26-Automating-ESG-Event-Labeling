from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

RAW = DATA / "raw"  # original downloads, never modified
NEWS = DATA / "news"  # cleaned, deduplicated news, partitioned by ticker; downstream stages read from here
DEDUP = DATA / "dedup"  # output of the dedup stage, one file or directory per step
TMP = DATA / "tmp"  # spill files of the query engine; safe to delete when nothing is running
RUN = DATA / "run"  # pid registry and logs of background services
