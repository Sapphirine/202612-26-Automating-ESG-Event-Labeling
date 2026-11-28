from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

RAW = DATA / "raw"  # original downloads, never modified
NEWS = DATA / "news"  # cleaned, deduplicated news, partitioned by ticker; downstream stages read from here
EMBEDDINGS = DATA / "embeddings"  # embeddings of the distinct article bodies, made once over the whole corpus
SAMPLES = DATA / "samples"  # articles drawn for labeling, one file per round
TMP = DATA / "tmp"  # spill files of the query engine; safe to delete when nothing is running
RUN = DATA / "run"  # pid registry and logs of background services
