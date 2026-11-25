# ESGnews

Automating ESG event labeling from news: an LLM labels a sample, a small encoder is trained on those labels, and humans validate both.
This repository is built stage by stage; see Project status at the end.

All commands run from the repository root, in WSL, through uv (`uv sync` once to create the environment).

## Data module

```
uv run esgnews data list                       # data sources and their sizes
uv run esgnews data download fnspid_news       # about 23 GB into data/raw/; resumable, verifies SHA-256
uv run esgnews data stage fnspid_news          # clean + deduplicate into data/news/, partitioned by ticker
uv run esgnews data dedup embed                # embed the distinct bodies (needs the embedding service)
uv run esgnews data dedup edges                # similar pairs within each ticker, kept for threshold sweeps
```

Everything is controlled by `configs/data.toml`; the sources are registered in `src/esgnews/data/registry.py`.

### What `stage` does

Raw CSV to Parquet in two passes (DuckDB, streaming, spills to `data/tmp`):

1. Rows are normalized (trimmed text, missing values as NULL, timestamp reduced to a date). The four extractive summary columns of the raw file are dropped.
2. Rows breaking a rule in `[filter]` are dropped: no ticker, too short title or body, mostly Cyrillic text, date out of range, ticker outside `[subset]`.
3. Exact duplicates are removed in two chained steps: same ticker and URL, then same ticker, date and normalized title. The row with the longest body wins.
4. Output goes to `data/news/ticker=XXX/*.parquet`, built in `data/news.tmp` and renamed at the end. A JSON report with the row count lost to each rule, some sample titles per rule and summary statistics is written to `data/news.report.json`.

### Output (the contract for later stages)

Later stages read `data/news/` directly. Columns: `article_id` (16 hex characters, a hash of ticker and URL, stable across runs), then the columns in `stage.keep_columns`:
`date`, `title`, `ticker`, `url`, `body`. Rows are not sorted within a ticker. Rows without a body (about 57% of the ticker-tagged rows in FNSPID) are dropped, which leaves 2.45M rows with full text.
The output is one row per (ticker, article): the same story tagged with several tickers appears once under each. Near-duplicate articles within a ticker are removed by `dedup`.

### What `dedup` does

Run once over the whole corpus; every step reads the previous step's output from `data/dedup/` and writes its own. `embed` needs the embedding service running (see below); a full run takes several hours.

```
data/dedup/bodies.parquet        distinct bodies: body_id, body (sorted by body_id; one row group per embedding shard)
data/dedup/embeddings/           emb-NNNNN.parquet (body_id, emb) and meta.json
data/dedup/articles.parquet      article_id, ticker, body_id, date, n_chars
data/dedup/edges.parquet         ticker, body_a, body_b, cos
data/dedup/edges.report.json     number of edges per 0.01 band of cosine similarity
```

1. `embed`: the distinct bodies (about 1.17M, keyed by a hash of the body) go to `bodies.parquet`, then through the embedding service in shards of 8192 into `embeddings/` (float16, L2-normalized). Finished shards are skipped on a re-run; `embeddings/meta.json` records the model and `max_length`, and a service with other settings is refused.
2. `edges`: per ticker, all pairs of distinct bodies with cosine similarity of at least `dedup.edge_floor` go to `edges.parquet`, with a histogram of the similarities in `edges.report.json`. The similarity is computed once, so the threshold can be swept afterwards without recomputing.

### Testing on a sample

`stage` takes `--input` (a CSV file or glob) and `--output`, so rule changes can be tried on a small sample without touching `data/news`.

## Embedding service

```
uv sync --project envs/embed-service           # TensorFlow environment, created once
uv run esgnews embed serve                     # starts the service in the background, returns when it is ready
uv run esgnews embed status | stop
```

One process serves `opensearch-project/opensearch-neural-embed-v1` (Keras + TensorFlow with XLA, 2048-d, texts cut at `max_length` = 1024 tokens) on the port in `configs/embed.toml`; other stages call it over HTTP through `esgnews.embed.client`. XLA compiles one program per padded length at startup, which takes a few minutes before the service is ready. Its log is `data/run/embed-<port>.log`. It runs in its own environment (`envs/embed-service`) with the CUDA libraries on `LD_LIBRARY_PATH`; without them TensorFlow would fall back to the CPU.

## Project status

| Stage | State |
|---|---|
| Data: download, stage | Done. FNSPID news (23 GB CSV) staged to `data/news/`: 2,450,490 rows, 4,675 tickers, 2009-04-08 to 2023-12-31, about 2.7 GB. |
| Embedding service | Done. Matches the model card's similarities within 0.0017 (largest deviation with XLA: 0.0007); about 38 texts/s at 1024 tokens, so roughly 8.5 hours for the 1.17M distinct bodies. |
| Dedup: `embed`, `edges` | Written and checked for syntax; not yet run on the full corpus. |
| Dedup: `sample`, `apply` | Not written. They need the similarity histogram from `edges`. |
| Sampling, labeling, training, inference, evaluation | Not started. |
| ML-ESG validation set | Not registered as a data source; needed at the evaluation stage. |

Decisions that shape the later stages:

- Duplicates are removed within a ticker only; the same story under several tickers stays as one row per ticker.
- Whether a company is really the subject of an article is not decided in the data module: the LLM teacher and the student both output a relevance label, so the label schema needs a "company is not the subject" outcome.
- Training samples are chosen without the heuristic company-name signals: stratified by year (2023 holds 38% of the rows) with a cap per ticker, otherwise random; later batches can use the relevance labels.
- The dedup threshold is chosen from a parameter sweep over `edges` with a report to check it, not fixed in advance (`dedup.edge_floor = 0.85` only limits which pairs are stored).
