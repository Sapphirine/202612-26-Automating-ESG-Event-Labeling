# ESGnews

Automating ESG event labeling from news: an LLM labels a sample, a small encoder is trained on those labels, and humans validate both.
This repository is built stage by stage; see Project status at the end.

All commands run from the repository root, in WSL, through uv (`uv sync` once to create the environment).

## Data module

```
uv run esgnews data list                       # data sources and their sizes
uv run esgnews data download fnspid_news       # about 23 GB into data/raw/; resumable, verifies SHA-256
uv run esgnews data stage fnspid_news          # clean + deduplicate into data/news/, partitioned by ticker
uv run esgnews data embed                      # embed the distinct bodies into data/embeddings/ (needs the embedding service)
uv run esgnews data sample [--size N]          # draw the articles to label into data/samples/
uv run esgnews data split                      # split the sample into train, validation and test, keeping near-duplicates together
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
The output is one row per (ticker, article): the same story tagged with several tickers appears once under each. Near-duplicate articles are kept (see below).

### What `embed` does

Run once over the whole corpus; it needs the embedding service running (see below), and a full run takes several hours.

```
data/embeddings/bodies.parquet        body_id, body: every distinct body, sorted by body_id; one row group per shard
data/embeddings/emb-NNNNN.parquet     body_id, emb (float16, L2-normalized, 2048-d), one file per shard
data/embeddings/meta.json             model, dimension, max_length and dtype of the embeddings
```

`body_id` is the first 16 hex characters of the MD5 of the body, so a story tagged with several tickers has one embedding (about 1.17M distinct bodies for 2.45M rows). The shards are 8192 bodies each (`embeddings.shard_rows`); finished shards are skipped on a re-run, and a service with other settings than `meta.json` is refused.

### What `sample` does

Draws the articles to label in one go: `data/samples/sample.parquet` plus `sample.report.json` with the spread over years, tickers and parts and the number of rejected candidates. It reads `data/news` and `data/embeddings` and does not need the embedding service; an existing sample is kept unless `--redo` is given. Parameters are in `[sample]` of `configs/data.toml`.

- The unit is the distinct body: a story under several tickers is drawn once, under one random ticker.
- Random part (`random_share` of the sample): the quota of a year is proportional to its row count to the power `year_exponent` (0.5), random within a year. Validation and test are cut from this part only, so their metrics are unbiased within a year.
- Coverage part: the embeddings are clustered into 200 clusters and articles are taken round-robin over the clusters, so rare topics are not drowned by ordinary news. Training data only. No keyword or company-name signal is used.
- In both parts an article is rejected when its ticker already holds `ticker_cap` of the sample, or when its cosine similarity to an article drawn before reaches `dup_cos` (0.95). This keeps out almost identical texts only; recurring templates whose members differ in content (ETF flow notices, option listings) are not limited and keep their share of the corpus.
- The `order` column ranks the articles within each part so that a prefix keeps the design (year proportions, even spread over clusters). The size is set generously and labeling goes in `order`, so the budget decides where to stop, not the sampler.

### Near-duplicates and the train/validation/test split

Near-duplicates stay in the corpus. The corpus is full of twins (rewritten wire stories, republished articles, and recurring templates such as ETF flow notices or option listings): in a random sample of 60,000 distinct bodies, 17% had another body in the sample with cosine similarity of at least 0.95, and 34% at least 0.90. Deleting them from the corpus would not be reliable (by eye, only about half of the high-similarity pairs a rule flagged were real duplicates), and it is not what protects an evaluation. What matters is that no article in validation or test has a near-twin in training, so this is handled when the sample is split.

### What `split` does

Reads `data/samples/sample.parquet` and the embeddings (not the embedding service) and writes `data/samples/split.parquet` (`article_id`, `body_id`, `group`, `group_size`, `split`) and `split.report.json`. An existing split is kept unless `--redo` is given, because once labels exist a different split would mix labeled articles between the splits. Parameters are in `[split]` of `configs/data.toml`.

1. Articles with cosine similarity of at least `group_cos` (0.90) are joined into a group, ignoring ticker and date; the relation is transitive.
2. A group goes to one split as a whole. Only a group made entirely of articles of the random part, and of at most `max_group` articles, can go to validation or test; every other group is training data. The coverage part is therefore always training data.
3. Eligible groups are placed year by year along the `order` column, each into the split furthest below its target share (`val_share`, `test_share` of the random part), so any prefix of the labeling order keeps the proportions.
4. The audit recomputes the highest similarity between every two splits independently of the groups and stops with an error, writing nothing, if one reaches `group_cos`. The report also gives, for validation and test, the distribution of the similarity to the closest training article.

This guarantees that no two articles of different splits have a similarity of 0.90 or more. Pairs between 0.85 and 0.90 can still cross splits; a lower `group_cos` leaks less but makes groups larger and leaves fewer articles for evaluation. The guarantee covers the sample only, which is all that is labeled.

### Testing on a sample

`stage` takes `--input` (a CSV file or glob) and `--output`, so rule changes can be tried on a small sample without touching `data/news`.

## Embedding service

```
uv sync --project envs/embed-service           # TensorFlow environment, created once
uv run esgnews embed serve                     # starts the service in the background, returns when it is ready
uv run esgnews embed status | stop
```

One process serves `opensearch-project/opensearch-neural-embed-v1` (Keras + TensorFlow with XLA, 2048-d, texts cut at `max_length` = 1024 tokens) on the port in `configs/embed.toml`; other stages call it over HTTP through `esgnews.embed.client`. XLA compiles one program per padded length at startup, which takes a few minutes before the service is ready. Its log is `data/run/embed-<port>.log`. It runs in its own environment (`envs/embed-service`) with the CUDA libraries on `LD_LIBRARY_PATH`; without them TensorFlow would fall back to the CPU.

## LLM service

```
uv run esgnews llm install                     # llama.cpp (CUDA build) and the GGUF model into data/llm/, about 18 GB, multi-connection, resumable, checksums verified
uv run esgnews embed stop                      # the embedding service holds GPU memory; the LLM service refuses to start next to it
uv run esgnews llm serve                       # starts the service in the background, returns when the model is loaded
uv run esgnews llm status | stop
uv run esgnews llm bench [--n N]               # throughput on articles of the sample: with and without the prompt cache, one request or all slots at once
```

One process serves `ggml-org/Inkling-2-Mini-GGUF` (IQ4_NL, 17.6 GB: a looped mixture-of-experts model, 4-bit experts in layers 0-19, everything else 8-bit) through llama.cpp's `llama-server`, an OpenAI-compatible HTTP API, on the port in `configs/llm.toml`; other stages call it through `esgnews.llm.client` (`chat`, `chat_many`). The file is larger than the 12 GB of GPU memory, so the expert weights of layers 0-5 and 18-23 stay in system memory and everything else, with the key/value cache, is on the GPU. The looped layers 6-17 keep their experts on the GPU because of a known llama.cpp bug (issue 32710); to free GPU memory lower `context`, `parallel` or `ubatch` in `[server]`. The embedding and the LLM service do not run at the same time: both need the GPU. The service is not built on Keras or XLA: the model is far larger than GPU and system memory allow there, and llama.cpp runs its own CUDA kernels. Its log is `data/run/llm-<port>.log`.

## Project status

| Stage | State |
|---|---|
| Data: download, stage | Done. FNSPID news (23 GB CSV) staged to `data/news/`: 2,450,490 rows, 4,675 tickers, 2009-04-08 to 2023-12-31, about 2.7 GB. |
| Embedding service | Done. Matches the model card's similarities within 0.0017; about 38 texts/s at 1024 tokens. |
| Embeddings of the bodies | Done. 1,174,124 distinct bodies in 144 shards, about 4.3 GB. |
| Sampling | Implemented (`data sample`); a 2,000-article test sample exists, the real size is not set. |
| Group split and leakage audit | Implemented (`data split`), run on a 2,000-article test sample: no two articles of different splits reach a similarity of 0.90. |
| LLM service | Running with Inkling 2 Mini on the 12 GB GPU. The service log shows about 280 to 380 tokens/s reading a prompt and about 18 tokens/s writing an answer, with 2 slots; the full `llm bench` result is not recorded here yet. |
| Labeling, training, inference, evaluation | Not started: the label schema, a human-labeled set to compare teachers on, and the choice of teacher are open. |
| ML-ESG validation set | Not registered as a data source; needed at the evaluation stage. |

Decisions that shape the later stages:

- Duplicates are removed only when exact (within a ticker, in `stage`). The same story under several tickers stays as one row per ticker, so the split has to work on `body_id`, not on article rows.
- Whether a company is really the subject of an article is not decided in the data module: the LLM teacher and the student both output a relevance label, so the label schema needs a "company is not the subject" outcome.
- Training samples are chosen without heuristic company-name or keyword signals: the random part is stratified by year (2023 holds 38% of the rows), the coverage part is spread over embedding clusters, and both have a cap per ticker; recurring templates are not capped, only almost identical texts are. The labeling order follows the `order` column of the sample.
- The teacher model is not fixed. Inkling 2 Mini is served locally (4-bit GGUF through llama.cpp, expert weights partly in system memory); every candidate has to be compared on a human-labeled set for accuracy, calibration and time per article before it labels the training data. Hosted decision models (Jev) are left out for now: closed weights, an alpha API, and the data would leave the machine.
