# Data module

Download, clean, embed and sample the news, and turn the gold sets into a form that labeling and evaluation read. Everything is controlled by `configs/data.toml`; the sources are registered in `src/esgnews/data/registry.py`. All commands run from the repository root.

## Commands

```
uv run esgnews data list                       # data sources and their sizes
uv run esgnews data download fnspid_news       # about 23 GB into data/raw/; resumable, verifies SHA-256
uv run esgnews data stage fnspid_news          # clean + deduplicate into data/news/, partitioned by ticker
uv run esgnews data embed                      # embed the distinct bodies into data/embeddings/ (needs the embedding service)
uv run esgnews data sample [--size N]          # draw the articles to label into data/samples/
uv run hf auth login                           # once, with an account that accepted the terms of the gated ML-ESG dataset
uv run esgnews data download mlesg1 esgftse    # the ML-ESG English test set (Hugging Face) and the ESG-FTSE corpus (GitHub, 12 MB) into data/raw/
uv run esgnews data gold [mlesg1|esgftse]      # normalize them into data/gold/<set>.parquet (all whose raw file exists when no set is given)
uv run esgnews data download alpaca            # the Alpaca news archive since [alpaca] start into data/raw/alpaca/, one file per day; needs the Alpaca keys in .env
uv run esgnews data alpaca [--size N]          # draw the Alpaca sample into data/samples/alpaca.parquet: the same number of articles from every week
uv run esgnews data split [--source alpaca]    # after labeling: split the labeled articles into train, validation and test, keeping near-duplicates together
```

## `stage`: raw CSV to clean Parquet

Two passes with DuckDB (streaming, spills to `data/tmp`):

1. Rows are normalized (trimmed text, missing values as NULL, timestamp reduced to a date). The four extractive summary columns of the raw file are dropped.
2. Rows breaking a rule in `[filter]` are dropped: no ticker, too short title or body, mostly Cyrillic text, date out of range, ticker outside `[subset]`.
3. Exact duplicates are removed in two chained steps: same ticker and URL, then same ticker, date and normalized title. The row with the longest body wins.
4. Output goes to `data/news/ticker=XXX/*.parquet`, built in `data/news.tmp` and renamed at the end. A JSON report with the row count lost to each rule, some sample titles per rule and summary statistics is written to `data/news.report.json`.

`stage` also takes `--input` (a CSV file or glob) and `--output`, so rule changes can be tried on a small sample without touching `data/news`.

### Output: the contract for later stages

Later stages read `data/news/` directly.

- Columns: `article_id` (16 hex characters, a hash of ticker and URL, stable across runs), then the columns in `stage.keep_columns`: `date`, `title`, `ticker`, `url`, `body`. Rows are not sorted within a ticker.
- Rows without a body (about 57% of the ticker-tagged rows in FNSPID) are dropped, which leaves 2.45M rows with full text.
- One row per (ticker, article): the same story tagged with several tickers appears once under each. Near-duplicate articles are kept (see below).

## `embed`: one vector per distinct body

Run once over the whole corpus. It needs the [embedding service](#embedding-service) running, and a full run takes several hours.

```
data/embeddings/bodies.parquet        body_id, body: every distinct body, sorted by body_id; one row group per shard
data/embeddings/emb-NNNNN.parquet     body_id, emb (float16, L2-normalized, 2048-d), one file per shard
data/embeddings/meta.json             model, dimension, max_length and dtype of the embeddings
```

`body_id` is the first 16 hex characters of the MD5 of the body, so a story tagged with several tickers has one embedding (about 1.17M distinct bodies for 2.45M rows). The shards are 8192 bodies each (`embeddings.shard_rows`); finished shards are skipped on a re-run, and a service with other settings than `meta.json` is refused.

## `sample`: which articles to label

Draws the articles to label in one go: `data/samples/sample.parquet` plus `sample.report.json` with the spread over years, tickers and parts and the number of rejected candidates. It reads `data/news` and `data/embeddings` and does not need the embedding service; an existing sample is kept unless `--redo` is given. Parameters are in `[sample]` of `configs/data.toml`.

- The unit is the distinct body: a story under several tickers is drawn once, under one random ticker.
- **Random part** (`random_share` of the sample): the quota of a year is proportional to its row count to the power `year_exponent` (0.5), random within a year. Unbiased within a year.
- **Coverage part**: the embeddings are clustered into 200 clusters and articles are taken round-robin over the clusters, so rare topics are not drowned by ordinary news. No keyword or company-name signal is used.
- In both parts an article is rejected when its ticker already holds `ticker_cap` of the sample, or when its cosine similarity to an article drawn before reaches `dup_cos` (0.95). This keeps out almost identical texts only; recurring templates whose members differ in content (ETF flow notices, option listings) are not limited and keep their share of the corpus.
- The `order` column ranks the articles within each part so that a prefix keeps the design (year proportions, even spread over clusters). The size is set generously and labeling goes in `order`, so the budget decides where to stop, not the sampler.

## Near-duplicates and the train/validation/test split

Near-duplicates stay in the corpus. The corpus is full of twins (rewritten wire stories, republished articles, and recurring templates such as ETF flow notices or option listings): in a random sample of 60,000 distinct bodies, 17% had another body in the sample with cosine similarity of at least 0.95, and 34% at least 0.90. Deleting them from the corpus would not be reliable (by eye, only about half of the high-similarity pairs a rule flagged were real duplicates), and it is not what protects an evaluation. What matters is that no article in validation or test has a near-twin in training, so this is handled when the sample is split. Duplicates are removed from the corpus only when exact (within a ticker, in `stage`); because the same story under several tickers stays as one row per ticker, the split works on `body_id`, not on article rows.

### `split`

Runs after labeling. It reads the articles labeled successfully in a gate run, `data/labels/<name>.jsonl` (`--name`, default `gate-<model name of configs/label.toml>`), because the student learns only the gate label, the sample and the embeddings (not the embedding service), and writes `data/samples/<set>.split.parquet` (`article_id`, `body_id`, `group`, `group_size`, `split`, `part`) and `split.report.json`. Parameters are in `[split]` of `configs/data.toml`.

1. Articles with cosine similarity of at least `group_cos` (0.90) are joined into a group, ignoring ticker and date; the relation is transitive. A group of more than `max_group` articles is training data.
2. The groups are placed one at a time, those with the rarest gate answer first, each into the split whose share of the answers in the group is furthest below its target, so that both answers (`esg` true and false) are spread over train, validation and test in the shares `val_share`, `test_share` and the rest.
3. The audit recomputes the highest similarity between every two splits independently of the groups and stops with an error, writing nothing, if one reaches `group_cos`. The report also gives, for validation and test, the distribution of the similarity to the closest training article.
4. The report lists the articles per gate answer and split. The detailed labels (key issues) are not used for the split; they fall where the groups fall, in the proportions of the gate answer.

What this guarantees, and what it does not:

- No two labeled articles of different splits have a similarity of 0.90 or more. Pairs between 0.85 and 0.90 can still cross splits; a lower `group_cos` leaks less but makes groups larger and leaves fewer articles for evaluation.
- An existing split is kept unless `--redo` is given. The split is made once, when labeling is done and before the final student is trained, because articles that move between splits afterwards would leak into the evaluation of a model trained on the old split.
- Because both answers are spread evenly, validation and test have the mix of the labeled articles, which is not the mix of the corpus (the coverage part over-represents rare topics). `part` is kept in `split.parquet`, so a figure that depends on the natural mix can be computed on the articles of the random part only.

## `alpaca`: a second data set with the texts of the daily report

The Alpaca news archive (`data.alpaca.markets/v1beta1/news`, free plan) holds short articles, a median of about 500 characters of `content` with no markup, most of them from `fiscal.ai`: the texts the student will meet in a daily report. It is a second data set for the student.

- **Download** (`data download alpaca`): the archive returned nothing before 2026-05 when probed, so `[alpaca] start` is 2026-05-01. The days from then until yesterday (UTC) go to `data/raw/alpaca/<date>.jsonl` as Alpaca returns them, 50 articles per request, `[alpaca] threads` days at the same time under one limiter that holds all requests to `requests_per_minute` (190; the free plan allows 200). A day that has a file is skipped, so an interrupted run resumes. The keys `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` are read from the file `.env` in the repository root (ignored by git).
- **Sample** (`data alpaca`): one article per distinct text (the article url is not a key: a url can be the page of a company that lists several articles); the headline and the content become title and text, the date is the New York date of `created_at`; `[alpaca] size` articles are drawn with the same number from every ISO week (a week with fewer candidates gives all of them), at random within the week. The result is `data/samples/alpaca.parquet` in the columns of the sample, with `part` `alpaca` and an `order` whose every prefix has the same spread over the weeks, and `alpaca.report.json`.
- **From there** it is a data set like the sample: `label batch submit --source alpaca --task gate` (run `gate-<model>-alpaca`), `data split --source alpaca` (the near-duplicate groups need embeddings, which the embedding service makes at the start of the split) and `train fit --data alpaca`.

## `gold`: the human-labeled reference sets

Turns the ML-ESG English test set and the ESG-FTSE corpus into the gold sets that labeling and evaluation read.

- **ML-ESG** (`mlesg1`): gated on Hugging Face (`TheFinAI/en-mlesg`, CC BY-NC-ND 4.0, access after a short form that a person fills in). With an account that has accepted the terms, run `uv run hf auth login` once (or set `HF_TOKEN`); `data download mlesg1` fetches its parquet files into `data/raw/mlesg1/` and says what is missing when the login or the access is not there. `data gold mlesg1` writes `data/gold/mlesg1.parquet` and `mlesg1.report.json`. Only the English test set (300 paragraphs, key issue only) is openly available; the impact-type labels of ML-ESG-2 for English are given on request to the organizers and are not part of this set.
- **ESG-FTSE** (`esgftse`): Pavlova et al., FinNLP 2024; 3,913 English news articles about the ten largest FTSE 100 companies, two expert annotators, kappa 0.97 for relevance. One 12 MB JSON file of the repository `mariavpavlova/ESG-FTSE-Corpus` (GPL-3.0 licence file; the paper is CC BY-NC 4.0; cite the paper). `data download esgftse` fetches it into `data/raw/esgftse/` and `data gold esgftse` writes `data/gold/esgftse.parquet` and `esgftse.report.json`.

What the gold files contain:

- The columns of the sample (`article_id`, `body_id`, `ticker`, `date`, `year`, `title`, `url`, `body`, `part`, `order`) so that labeling reads them like the sample, plus the gold label: `issue`, the gold key issue, for `mlesg1`; `relevant`, whether the article is ESG-relevant (it names one of the ten companies and has an ESG topic), for `esgftse`, of which only this binary label is kept, not its E, S or G primary label.
- `ticker`, `date` and `title` are empty and `part` is `gold`: `mlesg1` is paragraphs, and its file joins title and text into one string, which is kept as the body; `esgftse` has the article text alone, without title, date or company name. The text is kept as the file has it, with the title joined to the text by an underscore, the `_x000D_` line-break escapes and some mis-decoded characters.
- Of the 3,913 ESG-FTSE articles 19 are exact duplicate texts and are dropped, which leaves 3,894: 1,177 relevant, 2,717 irrelevant. A row whose relevance label disagrees with its primary label follows the primary label (the paper's counts match it) and is counted in the report.
- A label that is not a key issue of `configs/label.toml` stops the run with the unknown names, so a mapping is never guessed. The report lists the issues present and the issues missing from the set (ML-ESG has 33 of the 35).
- The gold set is never added to `data/samples/`, never split and never trained on.

## Embedding service

The embeddings of `data embed` and of the Alpaca split come from one background process, in its own environment (`envs/embed-service`).

```
uv sync --project envs/embed-service           # TensorFlow environment, created once
uv run esgnews embed serve                     # starts the service in the background, returns when it is ready
uv run esgnews embed status | stop
```

It serves `opensearch-project/opensearch-neural-embed-v1` (Keras + TensorFlow with XLA, 2048-d, texts cut at `max_length` = 1024 tokens; about 38 texts/s at 1024 tokens) on the port in `configs/embed.toml`; other stages call it over HTTP through `esgnews.embed.client`. XLA compiles one program per padded length at startup, which takes a few minutes before the service is ready. Its log is `data/run/embed-<port>.log`. The CUDA libraries are on `LD_LIBRARY_PATH`; without them TensorFlow would fall back to the CPU.
