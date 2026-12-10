# ESGnews

Automating ESG event labeling from news: an LLM labels a sample, a small encoder is trained on those labels, and open data (ML-ESG, ESG-FTSE) serves as an external reference.
This repository is built stage by stage; see Project status at the end.

All commands run from the repository root, in WSL, through uv (`uv sync` once to create the environment).

## Layout

```
configs/             one TOML file per module (data, embed, label, train), validated by pydantic: an unknown key is an error
src/esgnews/data/    download, stage, embeddings, sample, alpaca, split, gold; db.py is the DuckDB setup they share
src/esgnews/embed/   the embedding service: client, server, model, process management
src/esgnews/label/   the teacher: prompt and answer schema, batch jobs, labels
src/esgnews/train/   the student: fine-tuning, predictions, the threshold check
envs/embed-service/  the separate TensorFlow environment of the embedding service
data/                everything generated, ignored by git: raw, news, embeddings, samples, gold, labels, models, predictions, run, tmp
```

## Data module

```
uv run esgnews data list                       # data sources and their sizes
uv run esgnews data download fnspid_news       # about 23 GB into data/raw/; resumable, verifies SHA-256
uv run esgnews data stage fnspid_news          # clean + deduplicate into data/news/, partitioned by ticker
uv run esgnews data embed                      # embed the distinct bodies into data/embeddings/ (needs the embedding service)
uv run esgnews data sample [--size N]          # draw the articles to label into data/samples/
uv run hf auth login                           # once, with an account that accepted the terms of the gated ML-ESG dataset
uv run esgnews data download mlesg1 esgftse    # the ML-ESG English test set (Hugging Face) and the ESG-FTSE corpus (GitHub, 12 MB) into data/raw/
uv run esgnews data gold [mlesg1|esgftse]      # normalize them into data/gold/<set>.parquet (all whose raw file exists when no set is given)
uv run esgnews data download alpaca            # the Alpaca news archive since [alpaca] start into data/raw/alpaca/, one file per day; needs the keys APCA_API_KEY_ID and APCA_API_SECRET_KEY in the file `.env` in the repository root (ignored by git)
uv run esgnews data alpaca [--size N]          # draw the Alpaca sample into data/samples/alpaca.parquet: the same number of articles from every week
uv run esgnews data split [--source alpaca]    # after labeling: split the labeled articles into train, validation and test, keeping near-duplicates together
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
- Random part (`random_share` of the sample): the quota of a year is proportional to its row count to the power `year_exponent` (0.5), random within a year. Unbiased within a year.
- Coverage part: the embeddings are clustered into 200 clusters and articles are taken round-robin over the clusters, so rare topics are not drowned by ordinary news. No keyword or company-name signal is used.
- In both parts an article is rejected when its ticker already holds `ticker_cap` of the sample, or when its cosine similarity to an article drawn before reaches `dup_cos` (0.95). This keeps out almost identical texts only; recurring templates whose members differ in content (ETF flow notices, option listings) are not limited and keep their share of the corpus.
- The `order` column ranks the articles within each part so that a prefix keeps the design (year proportions, even spread over clusters). The size is set generously and labeling goes in `order`, so the budget decides where to stop, not the sampler.

### Near-duplicates and the train/validation/test split

Near-duplicates stay in the corpus. The corpus is full of twins (rewritten wire stories, republished articles, and recurring templates such as ETF flow notices or option listings): in a random sample of 60,000 distinct bodies, 17% had another body in the sample with cosine similarity of at least 0.95, and 34% at least 0.90. Deleting them from the corpus would not be reliable (by eye, only about half of the high-similarity pairs a rule flagged were real duplicates), and it is not what protects an evaluation. What matters is that no article in validation or test has a near-twin in training, so this is handled when the sample is split.

### What `split` does

Runs after labeling. It reads the articles labeled successfully in a gate run, `data/labels/<name>.jsonl` (`--name`, default `gate-<model name of configs/label.toml>`), because the student learns only the gate label, the sample and the embeddings (not the embedding service), and writes `data/samples/<set>.split.parquet` (`article_id`, `body_id`, `group`, `group_size`, `split`, `part`) and `split.report.json`. An existing split is kept unless `--redo` is given: the split is made once, when labeling is done and before the final student is trained, because articles that move between splits afterwards would leak into the evaluation of a model trained on the old split. Parameters are in `[split]` of `configs/data.toml`.

1. Articles with cosine similarity of at least `group_cos` (0.90) are joined into a group, ignoring ticker and date; the relation is transitive. A group of more than `max_group` articles is training data.
2. The groups are placed one at a time, those with the rarest gate answer first, each into the split whose share of the answers in the group is furthest below its target, so that both answers (`esg` true and false) are spread over train, validation and test in the shares `val_share`, `test_share` and the rest.
3. The audit recomputes the highest similarity between every two splits independently of the groups and stops with an error, writing nothing, if one reaches `group_cos`. The report also gives, for validation and test, the distribution of the similarity to the closest training article.
4. The report lists the articles per gate answer and split. The detailed labels (key issues) are not used for the split; they fall where the groups fall, in the proportions of the gate answer.

This guarantees that no two labeled articles of different splits have a similarity of 0.90 or more. Pairs between 0.85 and 0.90 can still cross splits; a lower `group_cos` leaks less but makes groups larger and leaves fewer articles for evaluation. Because both answers are spread evenly, validation and test have the mix of the labeled articles, which is not the mix of the corpus (the coverage part over-represents rare topics) and is in all three splits; `part` is kept in `split.parquet`, so a figure that depends on the natural mix, such as how often an article without an event is taken for one with an event, can be computed on the articles of the random part only.

### What `alpaca` does

The Alpaca news archive (`data.alpaca.markets/v1beta1/news`, free plan) is a second data set for the student, with the texts it will meet in the daily report: short articles, a median of about 500 characters of `content` with no markup, most of them from `fiscal.ai`. The archive returned nothing before 2026-05 when probed, so `[alpaca] start` is 2026-05-01. `data download alpaca` fetches the days from then until yesterday (UTC) into `data/raw/alpaca/<date>.jsonl` as Alpaca returns them, 50 articles per request, `[alpaca] threads` days at the same time under one limiter that holds all requests to `requests_per_minute` (190; the free plan allows 200); a day that has a file is skipped, so an interrupted run resumes. `data alpaca` keeps one article per distinct text (the article url is not a key: a url can be the page of a company that lists several articles), turns the headline and the content into title and text, takes the New York date of `created_at`, and draws `[alpaca] size` articles with the same number from every ISO week (a week with fewer candidates gives all of them), at random within the week. The result is `data/samples/alpaca.parquet` in the columns of the sample, with `part` `alpaca` and an `order` whose every prefix has the same spread over the weeks, and `alpaca.report.json`. From there it is a data set like the sample: `label batch submit --source alpaca --task gate` (run `gate-<model>-alpaca`), `data split --source alpaca` (the near-duplicate groups need embeddings, which are made at the start of the split by the embedding service) and `train fit --data alpaca`.

### What `gold` does

Turns the ML-ESG English test set and the ESG-FTSE corpus into the gold sets that labeling and evaluation read. The file is gated on Hugging Face (`TheFinAI/en-mlesg`, CC BY-NC-ND 4.0, access after a short form that a person fills in). With an account that has accepted the terms, `uv run hf auth login` once (or set `HF_TOKEN`), then `data download mlesg1` fetches its parquet files into `data/raw/mlesg1/`; the command says what is missing when the login or the access is not there. Then `data gold mlesg1` writes `data/gold/mlesg1.parquet` and `mlesg1.report.json`. The ESG-FTSE corpus (Pavlova et al., FinNLP 2024; 3,913 English news articles about the ten largest FTSE 100 companies, two expert annotators, kappa 0.97 for relevance) is one 12 MB JSON file of the repository `mariavpavlova/ESG-FTSE-Corpus` (GPL-3.0 licence file; the paper is CC BY-NC 4.0; cite the paper): `data download esgftse` fetches it into `data/raw/esgftse/` and `data gold esgftse` writes `data/gold/esgftse.parquet` and `esgftse.report.json`.

- The output has the columns of the sample (`article_id`, `body_id`, `ticker`, `date`, `year`, `title`, `url`, `body`, `part`, `order`) so that labeling reads it like the sample, plus the gold label: `issue`, the gold key issue, for `mlesg1`, and `relevant`, whether the article is ESG-relevant (it names one of the ten companies and has an ESG topic), for `esgftse`, of which only this binary label is kept, not its E, S or G primary label. `ticker`, `date` and `title` are empty and `part` is `gold`: `mlesg1` is paragraphs, and its file joins title and text into one string, which is kept as the body; `esgftse` has the article text alone, without title, date or company name. A row of `esgftse` whose relevance label disagrees with its primary label follows the primary label (the paper's counts match it) and is counted in the report. The text is kept as the file has it, with the title joined to the text by an underscore, the `_x000D_` line-break escapes and some mis-decoded characters. Of the 3,913 articles 19 are exact duplicate texts and are dropped, which leaves 3,894: 1,177 relevant, 2,717 irrelevant.
- The report counts the duplicates dropped and those with another label. A label that is not a key issue of `configs/label.toml` stops the run with the unknown names, so a mapping is never guessed. The report lists the issues present and the issues missing from the set.
- The gold set is never added to `data/samples/`, never split and never trained on. Only the English test set (300 paragraphs, key issue only) is openly available; the impact-type labels of ML-ESG-2 for English are given on request to the organizers and are not part of this set.

### Testing on a sample

`stage` takes `--input` (a CSV file or glob) and `--output`, so rule changes can be tried on a small sample without touching `data/news`.

## Embedding service

```
uv sync --project envs/embed-service           # TensorFlow environment, created once
uv run esgnews embed serve                     # starts the service in the background, returns when it is ready
uv run esgnews embed status | stop
```

One process serves `opensearch-project/opensearch-neural-embed-v1` (Keras + TensorFlow with XLA, 2048-d, texts cut at `max_length` = 1024 tokens) on the port in `configs/embed.toml`; other stages call it over HTTP through `esgnews.embed.client`. XLA compiles one program per padded length at startup, which takes a few minutes before the service is ready. Its log is `data/run/embed-<port>.log`. It runs in its own environment (`envs/embed-service`) with the CUDA libraries on `LD_LIBRARY_PATH`; without them TensorFlow would fall back to the CPU.

## Labeling

```
uv run esgnews label batch submit --n 20000 --dry-run  # estimated tokens and cost of each chunk; uploads and submits nothing
uv run esgnews label batch submit --n 20000            # one batch job per chunk of `[batch] chunk` articles, for the first 20,000 articles of the sample order; a later --n 40000 submits only the chunks that have no job yet
uv run esgnews label batch submit --n 20000 --redo     # replace a run made with another prompt, schema or settings: cancels its unfinished jobs, deletes its files and labels
uv run esgnews label batch submit --source mlesg1      # a whole gold set (also esgftse); the last chunk of a source may be smaller
uv run esgnews label batch submit --task gate --n 20000  # the gate question (is there ESG information at all) instead of the detailed labels; status, cancel and fetch take the same --task
uv run esgnews label batch status [--source S] [--task T]   # state of the jobs of a run (the run is found by its source and task, or by --name)
uv run esgnews label batch cancel [--source S] [--task T]   # cancel the unfinished jobs of a run (its files and labels stay)
uv run esgnews label batch fetch  [--source S] [--task T]   # append the results of the finished jobs to data/labels/<name>.jsonl
uv run esgnews label status [--name RUN]               # labels per run and category (all runs when no name is given)
```

The teacher is Gemini on Vertex AI, used through batch inference: half the price of live calls and no rate limit, with the results back within hours. The first N articles in the order of the sample's `order` column (both parts side by side, so any N keeps the design) are cut into chunks of `[batch] chunk` articles, and each chunk is one batch job: its requests go to a JSON Lines file in the Cloud Storage bucket of `configs/label.toml`, and the job writes its results next to it. A chunk that has a job is not submitted again (the jobs of a run are listed in `data/labels/<name>.batches.json`), because creating a job twice makes two jobs and pays for both. `fetch` turns the results into one line per article of `data/labels/<name>.jsonl`: the answer, the raw text, the token counts and any error; it reads only the latest output folder of a job, so the output of an earlier job at the same path is never taken for it. Billing goes to the Google Cloud project in `configs/label.toml`; sign in once with `gcloud auth application-default login`. The article text is sent whole unless `chars` is set. The article is sent without its ticker or any company label, and the answer is three labels, following the MSCI ESG key issue framework of the ML-ESG shared tasks (the evaluation set): `issues`, the key issues the article is about, one to `max_issues` (3) of the 35 key issues of the environmental, social and governance pillars, the most relevant first (events often touch several issues, and the ML-ESG gold set has one per paragraph, so a match with any listed issue is read next to the match of the first), or `["none"]` alone when the article has nothing to do with ESG; the `scope`, whom the article is about (`company`, `industry`, or `general` for a government, a regulator or the whole market); and the `impact_type` for that party, `opportunity`, `risk` or `cannot_distinguish` (no clear direction) from the ESG point of view. `scope` and `impact_type` are `none` exactly when `issues` is `["none"]`. Finding the companies an article is about is a separate task. The label schema, the instruction and the settings are all in `configs/label.toml`; the schema there is provisional. After the prompt, schema or settings change, `submit` and `fetch` refuse to continue a run made before the change (the registry keeps a fingerprint of the request), so old and new labels never mix; `submit --redo` replaces the run.

`--task` picks the question. `detail` (default) is the three labels above. `gate` is one yes/no answer, `esg`, from the instruction of `[gate]` in `configs/label.toml`: true when the article reports or discusses an ESG matter related to one of the key issues, even when ESG is not its main topic or the link is indirect, and true when in doubt. It is worded to let in what the detailed labeling would examine, because the student that learns it is the first step of the cascade and an article it rejects is lost. A gate run is named `gate-<model>` (with `-<source>` for any source but the sample) and its labels hold `esg` instead of the three labels.

`--source` picks what is labeled: `sample` (default), `alpaca` (the Alpaca sample) or a gold set of `data/gold/` (`mlesg1`, `esgftse`). The run name defaults to the model name, and to the model name followed by `-<source>` for every other source, so the labels of the Alpaca sample and of a gold set never mix with those of the sample; `status` and `fetch` take the same `--source` (or `--name`) to find the run. Without `--n` the whole source is labeled, and then its last chunk may be smaller than `[batch] chunk`. `chunk` is one setting for every source; a changed chunk makes a run a different one, so `submit` needs `--redo` for a run made with the old value. A gold paragraph or article is sent as its text alone, without date and title, as the instruction allows, and the teacher and the student have to see a gold set in the same form.

A labeled gold set is read against its gold label. `mlesg1` is read against `issue`: the first issue the teacher lists, and whether any listed issue matches. `esgftse` is read against `relevant`, and the teacher says relevant when `issues` is not `["none"]` and `scope` is `company` (the strict reading: ESG-FTSE counts an article only when it names a company and has an ESG topic), or, in the wider reading, whenever `issues` is not `["none"]`; a gate run is read directly, `esg` against `relevant`. ESG-FTSE is 30% relevant because its ten companies were chosen for their ESG news, against 3% to 5% in the labeled sample, so the recall found on it can be compared with the sample's, its precision cannot. The scoring is not implemented in the repository yet.

## Student

The student is an encoder with a linear head, fine-tuned end to end on the local GPU to answer the gate question (does the article carry ESG information); it is not served. It trains on the `train` split of `data/samples/<set>.split.parquet` with the teacher's gate answers as labels, and the epoch with the best average precision on `val` is kept. Settings are in `configs/train.toml`; the extra dependencies (PyTorch with CUDA, `transformers`) are the `train` group of `pyproject.toml`, installed by `uv sync`.

```
uv run esgnews train fit [--data alpaca] [--init RUN] [--name N] [--limit N] [--redo]   # train on the sample, or on the Alpaca sample; data/models/<name>/ gets the best epoch and fit.json (settings, loss and average precision per epoch); an existing run is not replaced without --redo; --limit is a trial run
uv run esgnews train predict --source val       # scores of a split (train, val, test) or a gold set (esgftse, mlesg1): data/predictions/<name>-<source>.parquet
uv run esgnews train check [--threshold T]      # the threshold on val (or the given one), then val, test and ESG-FTSE read at it; written to data/models/<name>/check.json
```

The run is named after the model and `max_length` (`modernbert-base-2048`, and `modernbert-base-2048-alpaca` when trained on the Alpaca sample with `--data alpaca`); `--init RUN` starts from the weights of a saved run instead of the pretrained encoder (for example `--data alpaca --init modernbert-base-2048` continues the student of the sample on the Alpaca sample; the result replaces `modernbert-base-2048` unless another `--name` is given), and `fit.json` records the data set and the run it started from, and `predict` and `check` read it from the run, so they need only `--name`. For the Alpaca sample `check` takes the events from the detailed run `<model>-alpaca` (`label batch submit --source alpaca`). The student reads the title and the text without the date, cut at the end to `max_length` tokens (the sample's articles have a median of about 900 tokens, and 43% are longer than 1,024). `dropout` (0.1) is applied to the embeddings, the attention, the feed-forward layers and the head while training; it is off when predicting. Attention runs on the FlashAttention 2 kernel (`attention` in `configs/train.toml`; the compiled kernel is fetched once from the Hugging Face kernels hub, nothing is built; `sdpa` is the PyTorch fallback), about 1.3x faster than `sdpa` at 2,048 tokens on the RTX 4070 SUPER. Training and prediction show progress bars. A step takes `batch` articles, split into forward passes of at most `micro_tokens` padded tokens. `check` sets the threshold on `val` only: the highest score that still lets through `target_recall` (95%) of the articles the teacher's detailed labels report an ESG event for; `test` and ESG-FTSE are read at that threshold afterwards. Only the first 20,000 articles of the sample have detailed labels, so a split holds only about 170 events and the recall comes with its 95% interval. `--threshold T` reads the splits at a given value instead and needs no detailed labels, so the figures of events are left out; the Alpaca sample has none, and the student continued on it keeps the threshold of the student of the sample, 0.7025 (`check --threshold 0.7025`). Scores are predictions of a model: `fit` deletes those of an earlier model of the same name.

## Evaluation

Evaluation is done outside this repository, by a teammate, from the files it produces: the labels of `data/labels/` (`article_id`, then `issues`, `scope`, `impact_type`, or `esg` for a gate run), `data/gold/` and `data/samples/<set>.split.parquet`. The repository has no scoring code; the figures below were computed with throwaway scripts.

## Project status

| Stage | State |
|---|---|
| Data: download, stage | Done. FNSPID news (23 GB CSV) staged to `data/news/`: 2,450,490 rows, 4,675 tickers, 2009-04-08 to 2023-12-31, about 2.7 GB. |
| Embedding service | Done. Matches the model card's similarities within 0.0017; about 38 texts/s at 1024 tokens. |
| Embeddings of the bodies | Done. 1,174,124 distinct bodies in 144 shards, about 4.3 GB. |
| Sampling | Done (`data sample`): 199,981 articles, 99,981 random and 100,000 by embedding cluster; labeling stops wherever the budget ends. |
| Group split and leakage audit | Done (`data split`, stratified by the gate answer, near-duplicates in one split, audited). The sample of 39,991 gate labels: train 23,995, validation 7,998, test 7,998, with 4,907, 1,635 and 1,635 articles that carry ESG information. The Alpaca sample: train 12,000, validation 4,000, test 4,000. |
| Labeling | Done as a module (`label batch` submit, status, cancel, fetch; `label status`; Gemini batch jobs on Vertex AI). The teacher is Gemini 3.8 Flash. The first 20,000 articles of the sample were labeled on 2026-12-06: 19,997 answers, none failed, about $22 at the batch price. 846 of them (4.2%) report an ESG matter: 3.2% in the random part, 5.3% in the coverage part; by scope 679 company, 145 industry, 22 general. The gate question (`--task gate`) was run on the same 20,000: 4,085 (20.4%) carry ESG information (17.9% of the random part, 22.9% of the coverage part) and 845 of the 846 detailed events are among them; about $17.5. The label schema in `configs/label.toml` (issues, scope, impact type) is still provisional. |
| Training, inference | Done (`train fit`, `predict`, `check`; ModernBERT-base on the local GPU, gate label). On the sample the threshold 0.7025 (set on validation for 95% of the detailed events) let through 18.1% of the test articles and found 174 of its 178 events (97.8%). The student was then continued on the Alpaca sample (`train fit --data alpaca --init`): validation average precision 0.9393, test 0.9386, at the same threshold 25.2% of the test articles let through and 80.5% of those with ESG information found (the student of the sample, before it, found 80.1% and let through 28.2% of the whole Alpaca sample). The cascade: the teacher labels in detail (issues, scope, impact type) the articles the student lets through; that last step is not written. |
| Alpaca sample | Done: 20,000 articles of 299,432 candidates (2026-05-01 to 2026-12-08, one source, `fiscal.ai`), the same number from every ISO week, median 114 tokens. Gate labels: 5,565 (27.8%) carry ESG information; no detailed labels. |
| Evaluation | With a teammate, outside the repository. |
| ESG-FTSE gold set | `data download esgftse` and `data gold esgftse` are written and run; binary relevance only (3,894 articles after the duplicates). Labeled with both questions (about $3 each). The gate question finds 1,140 of the 1,177 relevant articles (recall 96.9%, precision 42.5%, 2,684 of 3,894 let through); the detailed labels read as `issues` not `none` find 88.1% (precision 52.1%). The scoring is a throwaway script. |
| ML-ESG gold set | Done: `data download mlesg1` and `data gold mlesg1` (gated on Hugging Face; English test set only, 300 paragraphs, 33 of the 35 key issues, key issue labels only, CC BY-NC-ND 4.0). English impact-type labels (ML-ESG-2) are available on request to the organizers only. |

Decisions that shape the later stages:

- Duplicates are removed only when exact (within a ticker, in `stage`). The same story under several tickers stays as one row per ticker, so the split has to work on `body_id`, not on article rows.
- Which companies an article is about is a task of its own (a student model for company extraction); the teacher labels the article, not its companies, with MSCI key issues, a scope (company, industry or general) and an impact type, so that the open ML-ESG data can serve as an external reference.
- Training samples are chosen without heuristic company-name or keyword signals: the random part is stratified by year (2023 holds 38% of the rows), the coverage part is spread over embedding clusters, and both have a cap per ticker; recurring templates are not capped, only almost identical texts are. The labeling order follows the `order` column of the sample.
- The teacher is Gemini 3.8 Flash through Vertex AI batch inference (`label`). Gemini 4 Hydrogen was tried first and dropped: its batch job of 100 articles left 5 requests without an answer. The teacher is checked on the gold sets (`label batch submit --source mlesg1` or `esgftse`).
