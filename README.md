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
uv run hf auth login                           # once, with an account that accepted the terms of the gated ML-ESG dataset
uv run esgnews data download mlesg1            # the ML-ESG English test set into data/raw/mlesg1/
uv run esgnews data gold                       # normalize it into data/gold/mlesg1.parquet
uv run esgnews data split                      # after labeling: split the labeled articles into train, validation and test, keeping near-duplicates together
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

Runs after labeling. It reads the articles labeled successfully in `data/labels/<name>.jsonl` (`--name`, default the model name of `configs/label.toml`), the sample and the embeddings (not the embedding service), and writes `data/samples/split.parquet` (`article_id`, `body_id`, `group`, `group_size`, `split`, `part`) and `split.report.json`. An existing split is kept unless `--redo` is given: the split is made once, when labeling is done and before the final student is trained, because articles that move between splits afterwards would leak into the evaluation of a model trained on the old split. Parameters are in `[split]` of `configs/data.toml`.

1. Articles with cosine similarity of at least `group_cos` (0.90) are joined into a group, ignoring ticker and date; the relation is transitive. A group of more than `max_group` articles is training data.
2. The groups are placed one at a time, those with the rarest key issues first, each into the split whose share of the issues in the group is furthest below its target, so that every issue, down to the rarest, is spread over train, validation and test in the shares `val_share`, `test_share` and the rest. The issue is the one the teacher gave; `none` (no ESG event) counts as an issue of its own.
3. The audit recomputes the highest similarity between every two splits independently of the groups and stops with an error, writing nothing, if one reaches `group_cos`. The report also gives, for validation and test, the distribution of the similarity to the closest training article.
4. The report lists the articles per issue and split, and names the issues with too few articles to reach both validation and test.

This guarantees that no two labeled articles of different splits have a similarity of 0.90 or more. Pairs between 0.85 and 0.90 can still cross splits; a lower `group_cos` leaks less but makes groups larger and leaves fewer articles for evaluation. Because every issue is spread evenly, validation and test have the mix of the labeled articles, which is not the mix of the corpus (the coverage part over-represents rare topics) and is in all three splits; `part` is kept in `split.parquet`, so a figure that depends on the natural mix, such as how often an article without an event is taken for one with an event, can be computed on the articles of the random part only.

### What `gold` does

Turns the ML-ESG English test set into the gold set that labeling and evaluation read. The file is gated on Hugging Face (`TheFinAI/en-mlesg`, CC BY-NC-ND 4.0, access after a short form that a person fills in). With an account that has accepted the terms, `uv run hf auth login` once (or set `HF_TOKEN`), then `data download mlesg1` fetches its parquet files into `data/raw/mlesg1/`; the command says what is missing when the login or the access is not there. Then `data gold` writes `data/gold/mlesg1.parquet` and `mlesg1.report.json`.

- The output has the columns of the sample (`article_id`, `body_id`, `ticker`, `date`, `year`, `title`, `url`, `body`, `part`, `order`) so that labeling reads it like the sample, plus `issue`, the gold key issue. `ticker`, `date` and `title` are empty and `part` is `gold`: the set is paragraphs, and the file joins title and text into one string, which is kept as the body.
- Exact duplicate texts are dropped (the report counts them and those with another label). A label that is not a key issue of `configs/label.toml` stops the run with the unknown names, so a mapping is never guessed. The report lists the issues present and the issues missing from the set.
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

## LLM service

A local model server that labeling does not use any more (the teacher is Gemini, see Labeling).
```
uv run esgnews llm install                     # llama.cpp (CUDA build) and the GGUF model into data/llm/, about 18 GB, multi-connection, resumable, checksums verified
uv run esgnews embed stop                      # the embedding service holds GPU memory; the LLM service refuses to start next to it
uv run esgnews llm serve                       # starts the service in the background, returns when the model is loaded
uv run esgnews llm status | stop
uv run esgnews llm bench [--n N]               # throughput on articles of the sample: with and without the prompt cache, one request or all slots at once
```

One process serves `ggml-org/Inkling-2-Mini-GGUF` (IQ4_NL, 17.6 GB: a looped mixture-of-experts model, 4-bit experts in layers 0-19, everything else 8-bit) through llama.cpp's `llama-server`, an OpenAI-compatible HTTP API, on the port in `configs/llm.toml`; other stages call it through `esgnews.llm.client` (`chat`, `chat_raw`). The file is larger than the 12 GB of GPU memory, so the expert weights of layers 0-5 and 18-23 stay in system memory and everything else, with the key/value cache, is on the GPU. The looped layers 6-17 keep their experts on the GPU because of a known llama.cpp bug (issue 32710); to free GPU memory lower `context`, `parallel` or `ubatch` in `[server]`. The embedding and the LLM service do not run at the same time: both need the GPU. The service is not built on Keras or XLA: the model is far larger than GPU and system memory allow there, and llama.cpp runs its own CUDA kernels. Its log is `data/run/llm-<port>.log`.

## Labeling

```
uv run esgnews label batch submit --n 20000 --dry-run  # estimated tokens and cost of each chunk; uploads and submits nothing
uv run esgnews label batch submit --n 20000            # one batch job per chunk of 1,000 articles, for the first 20,000 articles of the sample order
uv run esgnews label batch submit --n 20000 --redo     # replace a run made with another prompt, schema or settings: cancels its unfinished jobs, deletes its files and labels
uv run esgnews label batch submit --source mlesg1 --name gemini-4-hydrogen-mlesg1  # the whole gold set, one job; the last chunk of a source may be smaller
uv run esgnews label batch status                      # state of the jobs
uv run esgnews label batch fetch                       # append the results of the finished jobs to data/labels/<name>.jsonl
uv run esgnews label status                            # labels per run and category
python3 scripts/validate_prompt.py [CASES]               # try the prompt live on a few made-up articles, streamed; one file, standard library only, settings and prompt copied into it
```

The teacher is Gemini on Vertex AI, used through batch inference: half the price of live calls and no rate limit, with the results back within hours. The first N articles in the order of the sample's `order` column (both parts side by side, so any N keeps the design) are cut into chunks of `[batch] chunk` articles, and each chunk is one batch job: its requests go to a JSON Lines file in the Cloud Storage bucket of `configs/label.toml`, and the job writes its results next to it. A chunk that has a job is not submitted again (the jobs of a run are listed in `data/labels/<name>.batches.json`), because creating a job twice makes two jobs and pays for both. `fetch` turns the results into one line per article of `data/labels/<name>.jsonl`: the answer, the raw text, the token counts and any error. Billing goes to the Google Cloud project in `configs/label.toml`; sign in once with `gcloud auth application-default login`. The article text is sent whole unless `chars` is set. The article is sent without its ticker or any company label, and the answer is two labels for the article's main event, following the MSCI ESG key issue framework of the ML-ESG shared tasks (the evaluation set): the `issue`, one of the 35 key issues of the environmental, social and governance pillars, or `none` when the article reports no ESG event, and the `impact_type`, `opportunity`, `risk` or `cannot_distinguish` from the ESG point of view (`none` with no event). Finding the companies an article is about is a separate task. `scripts/validate_prompt.py` is a stand-alone check of the prompt: it holds a copy of the instruction, the schema and the settings, so a change to the prompt can be tried there before it is copied into `configs/label.toml` (and the copy refreshed after the config changes). The label schema, the instruction and the settings are all in `configs/label.toml`; the schema there is provisional. After the prompt, schema or settings change, `submit` and `fetch` refuse to continue a run made before the change (the registry keeps a fingerprint of the request), so old and new labels never mix; `submit --redo` replaces the run.

`--source` picks what is labeled: `sample` (default) or a gold set of `data/gold/` (`mlesg1`). The run name defaults to the model name, and to the model name followed by `-<source>` for a gold set, so the labels of the gold set never mix with those of the sample; `status` and `fetch` take the same `--source` (or `--name`) to find the run. Without `--n` the whole source is labeled, and then its last chunk may be smaller than `[batch] chunk`. `chunk` is one setting for every source: with the test value of 20 the 300 paragraphs of `mlesg1` become 15 jobs, so set it to 300 or more before labeling a gold set in one job (and back to 1,000 for the sample; a changed chunk makes a run a different one, so `submit` needs `--redo` for a run made with the old value). A gold paragraph is sent as its text alone: the instruction says the article has a date and a title, which the gold set lacks, and the teacher and the student have to see the gold set in the same form.

## Evaluation

Three layers, each comparing predictions with a reference in the same file format (`article_id`, `issue`, `impact_type`): the student against the teacher on the test split, the teacher against ML-ESG, and the student against ML-ESG. The design is a separate document, not part of the repository; nothing of it is implemented yet.

## Project status

| Stage | State |
|---|---|
| Data: download, stage | Done. FNSPID news (23 GB CSV) staged to `data/news/`: 2,450,490 rows, 4,675 tickers, 2009-04-08 to 2023-12-31, about 2.7 GB. |
| Embedding service | Done. Matches the model card's similarities within 0.0017; about 38 texts/s at 1024 tokens. |
| Embeddings of the bodies | Done. 1,174,124 distinct bodies in 144 shards, about 4.3 GB. |
| Sampling | Done (`data sample`): 199,981 articles, 99,981 random and 100,000 by embedding cluster; labeling stops wherever the budget ends. |
| Group split and leakage audit | Rewritten to run after labeling (`data split`, stratified by key issue); not run yet, it needs labels. The split made earlier, before labeling, is obsolete. |
| LLM service | Not used by labeling any more. It ran Inkling 2 Mini on the 12 GB GPU. The service log shows about 280 to 380 tokens/s reading a prompt and about 18 tokens/s writing an answer, with 2 slots; the full `llm bench` result is not recorded here yet. |
| Labeling | The module exists (`label batch submit|status|fetch`, `label status`; Gemini batch jobs on Vertex AI) and has not labeled the sample yet. The prompt was tried live on 8 invented articles (`scripts/validate_prompt.py`): 7/8 matched with Gemini 4 Hydrogen and 8/8 with Gemini 3.8 Flash, too few and too easy to choose a teacher. `fetch` has not been run on real batch results, so the format of the label file may still change; the label schema in `configs/label.toml` is provisional, and the choice of teacher is open. |
| Training, inference | Not started. |
| Evaluation | Designed, not implemented. |
| ML-ESG gold set | `data download mlesg1` and `data gold` are written; `data gold` is tested on synthetic data, the real download has not been run (gated on Hugging Face; English test set only, key issue labels only, CC BY-NC-ND 4.0). English impact-type labels (ML-ESG-2) are available on request to the organizers only. |

Decisions that shape the later stages:

- Duplicates are removed only when exact (within a ticker, in `stage`). The same story under several tickers stays as one row per ticker, so the split has to work on `body_id`, not on article rows.
- Which companies an article is about is a task of its own (a student model for company extraction); the teacher labels the article, not its companies, with an MSCI key issue and an impact type, the labels of ML-ESG, so that the open ML-ESG data can serve as the gold standard.
- Training samples are chosen without heuristic company-name or keyword signals: the random part is stratified by year (2023 holds 38% of the rows), the coverage part is spread over embedding clusters, and both have a cap per ticker; recurring templates are not capped, only almost identical texts are. The labeling order follows the `order` column of the sample.
- The teacher is a Gemini model through Vertex AI batch inference (`label`); Gemini 4 Hydrogen and Gemini 3.8 Flash are the candidates, and the choice is open. Every candidate has to be compared on the ML-ESG gold standard and on a human-labeled set of the sample before it labels the training data. The local Inkling 2 Mini service (`llm`) is no longer used by `label`.
