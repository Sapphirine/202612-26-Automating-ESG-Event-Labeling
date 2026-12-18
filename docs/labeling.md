# Labeling: the teacher

The teacher is Gemini on Vertex AI, used through batch inference: half the price of live calls and no rate limit, with the results back within hours. Settings are in `configs/label.toml`.

## Commands

```
uv run esgnews label batch submit --n 20000 --dry-run     # estimated tokens and cost of each chunk; uploads and submits nothing
uv run esgnews label batch submit --n 20000               # one batch job per chunk of `[batch] chunk` articles, for the first 20,000 articles of the sample order; a later --n 40000 submits only the chunks that have no job yet
uv run esgnews label batch submit --n 20000 --redo        # replace a run made with another prompt, schema or settings: cancels its unfinished jobs, deletes its files and labels
uv run esgnews label batch submit --source mlesg1         # a whole gold set (also esgftse); the last chunk of a source may be smaller
uv run esgnews label batch submit --task gate --n 20000   # the gate question (is there ESG information at all) instead of the detailed labels; status, cancel and fetch take the same --task
uv run esgnews label batch status [--source S] [--task T] # state of the jobs of a run (the run is found by its source and task, or by --name)
uv run esgnews label batch cancel [--source S] [--task T] # cancel the unfinished jobs of a run (its files and labels stay)
uv run esgnews label batch fetch  [--source S] [--task T] # append the results of the finished jobs to data/labels/<name>.jsonl
uv run esgnews label status [--name RUN]                  # labels per run and category (all runs when no name is given)
```

Billing goes to the Google Cloud project in `[gemini] project` of `configs/label.toml` (set it to your own); sign in once with `gcloud auth application-default login`.

## How a batch run works

- The first N articles in the order of the sample's `order` column (both parts side by side, so any N keeps the design) are cut into chunks of `[batch] chunk` articles. Each chunk is one batch job: its requests go to a JSON Lines file in the Cloud Storage bucket of `[batch] bucket`, and the job writes its results next to it.
- A chunk that has a job is not submitted again (the jobs of a run are listed in `data/labels/<name>.batches.json`), because creating a job twice makes two jobs and pays for both.
- `fetch` turns the results into one line per article of `data/labels/<name>.jsonl`: the answer, the raw text, the token counts and any error. It reads only the latest output folder of a job, so the output of an earlier job at the same path is never taken for it.
- After the prompt, schema or settings change, `submit` and `fetch` refuse to continue a run made before the change (the registry keeps a fingerprint of the request), so old and new labels never mix; `submit --redo` replaces the run. `chunk` is one setting for every source: a changed chunk makes a run a different one.
- The article text is sent whole unless `chars` is set. The article is sent without its ticker or any company label. A gold paragraph or article is sent as its text alone, without date and title, as the instruction allows, so that the teacher and the student see a gold set in the same form.

## The two questions

`--task` picks the question.

**`detail`** (default): three labels, following the MSCI ESG key issue framework of the ML-ESG shared tasks (the evaluation set).

- `issues`: the key issues the article is about, one to `max_issues` (3) of the 35 key issues of the environmental, social and governance pillars, the most relevant first, or `["none"]` alone when the article has nothing to do with ESG. Events often touch several issues and the ML-ESG gold set has one per paragraph, so a match with any listed issue is read next to the match of the first.
- `scope`: whom the article is about: `company`, `industry`, or `general` (a government, a regulator or the whole market).
- `impact_type`: the impact on that party from the ESG point of view: `opportunity`, `risk` or `cannot_distinguish` (no clear direction).
- `scope` and `impact_type` are `none` exactly when `issues` is `["none"]`. Finding the companies an article is about is a separate task, outside the teacher's labels.

**`gate`**: one yes/no answer, `esg`, from the instruction of `[gate]`: true when the article reports or discusses an ESG matter related to one of the key issues, even when ESG is not its main topic or the link is indirect, and true when in doubt. It is worded to let in what the detailed labeling would examine, because the student that learns it is the first step of the cascade and an article it rejects is lost.

The label schema, the instruction and the settings are all in `configs/label.toml`; the schema there is provisional.

## Sources and run names

`--source` picks what is labeled: `sample` (default), `alpaca` (the Alpaca sample) or a gold set of `data/gold/` (`mlesg1`, `esgftse`). The run name defaults to the model name, with `gate-` before it for the gate question and `-<source>` after it for every source but the sample (`gemini-3.8-flash`, `gate-gemini-3.8-flash-alpaca`, `gemini-3.8-flash-mlesg1`), so the labels of the Alpaca sample and of a gold set never mix with those of the sample. `status` and `fetch` take the same `--source` (or `--name`) to find the run. Without `--n` the whole source is labeled, and then its last chunk may be smaller than `[batch] chunk`.

## Design decisions

- The teacher is Gemini 3.8 Flash through Vertex AI batch inference. Gemini 4 Hydrogen was tried first and dropped: its batch job of 100 articles left 5 requests without an answer. The teacher is checked on the gold sets (`label batch submit --source mlesg1` or `esgftse`), see [evaluation](evaluation.md).
- The teacher labels the article, not its companies: MSCI key issues, a scope and an impact type, so that the open ML-ESG data can serve as an external reference. Which companies an article is about is a task of its own.
