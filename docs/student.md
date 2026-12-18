# Training: the student

The student is an encoder with a linear head (ModernBERT-base), fine-tuned end to end on the local GPU to answer the gate question: does the article carry ESG information. It is not served. It trains on the `train` split of `data/samples/<set>.split.parquet` with the teacher's gate answers as labels, and the epoch with the best average precision on `val` is kept. Settings are in `configs/train.toml`; the extra dependencies (PyTorch with CUDA, `transformers`) are the `train` group of `pyproject.toml`, installed by `uv sync`.

## Commands

```
uv run esgnews train fit [--data alpaca] [--init RUN] [--name N] [--limit N] [--redo]   # train on the sample, or on the Alpaca sample; data/models/<name>/ gets the best epoch and fit.json (settings, loss and average precision per epoch); an existing run is not replaced without --redo; --limit is a trial run
uv run esgnews train predict --source val       # scores of a split (train, val, test) or a gold set (esgftse, mlesg1): data/predictions/<name>-<source>.parquet
uv run esgnews train check [--threshold T]      # the threshold on val (or the given one), then val, test and ESG-FTSE read at it; written to data/models/<name>/check.json
```

## Runs

- A run is named after the model and `max_length`: `modernbert-base-2048`, and `modernbert-base-2048-alpaca` when trained on the Alpaca sample with `--data alpaca`.
- `--init RUN` starts from the weights of a saved run instead of the pretrained encoder. For example `--data alpaca --init modernbert-base-2048` continues the student of the sample on the Alpaca sample; the result replaces `modernbert-base-2048` unless another `--name` is given.
- `fit.json` records the data set and the run it started from; `predict` and `check` read it from the run, so they need only `--name`.
- Scores are predictions of a model: `fit` deletes those of an earlier model of the same name.

## What the student reads and how it trains

- The title and the text, without the date, cut at the end to `max_length` tokens (the sample's articles have a median of about 900 tokens, and 43% are longer than 1,024).
- `dropout` (0.1) is applied to the embeddings, the attention, the feed-forward layers and the head while training; it is off when predicting.
- Attention runs on the FlashAttention 2 kernel (`attention` in `configs/train.toml`; the compiled kernel is fetched once from the Hugging Face kernels hub, nothing is built; `sdpa` is the PyTorch fallback), about 1.3x faster than `sdpa` at 2,048 tokens on an RTX 4070 SUPER.
- A step takes `batch` articles, split into forward passes of at most `micro_tokens` padded tokens (lower it if the GPU runs out of memory). Training and prediction show progress bars.

## The threshold

`check` sets the threshold on `val` only: the highest score that still lets through `target_recall` (95%) of the articles the teacher's detailed labels report an ESG event for. `test` and ESG-FTSE are read at that threshold afterwards. Only the first 20,000 articles of the sample have detailed labels, so a split holds only about 170 events, and the recall comes with its 95% interval.

`--threshold T` reads the splits at a given value instead and needs no detailed labels, so the figures of events are left out. The Alpaca sample has no detailed labels, and the student continued on it keeps the threshold of the student of the sample: `check --threshold 0.7025`. For the Alpaca sample `check` takes the events from the detailed run `<model>-alpaca` when there is one (`label batch submit --source alpaca`).

How the student and the cascade are judged is in [evaluation](evaluation.md).
