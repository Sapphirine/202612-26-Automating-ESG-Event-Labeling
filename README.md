# ESGnews

> [!IMPORTANT]
> $\color{red}{\textbf{READ THIS FIRST: this repository has two branches, and each holds one half of the project.}}$
>
> | Branch | What it holds | README |
> |---|---|---|
> | `main` (the page you are on) | The research pipeline: data, teacher labeling, student training, threshold, evaluation | this file |
> | `daily` | The daily report system: Airflow pipeline, REST API and web page | the `README.md` on that branch |
>
> $\color{red}{\textbf{To use the daily report, switch branch: open the branch menu on GitHub and choose daily, or run}}$ `git clone -b daily https://github.com/Sapphirine/Automating-ESG-Event-Labeling.git` (an existing clone: `git checkout daily`).
>
> The two branches share no files and are never merged. Each is a complete uv project: run its commands from the root of that branch, after reading its README.

Find ESG events in financial news with a fraction of the cost of running a large language model on everything.

An LLM (the **teacher**) labels a sample of articles. A small encoder (the **student**) learns the teacher's yes/no answer to "does this article carry ESG information". In use the student reads every article, and only what it lets through goes on to the teacher for the detailed labels: which of the 35 MSCI key issues (up to three), whom the article is about (company, industry or general), and whether it is a risk or an opportunity. Two public human-labeled sets, ML-ESG and ESG-FTSE, are never trained on and serve as the external reference.

```
   training    FNSPID news --stage--> embed --> sample --> teacher labels --> split --> student --> threshold
               Alpaca news ----------------------> sample --> teacher labels --> split --> student (continued)

   in use      article --> student --+-- below the threshold: dropped
                                     +-- at or above it:     teacher, detailed labels
```

## Results

The student is ModernBERT-base, trained on the FNSPID sample and continued on the Alpaca sample, read at the threshold 0.7025. Everything below comes from one command, `uv run esgnews eval` ([details](docs/evaluation.md)).

| Measure | Result |
|---|---|
| Agreement of the student with the teacher on unseen articles | AUC 0.970 (FNSPID test) and 0.971 (Alpaca test) |
| ESG events kept | It lets through 177 of the 178 detailed ESG events of the FNSPID test split (99.4%) and sends 21.8% of the articles to the teacher |
| ESG articles found, against human experts (ESG-FTSE, 3,894 articles) | 95.4% (1,123 of 1,177); the teacher's own gate answer finds 96.9% |
| Expert's label named by the teacher (ML-ESG, 300 paragraphs) | Issue (1 of 35) in 53.7% against 4.4% for a random guess; pillar (E, S or G) in 80.3%. With the student in front the figures are the same: it lets through 297 of the 300 paragraphs |
| Share of the corpus sent to the teacher | About 18.9% of the 1.17M distinct texts |
| Running cost saved | Running cost of labeling the corpus in detail, from measured tokens: $1,277 with the teacher alone, $349 with the student first (73% less) |

## Requirements

- Linux; developed in WSL2 on Ubuntu. Python 3.12 and [uv](https://docs.astral.sh/uv/).
- An NVIDIA GPU for the student and for the embedding service (training and the results above used an RTX 4070 SUPER).
- Disk: about 23 GB for the raw FNSPID file, a few GB for everything built from it. The default `[stage] memory_limit` is 28 GB; lower it in `configs/data.toml` on a smaller machine.
- Accounts: a Google Cloud project with Vertex AI and a Cloud Storage bucket (teacher labels), a Hugging Face account that accepted the terms of the gated ML-ESG dataset, and, only for the Alpaca news, an Alpaca account (free plan).

## Installation

```
uv sync                                  # the main environment, with PyTorch (CUDA wheels)
uv sync --project envs/embed-service     # the separate TensorFlow environment of the embedding service
```

Credentials, once:

```
gcloud auth application-default login    # teacher labels; set [gemini] project and [batch] bucket in configs/label.toml to your own
uv run hf auth login                     # ML-ESG (or set HF_TOKEN)
```

For the Alpaca news, put `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` in a file `.env` in the repository root (ignored by git).

## Usage

The whole pipeline, in order. All commands run from the repository root; the data goes to `data/` (ignored by git).

```
# 1. News: download, clean, embed, sample
uv run esgnews data download fnspid_news                     # about 23 GB, resumable
uv run esgnews data stage fnspid_news                        # clean and deduplicate into data/news/
uv run esgnews embed serve                                   # the embedding service, in the background
uv run esgnews data embed                                    # one vector per distinct body (several hours)
uv run esgnews data sample                                   # the articles to label: random by year plus spread over embedding clusters

# 2. The human-labeled reference sets
uv run esgnews data download mlesg1 esgftse
uv run esgnews data gold

# 3. Teacher labels: Vertex AI batch jobs, results within hours
uv run esgnews label batch submit --n 20000                  # detailed labels of the first 20,000 articles of the sample
uv run esgnews label batch submit --task gate --n 40000      # the gate answers the student learns
uv run esgnews label batch submit --source mlesg1            # the reference sets, detailed labels ...
uv run esgnews label batch submit --source esgftse
uv run esgnews label batch submit --source esgftse --task gate   # ... and the gate answers for ESG-FTSE
uv run esgnews label batch status [--source S] [--task T]    # state of a run's jobs
uv run esgnews label batch fetch  [--source S] [--task T]    # when they are done: fetch the results, for every run above

# 4. The student
uv run esgnews data split                                    # train, validation and test; near-duplicates stay together
uv run esgnews train fit                                     # fine-tune on the gate answers
uv run esgnews train check                                   # set the threshold on validation (95% of the ESG events) and read it on the test sets

# 5. Continue on the Alpaca news, the texts of the daily report (optional)
uv run esgnews data download alpaca
uv run esgnews data alpaca
uv run esgnews label batch submit --source alpaca --task gate   # then fetch
uv run esgnews data split --source alpaca                    # needs the embedding service
uv run esgnews train fit --data alpaca --init modernbert-base-2048
uv run esgnews train check --threshold 0.7025                # the threshold of step 4

# 6. Evaluate everything
uv run esgnews eval                                          # prints the tables, writes data/eval/report.json
```

The trained student is the folder `data/models/modernbert-base-2048/` (a `save_pretrained` folder). Steps that would overwrite earlier work ask for `--redo`; `uv run esgnews <module> --help` lists the options.

## Configuration

One TOML file per module in `configs/`, validated by pydantic: an unknown key is an error. The settings are commented in the files.

| File | What it controls |
|---|---|
| `configs/data.toml` | download, cleaning rules, sampling, the split, the Alpaca archive |
| `configs/embed.toml` | the embedding model, its port and batch size |
| `configs/label.toml` | the teacher: project, model, prices, batch jobs, the 35 key issues, the instructions of the two questions |
| `configs/train.toml` | the student: model, length, learning rate, epochs, the recall the threshold must keep |

## Repository layout

```
configs/             one TOML file per module
src/esgnews/data/    download, stage, embeddings, sample, alpaca, split, gold; db.py is the DuckDB setup they share
src/esgnews/embed/   the embedding service: client, server, model, process management
src/esgnews/label/   the teacher: prompt and answer schema, batch jobs, labels
src/esgnews/train/   the student: fine-tuning, predictions, the threshold check
src/esgnews/eval/    the evaluation: scores, labels, measures, report
envs/embed-service/  the separate TensorFlow environment of the embedding service
docs/                one page per module
data/                everything generated, ignored by git: raw, news, embeddings, samples, gold, labels, models, predictions, eval
```

## Documentation

- [Data module](docs/data.md): cleaning, the embedding service, sampling, the near-duplicate-safe split, the Alpaca news, the gold sets
- [Labeling](docs/labeling.md): the teacher, the two questions, batch jobs
- [Training](docs/student.md): the student, runs, the threshold
- [Evaluation](docs/evaluation.md): what `esgnews eval` measures and how it reads the data

## Data sources and licences

| Data | Used for | Source and terms |
|---|---|---|
| FNSPID news | training | Hugging Face `Zihan1004/FNSPID`, pinned revision; the licence wording is inconsistent across sources, verify it |
| Alpaca news | continued training | Alpaca news API, free plan; subject to Alpaca's terms |
| ML-ESG English test set | reference, never trained on | Hugging Face `TheFinAI/en-mlesg`, CC BY-NC-ND 4.0, gated |
| ESG-FTSE corpus | reference, never trained on | Pavlova et al., FinNLP 2024 (paper CC BY-NC 4.0, cite it); repository `mariavpavlova/ESG-FTSE-Corpus`, GPL-3.0 |

The 35 key issues follow the MSCI ESG key issue framework used by the ML-ESG shared tasks. The agreement between rating agencies quoted in the evaluation is from Berg, Kölbel and Rigobon, *Aggregate Confusion: The Divergence of ESG Ratings*, Review of Finance, 2022. Check each licence yourself before redistributing any data.
