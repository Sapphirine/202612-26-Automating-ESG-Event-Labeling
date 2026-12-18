import argparse
from pathlib import Path


def _add_data(sub: argparse._SubParsersAction) -> None:
    from .data.config import CFG
    from .data.registry import GOLD_SETS, SAMPLE_SETS, SOURCES

    d = sub.add_parser("data", help="data module").add_subparsers(dest="action", required=True)
    d.add_parser("list", help="list data sources")
    s = d.add_parser("download", help="download a source into data/raw/ (resumable)")
    s.add_argument("names", nargs="+", choices=[*SOURCES, *GOLD_SETS, "alpaca"], metavar="source", help="data source name: " + ", ".join([*SOURCES, *GOLD_SETS, "alpaca"]) + " (mlesg1: the gated ML-ESG test set, sign in to Hugging Face first; esgftse: the ESG-FTSE corpus; alpaca: the Alpaca news archive, one file per day, needs the keys in the file .env in the repository root)")
    s.add_argument("--conns", type=int, default=CFG.download.conns, help="concurrent connections per file")
    s = d.add_parser("stage", help="clean and deduplicate a news source into data/news/, partitioned by ticker")
    s.add_argument("name", choices=SOURCES, metavar="source", help="data source name: " + ", ".join(SOURCES))
    s.add_argument("--input", help="CSV file or glob to read instead of the downloaded raw file (for testing on a sample)")
    s.add_argument("--output", type=Path, help="output directory instead of data/news (for testing on a sample)")
    s.add_argument("--redo", action="store_true", help="delete an existing output and rebuild it")
    s = d.add_parser("embed", help="embed the distinct article bodies of data/news/ into data/embeddings/ (needs the embedding service)")
    s.add_argument("--redo", action="store_true", help="delete the embeddings and rebuild them")
    s = d.add_parser("sample", help="draw the articles to label into data/samples/ (needs data/news and data/embeddings)")
    s.add_argument("--size", type=int, help="articles in the sample (default: [sample] size)")
    s.add_argument("--random-share", type=float, help="share drawn at random by year, the rest by embedding cluster (default: [sample] random_share)")
    s.add_argument("--redo", action="store_true", help="draw again over an existing sample")
    s = d.add_parser("alpaca", help="draw the Alpaca sample into data/samples/ from the downloaded Alpaca news: one article per distinct text, the same number from every week")
    s.add_argument("--size", type=int, help="articles in the Alpaca sample (default: [alpaca] size)")
    s.add_argument("--redo", action="store_true", help="draw again over an existing Alpaca sample")
    s = d.add_parser("gold", help="normalize a raw gold set of data/raw/ (the ML-ESG English test set or the ESG-FTSE corpus) into data/gold/<set>.parquet, the gold set that labeling and evaluation read")
    s.add_argument("name", nargs="?", choices=GOLD_SETS, help="gold set (default: every one whose raw file exists)")
    s.add_argument("--redo", action="store_true", help="make the gold set again over an existing one")
    s = d.add_parser("split", help="after labeling: split the articles with a gate label into train, validation and test in data/samples/ (near-duplicates stay together, both gate answers in all three)")
    s.add_argument("--source", choices=SAMPLE_SETS, default="sample", help="the data set to split: the sample, or the Alpaca sample (the split then needs the embedding service) (default: sample)")
    s.add_argument("--name", help="gate run to split (default: gate-<model name of configs/label.toml>, with -<source> after it for the Alpaca sample)")
    s.add_argument("--redo", action="store_true", help="make the split again over an existing one")


def _add_embed(sub: argparse._SubParsersAction) -> None:
    e = sub.add_parser("embed", help="embedding service (one background model process used by other stages)").add_subparsers(dest="action", required=True)
    e.add_parser("serve", help="start the service in the background and wait until it is ready")
    e.add_parser("status", help="show whether the service is ready")
    e.add_parser("stop", help="stop the service")


def _add_label(sub: argparse._SubParsersAction) -> None:
    from .label.store import SOURCES

    lab = sub.add_parser("label", help="label the sample with the teacher model (Gemini batch jobs on Vertex AI)").add_subparsers(dest="action", required=True)
    s = lab.add_parser("status", help="count the labels of a run, or of all runs")
    s.add_argument("--name", help="run name (default: all)")
    b = lab.add_parser("batch", help="label with Vertex AI batch inference: half the price, no rate limit, results within hours").add_subparsers(dest="step", required=True)
    s = b.add_parser("submit", help="one batch job for each whole chunk of the first N articles that has none yet")
    s.add_argument("--n", type=int, help="how many articles, counted from the start of the labeling order (default: all of the source; then the last chunk may be smaller)")
    s.add_argument("--source", choices=SOURCES, default="sample", help="what to label: the sample, the Alpaca sample, or a gold set of data/gold/ (default: sample)")
    s.add_argument("--task", choices=("detail", "gate"), default="detail", help="the question: detail (key issues, scope, impact) or gate (does the article carry ESG information at all) (default: detail)")
    s.add_argument("--name", help="run name (default: the model name, with gate- before it for the gate question and -<source> after it for any source but the sample)")
    s.add_argument("--dry-run", action="store_true", help="show the estimated tokens and cost of each chunk, upload and submit nothing")
    s.add_argument("--redo", action="store_true", help="discard the run first: cancel its unfinished jobs, delete its files in the bucket and its labels, then submit again")
    s = b.add_parser("status", help="state of the batch jobs of a run")
    s.add_argument("--source", choices=SOURCES, default="sample", help="the source of the run, for its default name")
    s.add_argument("--task", choices=("detail", "gate"), default="detail", help="the question: detail (key issues, scope, impact) or gate (does the article carry ESG information at all) (default: detail)")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")
    s = b.add_parser("cancel", help="cancel the unfinished jobs of a run (its files and labels stay)")
    s.add_argument("--source", choices=SOURCES, default="sample", help="the source of the run, for its default name")
    s.add_argument("--task", choices=("detail", "gate"), default="detail", help="the question: detail (key issues, scope, impact) or gate (does the article carry ESG information at all) (default: detail)")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")
    s = b.add_parser("fetch", help="append the results of the finished jobs to the labels of the run")
    s.add_argument("--source", choices=SOURCES, default="sample", help="the source of the run, for its default name")
    s.add_argument("--task", choices=("detail", "gate"), default="detail", help="the question: detail (key issues, scope, impact) or gate (does the article carry ESG information at all) (default: detail)")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")


def _run_label(a: argparse.Namespace) -> None:
    from .label import store

    if a.action == "batch":
        from .label import batch

        if a.step == "submit":
            batch.submit(a.n, a.name, a.dry_run, a.redo, a.source, a.task)
        else:
            getattr(batch, a.step)(a.name, a.source, a.task)
    else:
        store.status(a.name)


def _add_train(sub: argparse._SubParsersAction) -> None:
    from .data.registry import SAMPLE_SETS
    from .train.config import NAME
    from .train.predict import SOURCES

    t = sub.add_parser("train", help="the student: fine-tune an encoder to answer the gate question, predict, check (needs the local GPU)").add_subparsers(dest="action", required=True)
    s = t.add_parser("fit", help="train on the train split, keep the epoch with the best average precision on the validation split")
    s.add_argument("--data", choices=SAMPLE_SETS, default="sample", help="the data set to learn from: the sample, or the Alpaca sample; predict and check read it from the run (default: sample)")
    s.add_argument("--init", help="start from the weights of this saved run (a name in data/models/) instead of the pretrained encoder, to continue a student on another data set")
    s.add_argument("--name", help=f"run name (default: {NAME}, with -<data> after it for the Alpaca sample; with --init, the name of that run, which the new run then replaces)")
    s.add_argument("--limit", type=int, help="use only the first N articles of the train and the validation split (a trial run)")
    s.add_argument("--redo", action="store_true", help="replace an existing run of this name (default: refuse)")
    s = t.add_parser("predict", help="score the articles of a split or a gold set")
    s.add_argument("--source", choices=SOURCES, required=True, help="what to score")
    s.add_argument("--name", help=f"run name (default: {NAME})")
    s = t.add_parser("check", help="set the threshold on the validation split and read it on the validation and test splits and on ESG-FTSE")
    s.add_argument("--name", help=f"run name (default: {NAME})")
    s.add_argument("--threshold", type=float, help="read the splits at this threshold instead of setting one from the detailed labels (for a data set without them: the threshold of another student)")


def _run_train(a: argparse.Namespace) -> None:
    if a.action == "fit":
        from .train.fit import fit
        fit(a.name, a.limit, a.redo, a.data, a.init)
    elif a.action == "predict":
        from .train.predict import predict
        predict(a.name, a.source)
    else:
        from .train.check import check
        check(a.name, a.threshold)


def _add_eval(sub: argparse._SubParsersAction) -> None:
    from .train.config import NAME

    s = sub.add_parser("eval", help="evaluate the student and the cascade on every data set: the test splits, ESG-FTSE and ML-ESG, the pass rate on the news as it comes, the cost (needs the local GPU the first time)")
    s.add_argument("--name", help=f"student run (default: {NAME})")
    s.add_argument("--threshold", type=float, help="read everything at this threshold (default: the one in data/models/<name>/check.json)")
    s.add_argument("--redo", action="store_true", help="score the sets again, over the scores kept in data/eval/scores/")


def _run_eval(a: argparse.Namespace) -> None:
    from .eval.report import evaluate

    evaluate(a.name, a.threshold, a.redo)


def _run_embed(a: argparse.Namespace) -> None:
    from .embed import manage

    getattr(manage, "start" if a.action == "serve" else a.action)()


def _run_data(a: argparse.Namespace) -> None:
    from .data.registry import GOLD_SETS, SOURCES

    if a.action == "list":
        for s in SOURCES.values():
            print(f"{s.name:<26}{s.size / 1e9:>7.2f} GB  {s.note}")
    elif a.action == "download":
        from .data.download import download
        for n in a.names:
            if n in GOLD_SETS:
                from .data.gold import download as download_gold
                download_gold(n)
            elif n == "alpaca":
                from .data.alpaca import download as download_alpaca
                download_alpaca()
            else:
                download(SOURCES[n], a.conns)
    elif a.action == "stage":
        from .data.stage import stage
        stage(SOURCES[a.name], a.input, a.output, a.redo)
    elif a.action == "embed":
        from .data.embeddings import embed
        embed(a.redo)
    elif a.action == "sample":
        from .data.sample import sample
        sample(a.size, a.random_share, a.redo)
    elif a.action == "alpaca":
        from .data.alpaca import sample as sample_alpaca
        sample_alpaca(a.size, a.redo)
    elif a.action == "gold":
        from .data.gold import gold
        gold(a.name, a.redo)
    elif a.action == "split":
        from .data.split import split
        split(a.name, a.redo, a.source)


def main() -> None:
    p = argparse.ArgumentParser(prog="esgnews")
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_data(sub)
    _add_embed(sub)
    _add_label(sub)
    _add_train(sub)
    _add_eval(sub)
    a = p.parse_args()
    {"data": _run_data, "embed": _run_embed, "label": _run_label, "train": _run_train, "eval": _run_eval}[a.cmd](a)
