import argparse
from pathlib import Path


def _add_data(sub: argparse._SubParsersAction) -> None:
    from .data.config import CFG
    from .data.registry import SOURCES

    d = sub.add_parser("data", help="data module").add_subparsers(dest="action", required=True)
    d.add_parser("list", help="list data sources")
    s = d.add_parser("download", help="download a source into data/raw/ (resumable)")
    s.add_argument("names", nargs="+", choices=[*SOURCES, "mlesg1"], metavar="source", help="data source name: " + ", ".join([*SOURCES, "mlesg1"]) + " (mlesg1: the gated ML-ESG test set; sign in to Hugging Face first)")
    s.add_argument("--conns", type=int, default=CFG.download.conns, help="concurrent connections per file")
    news = [n for n, x in SOURCES.items() if x.kind == "news"]
    s = d.add_parser("stage", help="clean and deduplicate a news source into data/news/, partitioned by ticker")
    s.add_argument("name", choices=news, metavar="source", help="data source name: " + ", ".join(news))
    s.add_argument("--input", help="CSV file or glob to read instead of the downloaded raw file (for testing on a sample)")
    s.add_argument("--output", type=Path, help="output directory instead of data/news (for testing on a sample)")
    s.add_argument("--redo", action="store_true", help="delete an existing output and rebuild it")
    s = d.add_parser("embed", help="embed the distinct article bodies of data/news/ into data/embeddings/ (needs the embedding service)")
    s.add_argument("--redo", action="store_true", help="delete the embeddings and rebuild them")
    s = d.add_parser("sample", help="draw the articles to label into data/samples/ (needs data/news and data/embeddings)")
    s.add_argument("--size", type=int, help="articles in the sample (default: [sample] size)")
    s.add_argument("--random-share", type=float, help="share drawn at random by year, the rest by embedding cluster (default: [sample] random_share)")
    s.add_argument("--redo", action="store_true", help="draw again over an existing sample")
    s = d.add_parser("gold", help="normalize the raw ML-ESG English test set of data/raw/mlesg1/ into data/gold/mlesg1.parquet, the gold set that labeling and evaluation read")
    s.add_argument("--redo", action="store_true", help="make the gold set again over an existing one")
    s = d.add_parser("split", help="after labeling: split the labeled articles into train, validation and test in data/samples/ (near-duplicates stay together, every key issue in all three)")
    s.add_argument("--name", help="label run to split (default: the model name of configs/label.toml)")
    s.add_argument("--redo", action="store_true", help="make the split again over an existing one")


def _add_embed(sub: argparse._SubParsersAction) -> None:
    e = sub.add_parser("embed", help="embedding service (one background model process used by other stages)").add_subparsers(dest="action", required=True)
    e.add_parser("serve", help="start the service in the background and wait until it is ready")
    e.add_parser("status", help="show whether the service is ready")
    e.add_parser("stop", help="stop the service")


def _add_llm(sub: argparse._SubParsersAction) -> None:
    m = sub.add_parser("llm", help="LLM service (llama.cpp serving one GGUF model, used by other stages)").add_subparsers(dest="action", required=True)
    m.add_parser("install", help="download llama.cpp and the model into data/llm/ (resumable)")
    m.add_parser("serve", help="start the service in the background and wait until the model is loaded")
    m.add_parser("status", help="show whether the service is ready")
    m.add_parser("stop", help="stop the service")
    b = m.add_parser("bench", help="measure the throughput of the running service on articles of the sample")
    b.add_argument("--n", type=int, default=20, help="articles per run")
    b.add_argument("--chars", type=int, default=4000, help="characters of each article sent")
    b.add_argument("--max-tokens", type=int, default=64, help="longest answer, in tokens")


def _add_label(sub: argparse._SubParsersAction) -> None:
    from .label.store import SOURCES

    l = sub.add_parser("label", help="label the sample with the teacher model (Gemini batch jobs on Vertex AI)").add_subparsers(dest="action", required=True)
    s = l.add_parser("status", help="count the labels of a run, or of all runs")
    s.add_argument("--name", help="run name (default: all)")
    b = l.add_parser("batch", help="label with Vertex AI batch inference: half the price, no rate limit, results within hours").add_subparsers(dest="step", required=True)
    s = b.add_parser("submit", help="one batch job for each whole chunk of the first N articles that has none yet")
    s.add_argument("--n", type=int, help="how many articles, counted from the start of the labeling order (default: all of the source; then the last chunk may be smaller)")
    s.add_argument("--source", choices=SOURCES, default="sample", help="what to label: the sample, or a gold set of data/gold/ (default: sample)")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")
    s.add_argument("--dry-run", action="store_true", help="show the estimated tokens and cost of each chunk, upload and submit nothing")
    s.add_argument("--redo", action="store_true", help="discard the run first: cancel its unfinished jobs, delete its files in the bucket and its labels, then submit again")
    s = b.add_parser("status", help="state of the batch jobs of a run")
    s.add_argument("--source", choices=SOURCES, default="sample", help="the source of the run, for its default name")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")
    s = b.add_parser("fetch", help="append the results of the finished jobs to the labels of the run")
    s.add_argument("--source", choices=SOURCES, default="sample", help="the source of the run, for its default name")
    s.add_argument("--name", help="run name (default: the model name, with -<source> after it for a gold set)")


def _run_label(a: argparse.Namespace) -> None:
    from .label import store

    if a.action == "batch":
        from .label import batch

        if a.step == "submit":
            batch.submit(a.n, a.name, a.dry_run, a.redo, a.source)
        else:
            getattr(batch, a.step)(a.name, a.source)
    else:
        store.status(a.name)


def _run_llm(a: argparse.Namespace) -> None:
    from .llm import manage

    if a.action == "bench":
        from .llm.bench import bench
        bench(a.n, a.chars, a.max_tokens)
    else:
        getattr(manage, "start" if a.action == "serve" else a.action)()


def _run_embed(a: argparse.Namespace) -> None:
    from .embed import manage

    getattr(manage, "start" if a.action == "serve" else a.action)()


def _run_data(a: argparse.Namespace) -> None:
    from .data.registry import SOURCES

    if a.action == "list":
        for s in SOURCES.values():
            print(f"{s.name:<26}{s.size / 1e9:>7.2f} GB  {s.note}")
    elif a.action == "download":
        from .data.download import download
        for n in a.names:
            if n == "mlesg1":
                from .data.gold import download as download_gold
                download_gold()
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
    elif a.action == "gold":
        from .data.gold import gold
        gold(a.redo)
    elif a.action == "split":
        from .data.split import split
        split(a.name, a.redo)


def main() -> None:
    p = argparse.ArgumentParser(prog="esgnews")
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_data(sub)
    _add_embed(sub)
    _add_llm(sub)
    _add_label(sub)
    a = p.parse_args()
    {"data": _run_data, "embed": _run_embed, "llm": _run_llm, "label": _run_label}[a.cmd](a)
