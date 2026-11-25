import argparse
from pathlib import Path


def _add_data(sub: argparse._SubParsersAction) -> None:
    from .data.config import CFG
    from .data.registry import SOURCES

    d = sub.add_parser("data", help="data module").add_subparsers(dest="action", required=True)
    d.add_parser("list", help="list data sources")
    s = d.add_parser("download", help="download a source into data/raw/ (resumable)")
    s.add_argument("names", nargs="+", choices=list(SOURCES), metavar="source", help="data source name: " + ", ".join(SOURCES))
    s.add_argument("--conns", type=int, default=CFG["download"]["conns"], help="concurrent connections per file")
    news = [n for n, x in SOURCES.items() if x.kind == "news"]
    s = d.add_parser("stage", help="clean and deduplicate a news source into data/news/, partitioned by ticker")
    s.add_argument("name", choices=news, metavar="source", help="data source name: " + ", ".join(news))
    s.add_argument("--input", help="CSV file or glob to read instead of the downloaded raw file (for testing on a sample)")
    s.add_argument("--output", type=Path, help="output directory instead of data/news (for testing on a sample)")
    s.add_argument("--redo", action="store_true", help="delete an existing output and rebuild it")
    s = d.add_parser("dedup", help="semantic deduplication of data/news/, step by step into data/dedup/")
    s.add_argument("step", choices=["embed", "edges"], help="embed: embed the distinct bodies (needs the embedding service); edges: similar pairs within each ticker")
    s.add_argument("--redo", action="store_true", help="delete the output of this step and rebuild it")


def _add_embed(sub: argparse._SubParsersAction) -> None:
    e = sub.add_parser("embed", help="embedding service (one background model process used by other stages)").add_subparsers(dest="action", required=True)
    e.add_parser("serve", help="start the service in the background and wait until it is ready")
    e.add_parser("status", help="show whether the service is ready")
    e.add_parser("stop", help="stop the service")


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
            download(SOURCES[n], a.conns)
    elif a.action == "stage":
        from .data.stage import stage
        stage(SOURCES[a.name], a.input, a.output, a.redo)
    elif a.action == "dedup":
        from .data import dedup
        getattr(dedup, a.step)(a.redo)


def main() -> None:
    p = argparse.ArgumentParser(prog="esgnews")
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_data(sub)
    _add_embed(sub)
    a = p.parse_args()
    {"data": _run_data, "embed": _run_embed}[a.cmd](a)
