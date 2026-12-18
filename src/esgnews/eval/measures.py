"""The measures the evaluation reads: a share, the area under the ROC curve, and a weighted share; and the printing of tables."""
import numpy as np


def rate(k: int, n: int) -> dict:
    """k of n, as a share."""
    return {"found": int(k), "of": int(n), "share": round(k / n, 4) if n else None}


def cell(r: dict) -> str:
    """A `rate` for a table cell: the share, 97.8%."""
    return f"{r['share']:.1%}" if r["of"] else "-"


def count(r: dict) -> str:
    return f"{r['found']:,} / {r['of']:,}"


def table(headers: list[str], rows: list[list[str]], indent: int = 3) -> None:
    """Print a table: the first column to the left, the others to the right, a line under the headers, two spaces between columns."""
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows, strict=True)]
    line = lambda row: " " * indent + "  ".join(str(x).ljust(w[0]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(row))  # noqa: E731
    print(line(headers))
    print(" " * indent + "  ".join("-" * n for n in w))
    for row in rows:
        print(line(row))


def facts(rows: list[tuple[str, str]], indent: int = 3) -> None:
    """Print label and value pairs, the values lined up."""
    w = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(" " * indent + k.ljust(w) + "  " + v)


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Area under the ROC curve: the chance that a random positive scores above a random negative (ties count half); None when one class is missing."""
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return None
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    rank = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # 1-based rank, tied scores share the mean rank
    return float((rank[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def weighted_share(w: np.ndarray, flag: np.ndarray) -> float:
    return float((w * flag).sum() / w.sum())
