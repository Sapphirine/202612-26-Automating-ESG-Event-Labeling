"""The two figures the training code needs besides counts."""
import math

import numpy as np


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """Area under the precision-recall curve (mean precision at each positive, taken in the order of falling score); 0 when there is no positive."""
    y = y[np.argsort(-p, kind="stable")]
    if not y.any():
        return 0.0
    hits = np.cumsum(y)
    return float((hits[y > 0] / (np.flatnonzero(y) + 1)).mean())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share k of n (Wilson score); (0, 1) when n is 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
