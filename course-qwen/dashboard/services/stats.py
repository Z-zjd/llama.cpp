"""轻量统计函数：显式使用样本标准差（ddof=1）。"""

from __future__ import annotations

import statistics
from typing import Iterable


def mean(values: Iterable[float]) -> float:
    return float(statistics.fmean(list(values)))


def sample_sd(values: Iterable[float]) -> float:
    data = list(values)
    if len(data) < 2:
        return 0.0
    return float(statistics.stdev(data))


def median(values: Iterable[float]) -> float:
    return float(statistics.median(list(values)))