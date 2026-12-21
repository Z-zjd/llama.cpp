"""测试用合成数据与真实数据定位辅助（仅标准库）。"""

from __future__ import annotations

import csv
import os
from pathlib import Path

TIERS = (0, 4, 8, 12, 16, 20, 24, 28, 29)


def repo_data_root() -> Path | None:
    """定位资料仓库 data/：优先 QWEN_DATA_ROOT，其次同级目录。"""
    env = os.environ.get("QWEN_DATA_ROOT")
    if env:
        path = Path(env)
        if (path / "offload-20261220-200939" / "runs.csv").is_file():
            return path
    # tests -> optimizer -> course-qwen -> llama.cpp -> 父目录
    base = Path(__file__).resolve().parents[4]
    for name in ("Qwen3-Inference-Optimization-Docs",):
        candidate = base / name / "data"
        if (candidate / "offload-20261220-200939" / "runs.csv").is_file():
            return candidate
    return None


MAX_DELTA = {0: 0, 4: 105, 8: 210, 12: 305, 16: 410, 20: 510, 24: 610, 28: 710, 29: 810}


def offload_rows() -> list[list]:
    """合成 18 行：两轮吞吐均值简单，显存增量两轮有差异。"""
    rows = []
    for rnd in (1, 2):
        for ngl in TIERS:
            pp = 100 + ngl * 10 + (4 if rnd == 2 else 0)
            tg = 10 + ngl * 0.5 + (2 if rnd == 2 and ngl == 0 else 0)
            if ngl == 0:
                delta = (5.0, 1.0)[rnd - 1]
            else:
                # 第二轮比第一轮高 5 MiB；最大值即 MAX_DELTA[ngl]。
                delta = MAX_DELTA[ngl] - (5 if rnd == 1 else 0)
            rows.append(
                [
                    rnd,
                    ngl,
                    max(0, ngl - 1),
                    max(0, ngl - 1),
                    0 if ngl == 0 else 1,
                    pp,
                    tg,
                    0 if ngl == 0 else MAX_DELTA[ngl] - 10,
                    delta,
                    70,
                ]
            )
    return rows


def write_offload_csv(root: Path, rows: list[list] | None = None, header: list[str] | None = None) -> Path:
    path = root / "offload-20261220-200939" / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if header is None:
        header = [
            "round", "ngl", "reported_repeating", "mapped_repeating", "output",
            "pp256", "tg64", "buffer_MiB", "delta_MiB", "peak_degC",
        ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows if rows is not None else offload_rows())
    return path


def write_threads_csv(root: Path, rows: list[list] | None = None) -> Path:
    path = root / "threads-20261220-195526" / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if rows is None:
        # 每线程两轮；16 线程输入最高、4 线程生成最高；run=13 为异常复测值。
        order = [8, 1, 12, 4, 16, 2, 2, 16, 4, 12, 1, 8, 8]
        pp = {1: 75, 2: 138, 4: 224, 8: 343, 12: 376, 16: 409}
        tg = {1: 24, 2: 37, 4: 39, 8: 37, 12: 34, 16: 31}
        rows = []
        for run, threads in enumerate(order, start=1):
            if run == 13:
                rows.append([run, threads, 1.0, 1.0])
            else:
                twist = 1.0 if run <= 6 else 1.02
                rows.append([run, threads, round(pp[threads] * twist, 3), round(tg[threads] / twist, 3)])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "threads", "pp256_tokens_s", "tg64_tokens_s"])
        writer.writerows(rows)
    return path
