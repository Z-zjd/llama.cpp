"""实验二 CPU 分阶段线程建议（独立于实验四显存预算推荐）。"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from pathlib import Path
from statistics import fmean

from .dataset import DataInvalid, DataMissing

THREADS_DIR = "threads-20261220-195526"
THREADS_FILE = "runs.csv"
THREADS_RELATIVE = f"{THREADS_DIR}/{THREADS_FILE}"
THREADS_COLUMNS = ("run", "threads", "pp256_tokens_s", "tg64_tokens_s")
EXCLUDED_RUNS = (13,)
FIXED_GPU_THREADS = 8
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def threads_runs_path(data_root: Path | str) -> Path:
    return Path(data_root) / THREADS_DIR / THREADS_FILE


def load_thread_runs(data_root: Path | str) -> list[dict[str, float | int]]:
    """读取 CPU 线程扫描 runs.csv 并校验结构。"""
    path = threads_runs_path(data_root)
    if not path.is_file():
        raise DataMissing(f"缺少线程扫描数据文件：{THREADS_RELATIVE}")
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataInvalid(f"无法读取线程扫描数据：{THREADS_RELATIVE}（{exc}）") from exc
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = [cell.strip() for cell in next(reader)]
    except StopIteration as exc:
        raise DataInvalid("线程扫描数据为空") from exc
    if tuple(header) != THREADS_COLUMNS:
        raise DataInvalid(
            "线程扫描列名与预期不一致：期望 "
            + ",".join(THREADS_COLUMNS)
            + "，实际 "
            + ",".join(header)
        )
    rows: list[dict[str, float | int]] = []
    seen_runs: set[int] = set()
    for line_no, cells in enumerate(reader, start=2):
        if not cells or all(not cell.strip() for cell in cells):
            continue
        if len(cells) != len(THREADS_COLUMNS):
            raise DataInvalid(f"第 {line_no} 行应有 4 列")
        try:
            run = int(cells[0].strip())
            threads = int(cells[1].strip())
        except ValueError as exc:
            raise DataInvalid(f"第 {line_no} 行 run/threads 应为整数") from exc
        if run in seen_runs:
            raise DataInvalid(f"第 {line_no} 行 run={run} 重复")
        seen_runs.add(run)
        if threads not in (1, 2, 4, 8, 12, 16):
            raise DataInvalid(f"第 {line_no} 行线程数 {threads} 不在扫描档位内")
        values = []
        for field, raw in zip(("pp256_tokens_s", "tg64_tokens_s"), cells[2:4]):
            text_value = raw.strip()
            if not _FLOAT_RE.fullmatch(text_value):
                raise DataInvalid(f"第 {line_no} 行 {field} 不是有限数值")
            value = float(text_value)
            if not math.isfinite(value) or value <= 0:
                raise DataInvalid(f"第 {line_no} 行 {field} 必须为有限正数")
            values.append(value)
        rows.append({"run": run, "threads": threads, "pp256": values[0], "tg64": values[1]})
    if sorted(seen_runs) != list(range(1, 14)):
        raise DataInvalid(f"线程扫描应包含 run 1..13，实际为 {sorted(seen_runs)}")
    return rows


def advise_cpu_threads(data_root: Path | str) -> dict:
    """排除末次复测，按线程取两轮平均，返回分阶段建议。"""
    rows = load_thread_runs(data_root)
    used = [row for row in rows if int(row["run"]) not in EXCLUDED_RUNS]
    grouped: dict[int, list[dict[str, float | int]]] = {}
    for row in used:
        grouped.setdefault(int(row["threads"]), []).append(row)
    expected_threads = (1, 2, 4, 8, 12, 16)
    if sorted(grouped) != list(expected_threads):
        raise DataInvalid("排除复测后各线程档位不完整")
    means = []
    for threads in expected_threads:
        group = grouped[threads]
        if len(group) != 2:
            raise DataInvalid(f"{threads} 线程应有 2 轮有效记录，实际 {len(group)}")
        means.append(
            {
                "threads": threads,
                "rounds": len(group),
                "pp256": round(fmean(float(r["pp256"]) for r in group), 3),
                "tg64": round(fmean(float(r["tg64"]) for r in group), 3),
            }
        )
    # 平局取更少线程，保证确定性。
    prompt = max(means, key=lambda m: (m["pp256"], -m["threads"]))
    decode = max(means, key=lambda m: (m["tg64"], -m["threads"]))
    return {
        "version": 1,
        "ok": True,
        "experiment": THREADS_DIR,
        "source": THREADS_RELATIVE,
        "excluded_runs": list(EXCLUDED_RUNS),
        "excluded_reason": "最后一次 8 线程复测仅检查漂移，不并入六样本两轮均值",
        "fixed_threads_for_gpu_experiment": FIXED_GPU_THREADS,
        "means": means,
        "suggestion": {
            "prompt_threads": prompt["threads"],
            "decode_threads": decode["threads"],
        },
        "note": (
            f"该建议来自实验二纯 CPU 扫描（-dev none -ngl 0），提示处理 {prompt['threads']} 线程、"
            f"生成 {decode['threads']} 线程；实验四固定 {FIXED_GPU_THREADS} 线程，两者不可混用。"
            "单项最优不能直接拼成已验证组合。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.threads",
        description="实验二 CPU 分阶段线程建议（排除 run=13 复测）",
    )
    parser.add_argument("--data-root", required=True, help="资料仓库 data/ 目录")
    args = parser.parse_args(argv)
    try:
        result = advise_cpu_threads(args.data_root)
    except (DataMissing, DataInvalid) as exc:
        code = "DATA_MISSING" if isinstance(exc, DataMissing) else "DATA_INVALID"
        result = {"version": 1, "ok": False, "error": {"code": code, "message": str(exc)}}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
