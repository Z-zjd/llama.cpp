"""实验五：七档输入长度 × 三种 KV 精度，与独立窗口容量核验。"""

from __future__ import annotations

from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import parse_float, parse_int, read_csv_records, require_non_negative, require_positive
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir

TOKEN_LEVELS = (128, 256, 512, 1024, 2048, 4096, 8192)
KV_FORMATS = ("f16", "q8_0", "q4_0")
SUMMARY_COLUMNS = ("tokens", "kv", "ttft_ms", "ttft_sd", "pp", "pp_sd", "tg", "tg_sd")
CAPACITY_COLUMNS = ("input_budget", "requested_ctx", "allocated_cells", "format", "kv_MiB")


def _load_summary(path: Path) -> list[dict]:
    raw = read_csv_records(path, SUMMARY_COLUMNS)
    if len(raw) != 21:
        raise DataInvalid(f"summary.csv 应为 7 档长度 × 3 种 KV 共 21 行，实际 {len(raw)} 行", path=path)
    rows: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for line_no, row in enumerate(raw, start=2):
        tokens = parse_int(row["tokens"], "tokens", path=path, line=line_no)
        kv = row["kv"].strip().lower()
        if tokens not in TOKEN_LEVELS:
            raise DataInvalid(f"summary.csv 第 {line_no} 行 tokens={tokens} 不在七档长度中", path=path)
        if kv not in KV_FORMATS:
            raise DataInvalid(f"summary.csv 第 {line_no} 行 kv={kv!r} 不在 f16/q8_0/q4_0 中", path=path)
        key = (tokens, kv)
        if key in seen:
            raise DataInvalid(f"summary.csv 重复组合：tokens={tokens}, kv={kv}", path=path)
        seen.add(key)
        rows.append(
            {
                "tokens": tokens,
                "kv": kv,
                "ttft_ms": require_non_negative(parse_float(row["ttft_ms"], "ttft_ms", path=path, line=line_no), "ttft_ms", path=path, line=line_no),
                "ttft_sd": require_non_negative(parse_float(row["ttft_sd"], "ttft_sd", path=path, line=line_no), "ttft_sd", path=path, line=line_no),
                "pp": require_positive(parse_float(row["pp"], "pp", path=path, line=line_no), "pp", path=path, line=line_no),
                "pp_sd": require_non_negative(parse_float(row["pp_sd"], "pp_sd", path=path, line=line_no), "pp_sd", path=path, line=line_no),
                "tg": require_positive(parse_float(row["tg"], "tg", path=path, line=line_no), "tg", path=path, line=line_no),
                "tg_sd": require_non_negative(parse_float(row["tg_sd"], "tg_sd", path=path, line=line_no), "tg_sd", path=path, line=line_no),
            }
        )
    if len(seen) != 21:
        raise DataInvalid("summary.csv 未覆盖 7×3 全部组合", path=path)
    rows.sort(key=lambda item: (item["tokens"], KV_FORMATS.index(item["kv"])))
    return rows


def _load_capacity(path: Path) -> list[dict]:
    raw = read_csv_records(path, CAPACITY_COLUMNS)
    if len(raw) != 21:
        raise DataInvalid(f"capacity.csv 应为 7 档窗口 × 3 种格式共 21 行，实际 {len(raw)} 行", path=path)
    rows: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for line_no, row in enumerate(raw, start=2):
        budget = parse_int(row["input_budget"], "input_budget", path=path, line=line_no)
        fmt = row["format"].strip().lower()
        if budget not in TOKEN_LEVELS:
            raise DataInvalid(f"capacity.csv 第 {line_no} 行 input_budget={budget} 不在七档长度中", path=path)
        if fmt not in KV_FORMATS:
            raise DataInvalid(f"capacity.csv 第 {line_no} 行 format={fmt!r} 不在 f16/q8_0/q4_0 中", path=path)
        key = (budget, fmt)
        if key in seen:
            raise DataInvalid(f"capacity.csv 重复组合：input_budget={budget}, format={fmt}", path=path)
        seen.add(key)
        rows.append(
            {
                "input_budget": budget,
                "requested_ctx": parse_int(row["requested_ctx"], "requested_ctx", path=path, line=line_no),
                "allocated_cells": parse_int(row["allocated_cells"], "allocated_cells", path=path, line=line_no),
                "format": fmt,
                "kv_MiB": require_non_negative(parse_float(row["kv_MiB"], "kv_MiB", path=path, line=line_no), "kv_MiB", path=path, line=line_no),
            }
        )
    if len(seen) != 21:
        raise DataInvalid("capacity.csv 未覆盖 7×3 全部组合", path=path)
    rows.sort(key=lambda item: (item["input_budget"], KV_FORMATS.index(item["format"])))
    return rows


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["kv"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(f"未找到{spec.title}目录：{spec.dir_name}", path=Path(root) / spec.dir_name)

    summary_path = dir_path / "summary.csv"
    capacity_path = dir_path / "capacity.csv"
    if not summary_path.is_file():
        raise DataMissing("缺少实验五汇总文件 summary.csv", path=summary_path)
    if not capacity_path.is_file():
        raise DataMissing("缺少实验五容量验证文件 capacity.csv", path=capacity_path)

    summary_rows = _load_summary(summary_path)
    capacity_rows = _load_capacity(capacity_path)

    slot_points = [row for row in capacity_rows if row["allocated_cells"] == 8448]
    slot_by_format = {row["format"]: row["kv_MiB"] for row in slot_points}
    if set(slot_by_format) != set(KV_FORMATS):
        raise DataInvalid("capacity.csv 缺少 8448 槽位下三种格式的容量记录", path=capacity_path)
    f16_slot = slot_by_format["f16"]
    if f16_slot <= 0:
        raise DataInvalid("8448 槽位 F16 容量必须为正数", path=capacity_path)
    savings = {fmt: (1.0 - slot_by_format[fmt] / f16_slot) * 100.0 for fmt in KV_FORMATS}

    return {
        "spec": spec,
        "dir": dir_path,
        "summary_rows": summary_rows,
        "capacity_rows": capacity_rows,
        "slot_summary": {
            "allocated_cells": 8448,
            "kv_mib": slot_by_format,
            "savings_pct_vs_f16": savings,
        },
        "files_used": ["summary.csv", "capacity.csv"],
        "note": "汇总为三轮均值 ± 样本标准差；输入为合成 token ID，不能据此评价回答质量；整卡显存增量不等于 KV 缓存本身。",
    }