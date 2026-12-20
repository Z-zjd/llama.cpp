"""读取并校验实验四九档 CUDA 卸载数据，聚合两轮指标。

数据口径（与资料仓库 data/offload-20261220-200939/runs.csv 对齐）：

* 九档 ngl = 0, 4, 8, 12, 16, 20, 24, 28, 29，每档两轮（round 1、2）。
* pp256、tg64 分别取两轮算术均值，单位 token/s。
* 显存增量取两轮 delta_MiB 的最大值；0 层按 CPU 备选，预算口径记 0 MiB，
  原始整卡波动保存在 raw_delta_mib 中，不参与预算过滤。
* 正层数后端为 cuda，0 层为 cpu。
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

OFFLOAD_DIR = "offload-20261220-200939"
OFFLOAD_FILE = "runs.csv"
OFFLOAD_RELATIVE = f"{OFFLOAD_DIR}/{OFFLOAD_FILE}"

EXPECTED_TIERS = (0, 4, 8, 12, 16, 20, 24, 28, 29)
EXPECTED_ROUNDS = (1, 2)

CSV_COLUMNS = (
    "round",
    "ngl",
    "reported_repeating",
    "mapped_repeating",
    "output",
    "pp256",
    "tg64",
    "buffer_MiB",
    "delta_MiB",
    "peak_degC",
)

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


class DatasetError(Exception):
    """数据集读写错误的基类。"""


class DataMissing(DatasetError):
    """所需的只读数据文件不存在。"""


class DataInvalid(DatasetError):
    """数据文件结构或数值不符合口径。"""


@dataclass(frozen=True)
class TierRecord:
    """单一卸载层数聚合后的指标。"""

    ngl: int
    backend: str
    pp256: float
    tg64: float
    gpu_delta_mib: float
    raw_delta_mib: float
    buffer_mib: float
    rounds: int


def offload_runs_path(data_root: Path | str) -> Path:
    """返回 data_root 下实验四 runs.csv 的路径（不检查存在性）。"""
    return Path(data_root) / OFFLOAD_DIR / OFFLOAD_FILE


def _parse_int(raw: str, field: str, line: int) -> int:
    text = raw.strip()
    if not _INT_RE.fullmatch(text):
        raise DataInvalid(f"第 {line} 行字段 {field} 应为整数，实际为 {raw!r}")
    return int(text)


def _parse_float(raw: str, field: str, line: int) -> float:
    text = raw.strip()
    if not _FLOAT_RE.fullmatch(text):
        raise DataInvalid(f"第 {line} 行字段 {field} 应为有限数值，实际为 {raw!r}")
    value = float(text)
    if not math.isfinite(value):
        raise DataInvalid(f"第 {line} 行字段 {field} 不是有限数值")
    return value


def parse_offload_rows(text: str) -> list[dict[str, float | int]]:
    """解析 runs.csv 文本并校验表头、字段与轮次完整性。"""
    if text.startswith("\ufeff"):
        text = text[1:]
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration as exc:  # 空文件
        raise DataInvalid("卸载数据为空，缺少表头") from exc
    header = [cell.strip() for cell in header]
    if tuple(header) != CSV_COLUMNS:
        raise DataInvalid(
            "卸载数据列名与预期不一致：期望 "
            + ",".join(CSV_COLUMNS)
            + "，实际 "
            + ",".join(header)
        )

    rows: list[dict[str, float | int]] = []
    seen: set[tuple[int, int]] = set()
    for line_no, cells in enumerate(reader, start=2):
        if not cells or all(not cell.strip() for cell in cells):
            continue
        if len(cells) != len(CSV_COLUMNS):
            raise DataInvalid(
                f"第 {line_no} 行应有 {len(CSV_COLUMNS)} 列，实际 {len(cells)} 列"
            )
        row_text = dict(zip(CSV_COLUMNS, cells))
        row: dict[str, float | int] = {}
        row["round"] = _parse_int(row_text["round"], "round", line_no)
        row["ngl"] = _parse_int(row_text["ngl"], "ngl", line_no)
        row["reported_repeating"] = _parse_int(
            row_text["reported_repeating"], "reported_repeating", line_no
        )
        row["mapped_repeating"] = _parse_int(
            row_text["mapped_repeating"], "mapped_repeating", line_no
        )
        row["output"] = _parse_int(row_text["output"], "output", line_no)
        for field in ("pp256", "tg64", "buffer_MiB", "delta_MiB", "peak_degC"):
            row[field] = _parse_float(row_text[field], field, line_no)

        if row["round"] not in EXPECTED_ROUNDS:
            raise DataInvalid(f"第 {line_no} 行轮次 round={row['round']} 不在 {{1,2}}")
        if row["ngl"] not in EXPECTED_TIERS:
            raise DataInvalid(f"第 {line_no} 行层数 ngl={row['ngl']} 不在九档之内")
        if row["output"] not in (0, 1):
            raise DataInvalid(f"第 {line_no} 行 output 应为 0 或 1")
        if row["pp256"] <= 0 or row["tg64"] <= 0:
            raise DataInvalid(f"第 {line_no} 行吞吐必须为正数")
        if row["buffer_MiB"] < 0 or row["delta_MiB"] < 0:
            raise DataInvalid(f"第 {line_no} 行显存字段不能为负")
        if row["reported_repeating"] < 0 or row["mapped_repeating"] < 0:
            raise DataInvalid(f"第 {line_no} 行重复层计数不能为负")

        key = (int(row["round"]), int(row["ngl"]))
        if key in seen:
            raise DataInvalid(f"重复记录：第 {row['round']} 轮 {row['ngl']} 层")
        seen.add(key)
        rows.append(row)

    if len(rows) != len(EXPECTED_TIERS) * len(EXPECTED_ROUNDS):
        raise DataInvalid(
            f"记录数应为 {len(EXPECTED_TIERS) * len(EXPECTED_ROUNDS)}，实际 {len(rows)}"
        )
    expected_keys = {(r, n) for n in EXPECTED_TIERS for r in EXPECTED_ROUNDS}
    missing = sorted(expected_keys - seen)
    if missing:
        shown = "、".join(f"第 {r} 轮 {n} 层" for r, n in missing[:6])
        more = "" if len(missing) <= 6 else f" 等 {len(missing)} 条"
        raise DataInvalid(f"轮次不完整，缺少：{shown}{more}")
    extra = sorted(seen - expected_keys)
    if extra:
        raise DataInvalid(f"出现九档两轮之外的记录：{extra}")
    return rows


def aggregate_offload_rows(rows: list[dict[str, float | int]]) -> list[TierRecord]:
    """把校验后的 18 行按 ngl 聚合为 9 档。"""
    by_ngl: dict[int, list[dict[str, float | int]]] = {}
    for row in rows:
        by_ngl.setdefault(int(row["ngl"]), []).append(row)

    records: list[TierRecord] = []
    for ngl in EXPECTED_TIERS:
        group = by_ngl.get(ngl, [])
        if sorted(int(r["round"]) for r in group) != list(EXPECTED_ROUNDS):
            raise DataInvalid(f"{ngl} 层未凑齐两轮记录")
        pp256 = fmean(float(r["pp256"]) for r in group)
        tg64 = fmean(float(r["tg64"]) for r in group)
        raw_delta = max(float(r["delta_MiB"]) for r in group)
        buffer_mib = max(float(r["buffer_MiB"]) for r in group)
        if not (math.isfinite(pp256) and math.isfinite(tg64) and pp256 > 0 and tg64 > 0):
            raise DataInvalid(f"{ngl} 层聚合吞吐无效")
        records.append(
            TierRecord(
                ngl=ngl,
                backend="cpu" if ngl == 0 else "cuda",
                pp256=pp256,
                tg64=tg64,
                gpu_delta_mib=0.0 if ngl == 0 else raw_delta,
                raw_delta_mib=raw_delta,
                buffer_mib=buffer_mib,
                rounds=len(group),
            )
        )
    return records


def load_offload_rows(data_root: Path | str) -> list[dict[str, float | int]]:
    """读取并校验 runs.csv 的逐轮记录（18 行）。"""
    path = offload_runs_path(data_root)
    if not path.is_file():
        raise DataMissing(f"缺少卸载数据文件：{OFFLOAD_RELATIVE}（data_root={Path(data_root)}）")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DataMissing(f"无法读取卸载数据文件：{OFFLOAD_RELATIVE}（{exc}）") from exc
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataInvalid(f"卸载数据不是有效 UTF-8：{OFFLOAD_RELATIVE}") from exc
    return parse_offload_rows(text)


def load_offload_tiers(data_root: Path | str) -> list[TierRecord]:
    """读取并校验 data_root/offload-20261220-200939/runs.csv，返回九档聚合结果。"""
    return aggregate_offload_rows(load_offload_rows(data_root))
