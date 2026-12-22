"""只读文件读取与小段 CSV/JSON 校验工具。"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .errors import DataInvalid, DataMissing


def read_text(path: Path, *, label: str | None = None) -> str:
    name = label or path.name
    if not path.is_file():
        raise DataMissing(f"缺少数据文件：{name}", path=path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DataMissing(f"无法读取数据文件：{name}（{exc}）", path=path) from exc
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataInvalid(f"数据文件不是有效 UTF-8：{name}", path=path) from exc


def read_json(path: Path, *, label: str | None = None) -> Any:
    text = read_text(path, label=label)
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataInvalid(
            f"JSON 解析失败：{label or path.name}（第 {exc.lineno} 行，{exc.msg}）",
            path=path,
        ) from exc


def read_csv_records(
    path: Path,
    expected_columns: Iterable[str],
    *,
    label: str | None = None,
) -> list[dict[str, str]]:
    """读取 CSV，校验表头完全一致，跳过全空行。"""
    expected = tuple(expected_columns)
    name = label or path.name
    text = read_text(path, label=name)
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise DataInvalid(f"CSV 文件为空，缺少表头：{name}", path=path) from exc
    header = [cell.strip() for cell in header]
    if tuple(header) != expected:
        raise DataInvalid(
            f"{name} 表头不一致：期望 {','.join(expected)}，实际 {','.join(header)}",
            path=path,
        )
    rows: list[dict[str, str]] = []
    for line_no, cells in enumerate(reader, start=2):
        if not cells or all(not cell.strip() for cell in cells):
            continue
        if len(cells) != len(expected):
            raise DataInvalid(
                f"{name} 第 {line_no} 行应有 {len(expected)} 列，实际 {len(cells)} 列",
                path=path,
            )
        rows.append({key: value.strip() for key, value in zip(expected, cells)})
    return rows


def parse_int(raw: str, field: str, *, path: Path | None = None, line: int | None = None) -> int:
    text = raw.strip()
    try:
        # 明确拒绝 "1.0"、"1e2" 之类，保持整数口径。
        if not text or any(ch not in "+-0123456789" for ch in text):
            raise ValueError
        return int(text)
    except ValueError as exc:
        where = f"第 {line} 行" if line is not None else "记录"
        raise DataInvalid(f"{where}字段 {field} 应为整数，实际为 {raw!r}", path=path) from exc


def parse_float(raw: str, field: str, *, path: Path | None = None, line: int | None = None) -> float:
    text = raw.strip()
    where = f"第 {line} 行" if line is not None else "记录"
    try:
        value = float(text)
    except ValueError as exc:
        raise DataInvalid(f"{where}字段 {field} 应为数值，实际为 {raw!r}", path=path) from exc
    if not math.isfinite(value):
        raise DataInvalid(f"{where}字段 {field} 不是有限数值", path=path)
    return value


def require_positive(value: float, field: str, *, path: Path | None = None, line: int | None = None) -> float:
    if value <= 0:
        where = f"第 {line} 行" if line is not None else ""
        raise DataInvalid(f"{where}字段 {field} 必须为正数，实际为 {value}", path=path)
    return value


def require_non_negative(value: float, field: str, *, path: Path | None = None, line: int | None = None) -> float:
    if value < 0:
        where = f"第 {line} 行" if line is not None else ""
        raise DataInvalid(f"{where}字段 {field} 不能为负数，实际为 {value}", path=path)
    return value