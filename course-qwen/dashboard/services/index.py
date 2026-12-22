"""本地 SQLite 索引：文件哈希 + 相对路径 + 记录编号唯一键，幂等导入与 UTF-8 CSV 导出。

索引库只写在用户本地缓存目录（默认 ``%LOCALAPPDATA%/qwen3-dashboard``），
绝不写回资料仓库的归档目录；源文件更新时替换该来源的旧记录。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sqlite3
from datetime import datetime
from pathlib import Path

from .errors import DashboardDataError
from .io_utils import read_csv_records, read_text
from .paths import (
    EXPERIMENTS,
    EXPERIMENT_BY_KEY,
    discover_experiment_dir,
    relative_to_root,
)
from .storage import default_cache_dir

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    unique_key TEXT NOT NULL UNIQUE,
    experiment TEXT NOT NULL,
    model TEXT,
    backend TEXT,
    config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    source TEXT NOT NULL,
    round INTEGER,
    record_no INTEGER NOT NULL,
    file_hash TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    imported_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment);
CREATE INDEX IF NOT EXISTS idx_runs_source ON runs(source);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""
EXPORT_COLUMNS = (
    "unique_key", "experiment", "model", "backend", "round",
    "source", "record_no", "config_json", "metrics_json",
)
_QUANT_PRECISIONS = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")


def db_path(cache_dir: Path | str | None = None) -> Path:
    cache = Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_dir()
    return cache / "index.sqlite3"


def connect(cache_dir: Path | str | None = None) -> sqlite3.Connection:
    path = db_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def _meta_get(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def _meta_set(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _record(
    *,
    experiment: str,
    model: str | None,
    backend: str | None,
    config: dict,
    metrics: dict,
    round_no: int | None = None,
) -> dict:
    return {
        "experiment": experiment,
        "model": model,
        "backend": backend,
        "config": config,
        "metrics": metrics,
        "round": round_no,
    }


def _read_json(path: Path):
    return json.loads(read_text(path))


def _num(value) -> float | int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _quant_file(path: Path) -> list[dict]:
    items = _read_json(path)
    if not isinstance(items, list):
        raise ValueError("量化测量 JSON 应为列表")
    precision = path.name.split("-")[0]
    backend = "cpu" if "-cpu." in path.name else "vulkan"
    records: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("量化测量记录不是对象")
        n_prompt = item.get("n_prompt", 0)
        n_gen = item.get("n_gen", 0)
        stage = "prompt" if n_prompt and not n_gen else "gen"
        records.append(
            _record(
                experiment="quant",
                model="Qwen3-1.7B",
                backend=backend,
                config={
                    "precision": precision,
                    "stage": stage,
                    "n_prompt": n_prompt,
                    "n_gen": n_gen,
                    "n_threads": item.get("n_threads"),
                    "n_gpu_layers": item.get("n_gpu_layers"),
                    "library_backends": item.get("backends", ""),
                },
                metrics={
                    "avg_ts": _num(item.get("avg_ts")),
                    "stddev_ts": _num(item.get("stddev_ts")),
                    "avg_ns": _num(item.get("avg_ns")),
                    "stddev_ns": _num(item.get("stddev_ns")),
                },
                round_no=None,
            )
        )
    return records


def _threads_file(path: Path) -> list[dict]:
    rows = read_csv_records(path, ("run", "threads", "pp256_tokens_s", "tg64_tokens_s"))
    return [
        _record(
            experiment="threads",
            model="Qwen3-1.7B",
            backend="cpu",
            config={
                "run": int(row["run"]),
                "threads": int(row["threads"]),
                "excluded_drift_check": int(row["run"]) == 13,
            },
            metrics={
                "pp256_tokens_s": float(row["pp256_tokens_s"]),
                "tg64_tokens_s": float(row["tg64_tokens_s"]),
            },
            round_no=None,
        )
        for row in rows
    ]


def _backends_file(path: Path) -> list[dict]:
    rows = read_csv_records(path, ("round", "backend", "pp256", "tg64", "gpu_delta_mib", "gpu_peak_degC"))
    return [
        _record(
            experiment="backends",
            model="Qwen3-1.7B",
            backend=row["backend"].strip().lower(),
            config={"round": int(row["round"]), "backend": row["backend"].strip().lower()},
            metrics={
                "pp256": float(row["pp256"]),
                "tg64": float(row["tg64"]),
                "gpu_delta_mib": float(row["gpu_delta_mib"]),
                "gpu_peak_degC": float(row["gpu_peak_degC"]),
            },
            round_no=int(row["round"]),
        )
        for row in rows
    ]


def _offload_file(path: Path) -> list[dict]:
    rows = read_csv_records(
        path,
        ("round", "ngl", "reported_repeating", "mapped_repeating", "output", "pp256", "tg64", "buffer_MiB", "delta_MiB", "peak_degC"),
    )
    records: list[dict] = []
    for row in rows:
        ngl = int(row["ngl"])
        records.append(
            _record(
                experiment="offload",
                model="Qwen3-1.7B",
                backend="cpu" if ngl == 0 else "cuda",
                config={
                    "round": int(row["round"]),
                    "ngl": ngl,
                    "reported_repeating": int(row["reported_repeating"]),
                    "mapped_repeating": int(row["mapped_repeating"]),
                    "output": int(row["output"]),
                    "buffer_MiB": float(row["buffer_MiB"]),
                },
                metrics={
                    "pp256": float(row["pp256"]),
                    "tg64": float(row["tg64"]),
                    "delta_MiB": float(row["delta_MiB"]),
                    "peak_degC": float(row["peak_degC"]),
                },
                round_no=int(row["round"]),
            )
        )
    return records


def _kv_summary_file(path: Path) -> list[dict]:
    rows = read_csv_records(path, ("tokens", "kv", "ttft_ms", "ttft_sd", "pp", "pp_sd", "tg", "tg_sd"))
    return [
        _record(
            experiment="kv",
            model="Qwen3-1.7B",
            backend="cuda",
            config={"table": "summary", "tokens": int(row["tokens"]), "kv": row["kv"].strip().lower()},
            metrics={key: float(row[key]) for key in ("ttft_ms", "ttft_sd", "pp", "pp_sd", "tg", "tg_sd")},
            round_no=None,
        )
        for row in rows
    ]


def _kv_capacity_file(path: Path) -> list[dict]:
    rows = read_csv_records(path, ("input_budget", "requested_ctx", "allocated_cells", "format", "kv_MiB"))
    return [
        _record(
            experiment="kv",
            model="Qwen3-1.7B",
            backend="cuda",
            config={
                "table": "capacity",
                "input_budget": int(row["input_budget"]),
                "requested_ctx": int(row["requested_ctx"]),
                "allocated_cells": int(row["allocated_cells"]),
                "format": row["format"].strip().lower(),
            },
            metrics={"kv_MiB": float(row["kv_MiB"])},
            round_no=None,
        )
        for row in rows
    ]


def _scale_file(path: Path) -> list[dict]:
    rows = read_csv_records(
        path,
        ("size", "round", "offload", "tokens", "ttft_ms", "prompt_ts", "decode_ts", "session_gpu_delta_MiB"),
    )
    return [
        _record(
            experiment="scale",
            model=f"Qwen3-{row['size'].strip()}",
            backend="cuda",
            config={
                "size": row["size"].strip(),
                "round": int(row["round"]),
                "offload": row["offload"].strip(),
                "tokens": int(row["tokens"]),
            },
            metrics={
                "ttft_ms": float(row["ttft_ms"]),
                "prompt_ts": float(row["prompt_ts"]),
                "decode_ts": float(row["decode_ts"]),
                "session_gpu_delta_MiB": float(row["session_gpu_delta_MiB"]),
            },
            round_no=int(row["round"]),
        )
        for row in rows
    ]


def _experiment_files(root: Path, spec) -> tuple[list[tuple[Path, callable]], list[dict]]:
    """返回该实验需索引的 (文件, 解析器) 列表；解析错误逐文件记录。"""
    dir_path = discover_experiment_dir(root, spec)
    files: list[tuple[Path, callable]] = []
    errors: list[dict] = []
    if dir_path is None:
        return files, errors
    if spec.key == "quant":
        for precision in _QUANT_PRECISIONS:
            for backend in ("cpu", "gpu"):
                files.append((dir_path / f"{precision}-{backend}.json", _quant_file))
    elif spec.key == "threads":
        files.append((dir_path / "runs.csv", _threads_file))
    elif spec.key == "backends":
        files.append((dir_path / "runs.csv", _backends_file))
    elif spec.key == "offload":
        files.append((dir_path / "runs.csv", _offload_file))
    elif spec.key == "kv":
        files.append((dir_path / "summary.csv", _kv_summary_file))
        files.append((dir_path / "capacity.csv", _kv_capacity_file))
    elif spec.key == "scale":
        files.append((dir_path / "runs.csv", _scale_file))
    existing: list[tuple[Path, callable]] = []
    for path, parser in files:
        if path.is_file():
            existing.append((path, parser))
    return existing, errors


def collect_sources(root: Path) -> tuple[list[tuple[Path, list[dict]]], list[str], list[dict]]:
    """读取六组可索引文件并生成规范化记录；缺失实验与解析错误分别返回。"""
    root = Path(root)
    sources: list[tuple[Path, list[dict]]] = []
    missing: list[str] = []
    errors: list[dict] = []
    for spec in EXPERIMENTS:
        dir_path = discover_experiment_dir(root, spec)
        if dir_path is None:
            missing.append(spec.key)
            continue
        files, _ = _experiment_files(root, spec)
        if not files:
            missing.append(spec.key)
            continue
        for path, parser in files:
            try:
                records = parser(path)
                if not records:
                    raise ValueError("未解析出任何记录")
                sources.append((path, records))
            except (DashboardDataError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                errors.append(
                    {
                        "experiment": spec.key,
                        "path": relative_to_root(path, root),
                        "message": str(exc),
                    }
                )
    return sources, missing, errors


def sync_index(root: Path | str, cache_dir: Path | str | None = None) -> dict:
    """增量同步六组归档文件到本地 SQLite；重复导入不增行，文件更新替换对应记录。"""
    root = Path(root).expanduser().resolve()
    conn = connect(cache_dir)
    try:
        sources, missing, errors = collect_sources(root)
        stored_root = _meta_get(conn, "data_root")
        if stored_root != str(root):
            conn.execute("DELETE FROM runs")
            _meta_set(conn, "data_root", str(root))

        inserted = 0
        replaced_sources = 0
        unchanged_sources = 0
        current_sources: set[str] = set()
        now = datetime.now().astimezone().isoformat(timespec="seconds")

        for path, records in sources:
            rel = relative_to_root(path, root)
            current_sources.add(rel)
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            existing = conn.execute(
                "SELECT file_hash, COUNT(*) AS n FROM runs WHERE source = ? GROUP BY file_hash",
                (rel,),
            ).fetchall()
            if len(existing) == 1 and existing[0]["file_hash"] == file_hash and int(existing[0]["n"]) == len(records):
                unchanged_sources += 1
                continue
            had_rows = conn.execute("SELECT 1 FROM runs WHERE source = ? LIMIT 1", (rel,)).fetchone() is not None
            conn.execute("DELETE FROM runs WHERE source = ?", (rel,))
            for record_no, record in enumerate(records):
                unique_key = hashlib.sha256(f"{rel}|{file_hash}|{record_no}".encode("utf-8")).hexdigest()
                conn.execute(
                    "INSERT INTO runs(unique_key, experiment, model, backend, config_json, metrics_json, "
                    "source, round, record_no, file_hash, relative_path, imported_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        unique_key,
                        record["experiment"],
                        record["model"],
                        record["backend"],
                        json.dumps(record["config"], ensure_ascii=False, sort_keys=True, allow_nan=False),
                        json.dumps(record["metrics"], ensure_ascii=False, sort_keys=True, allow_nan=False),
                        rel,
                        record["round"],
                        record_no,
                        file_hash,
                        rel,
                        now,
                    ),
                )
                inserted += 1
            if had_rows:
                replaced_sources += 1

        existing_sources = [row["source"] for row in conn.execute("SELECT DISTINCT source FROM runs")]
        stale = [source for source in existing_sources if source not in current_sources]
        removed = 0
        for source in stale:
            removed += int(conn.execute("SELECT COUNT(*) AS n FROM runs WHERE source = ?", (source,)).fetchone()["n"])
            conn.execute("DELETE FROM runs WHERE source = ?", (source,))

        _meta_set(conn, "last_sync", now)
        conn.commit()
        total = int(conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"])
        return {
            "ok": True,
            "db_path": str(db_path(cache_dir)),
            "data_root": str(root),
            "total": total,
            "inserted": inserted,
            "replaced_sources": replaced_sources,
            "unchanged_sources": unchanged_sources,
            "removed": removed,
            "missing_experiments": missing,
            "errors": errors,
            "last_sync": now,
        }
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {key: row[key] for key in row.keys()}


def query_records(
    conn: sqlite3.Connection,
    *,
    experiment: str | None = None,
    model: str | None = None,
    backend: str | None = None,
    text: str | None = None,
) -> list[dict]:
    clauses: list[str] = []
    params: list[object] = []
    if experiment:
        clauses.append("experiment = ?")
        params.append(experiment)
    if model:
        clauses.append("model = ?")
        params.append(model)
    if backend:
        clauses.append("backend = ?")
        params.append(backend)
    if text and text.strip():
        pattern = f"%{text.strip()}%"
        clauses.append("(source LIKE ? OR config_json LIKE ? OR metrics_json LIKE ? OR IFNULL(model,'') LIKE ?)")
        params.extend([pattern, pattern, pattern, pattern])
    sql = "SELECT * FROM runs"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += (
        " ORDER BY CASE experiment"
        " WHEN 'quant' THEN 1 WHEN 'threads' THEN 2 WHEN 'backends' THEN 3"
        " WHEN 'offload' THEN 4 WHEN 'kv' THEN 5 WHEN 'scale' THEN 6 ELSE 99 END,"
        " source, record_no"
    )
    return [_row_to_dict(row) for row in conn.execute(sql, params).fetchall()]


def distinct_values(conn: sqlite3.Connection, column: str) -> list[str]:
    if column not in {"experiment", "model", "backend"}:
        raise ValueError(f"不允许的筛选列：{column}")
    rows = conn.execute(
        f"SELECT DISTINCT {column} AS value FROM runs WHERE {column} IS NOT NULL ORDER BY {column}"
    ).fetchall()
    return [str(row["value"]) for row in rows]


def records_by_ids(conn: sqlite3.Connection, ids: list[int]) -> list[dict]:
    if not ids:
        return []
    marks = ",".join("?" for _ in ids)
    rows = conn.execute(f"SELECT * FROM runs WHERE id IN ({marks})", [int(i) for i in ids]).fetchall()
    by_id = {int(row["id"]): _row_to_dict(row) for row in rows}
    return [by_id[int(i)] for i in ids if int(i) in by_id]


def export_csv(rows: list[dict]) -> bytes:
    """把索引记录导出为 UTF-8（带 BOM，Excel 可直接打开）CSV。"""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(EXPORT_COLUMNS)
    for row in rows:
        writer.writerow([row.get(column, "") for column in EXPORT_COLUMNS])
    return buffer.getvalue().encode("utf-8-sig")


def parse_json_fields(row: dict) -> dict:
    """把索引行中的 config_json / metrics_json 解析为对象，便于页面展示。"""
    parsed = dict(row)
    for field in ("config_json", "metrics_json"):
        try:
            parsed[field.replace("_json", "")] = json.loads(row.get(field) or "{}")
        except json.JSONDecodeError:
            parsed[field.replace("_json", "")] = {}
    return parsed


def reset_index(cache_dir: Path | str | None = None) -> None:
    """仅供测试与手动重建：删除本地索引库。"""
    path = db_path(cache_dir)
    if path.exists():
        path.unlink()