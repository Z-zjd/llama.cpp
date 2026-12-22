"""实验三：CPU、Vulkan、CUDA 三后端三轮均值与显存中位数。"""

from __future__ import annotations

from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import parse_float, parse_int, read_csv_records, require_non_negative, require_positive
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir
from .stats import mean, median, sample_sd

BACKEND_ORDER = ("cpu", "vulkan", "cuda")
BACKEND_LABELS = {"cpu": "CPU", "vulkan": "Vulkan", "cuda": "CUDA"}
RUN_COLUMNS = ("round", "backend", "pp256", "tg64", "gpu_delta_mib", "gpu_peak_degC")


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["backends"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(f"未找到{spec.title}目录：{spec.dir_name}", path=Path(root) / spec.dir_name)

    runs_path = dir_path / "runs.csv"
    raw = read_csv_records(runs_path, RUN_COLUMNS)
    if len(raw) != 9:
        raise DataInvalid(f"runs.csv 应为 3 个后端 × 3 轮共 9 行，实际 {len(raw)} 行", path=runs_path)

    parsed: list[dict] = []
    seen: set[tuple[int, str]] = set()
    for line_no, row in enumerate(raw, start=2):
        round_no = parse_int(row["round"], "round", path=runs_path, line=line_no)
        backend = row["backend"].strip().lower()
        if backend not in BACKEND_ORDER:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 backend={backend!r} 不在 CPU/Vulkan/CUDA 中", path=runs_path)
        if round_no not in (1, 2, 3):
            raise DataInvalid(f"runs.csv 第 {line_no} 行 round={round_no} 不在 {{1,2,3}} 中", path=runs_path)
        key = (round_no, backend)
        if key in seen:
            raise DataInvalid(f"runs.csv 重复记录：第 {round_no} 轮 {backend}", path=runs_path)
        seen.add(key)
        pp = require_positive(parse_float(row["pp256"], "pp256", path=runs_path, line=line_no), "pp256", path=runs_path, line=line_no)
        tg = require_positive(parse_float(row["tg64"], "tg64", path=runs_path, line=line_no), "tg64", path=runs_path, line=line_no)
        delta = require_non_negative(parse_float(row["gpu_delta_mib"], "gpu_delta_mib", path=runs_path, line=line_no), "gpu_delta_mib", path=runs_path, line=line_no)
        peak = parse_float(row["gpu_peak_degC"], "gpu_peak_degC", path=runs_path, line=line_no)
        parsed.append(
            {
                "round": round_no,
                "backend": backend,
                "pp256": pp,
                "tg64": tg,
                "gpu_delta_mib": delta,
                "gpu_peak_degC": peak,
            }
        )
    if len(seen) != 9:
        raise DataInvalid("runs.csv 未覆盖全部 3 后端 × 3 轮组合", path=runs_path)

    rows: list[dict] = []
    for backend in BACKEND_ORDER:
        items = sorted((item for item in parsed if item["backend"] == backend), key=lambda item: item["round"])
        if len(items) != 3:
            raise DataInvalid(f"后端 {backend} 应有 3 轮记录，实际 {len(items)} 轮", path=runs_path)
        deltas = [item["gpu_delta_mib"] for item in items]
        rows.append(
            {
                "backend": backend,
                "label": BACKEND_LABELS[backend],
                "n": len(items),
                "pp256_mean": mean(item["pp256"] for item in items),
                "pp256_sd": sample_sd(item["pp256"] for item in items),
                "tg64_mean": mean(item["tg64"] for item in items),
                "tg64_sd": sample_sd(item["tg64"] for item in items),
                "gpu_delta_median": None if backend == "cpu" else median(deltas),
                "gpu_delta_raw_median": median(deltas),
                "gpu_delta_min": min(deltas),
                "gpu_delta_max": max(deltas),
                "peak_degC_max": max(item["gpu_peak_degC"] for item in items),
            }
        )
    by_backend = {row["backend"]: row for row in rows}
    cpu = by_backend["cpu"]
    for row in rows:
        row["pp_speedup_vs_cpu"] = row["pp256_mean"] / cpu["pp256_mean"]
        row["tg_speedup_vs_cpu"] = row["tg64_mean"] / cpu["tg64_mean"]

    return {
        "spec": spec,
        "dir": dir_path,
        "rows": rows,
        "raw_rows": parsed,
        "files_used": ["runs.csv"],
        "note": "CPU 组使用 Vulkan 发行包的 CPU 路径（devices=none）；CPU 的整卡显存波动不代表 GPU 卸载。",
    }