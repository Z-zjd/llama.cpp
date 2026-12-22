"""实验四：CUDA 卸载层数九档两轮数据与逐层放置核验。"""

from __future__ import annotations

import re
from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import parse_float, parse_int, read_csv_records, require_non_negative, require_positive, read_text
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir
from .stats import mean, sample_sd

OFFLOAD_LEVELS = (0, 4, 8, 12, 16, 20, 24, 28, 29)
ROUNDS = (1, 2)
RUN_COLUMNS = (
    "round", "ngl", "reported_repeating", "mapped_repeating", "output",
    "pp256", "tg64", "buffer_MiB", "delta_MiB", "peak_degC",
)
_LAYER_RE = re.compile(r"layer\s+(\d+)\s+assigned to device\s+(\S+)")


def _load_placement(dir_path: Path, ngl: int) -> dict | None:
    path = dir_path / "placement" / f"ngl{ngl:02d}.txt"
    if not path.is_file():
        return None
    text = read_text(path)
    cuda_layers: list[int] = []
    cpu_layers: list[int] = []
    for match in _LAYER_RE.finditer(text):
        layer = int(match.group(1))
        device = match.group(2).rstrip(",")
        if device == "CUDA0":
            cuda_layers.append(layer)
        elif device == "CPU":
            cpu_layers.append(layer)
    cuda_layers.sort()
    cpu_layers.sort()
    return {
        "file": f"placement/ngl{ngl:02d}.txt",
        "cuda_count": len(cuda_layers),
        "cpu_count": len(cpu_layers),
        "cuda_layers": cuda_layers,
        "cpu_layers": cpu_layers,
        "text": text,
    }


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["offload"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(f"未找到{spec.title}目录：{spec.dir_name}", path=Path(root) / spec.dir_name)

    runs_path = dir_path / "runs.csv"
    raw = read_csv_records(runs_path, RUN_COLUMNS)
    if len(raw) != 18:
        raise DataInvalid(f"runs.csv 应为九档 × 两轮共 18 行，实际 {len(raw)} 行", path=runs_path)

    parsed: list[dict] = []
    seen: set[tuple[int, int]] = set()
    for line_no, row in enumerate(raw, start=2):
        round_no = parse_int(row["round"], "round", path=runs_path, line=line_no)
        ngl = parse_int(row["ngl"], "ngl", path=runs_path, line=line_no)
        if round_no not in ROUNDS:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 round={round_no} 不在 {{1,2}} 中", path=runs_path)
        if ngl not in OFFLOAD_LEVELS:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 ngl={ngl} 不在九档 {OFFLOAD_LEVELS} 中", path=runs_path)
        key = (round_no, ngl)
        if key in seen:
            raise DataInvalid(f"runs.csv 重复记录：第 {round_no} 轮 {ngl} 层", path=runs_path)
        seen.add(key)
        reported = parse_int(row["reported_repeating"], "reported_repeating", path=runs_path, line=line_no)
        mapped = parse_int(row["mapped_repeating"], "mapped_repeating", path=runs_path, line=line_no)
        output = parse_int(row["output"], "output", path=runs_path, line=line_no)
        if reported < 0 or mapped < 0 or output not in (0, 1):
            raise DataInvalid(f"runs.csv 第 {line_no} 行逐层核对字段无效", path=runs_path)
        pp = require_positive(parse_float(row["pp256"], "pp256", path=runs_path, line=line_no), "pp256", path=runs_path, line=line_no)
        tg = require_positive(parse_float(row["tg64"], "tg64", path=runs_path, line=line_no), "tg64", path=runs_path, line=line_no)
        buffer_mib = require_non_negative(parse_float(row["buffer_MiB"], "buffer_MiB", path=runs_path, line=line_no), "buffer_MiB", path=runs_path, line=line_no)
        delta = require_non_negative(parse_float(row["delta_MiB"], "delta_MiB", path=runs_path, line=line_no), "delta_MiB", path=runs_path, line=line_no)
        peak = parse_float(row["peak_degC"], "peak_degC", path=runs_path, line=line_no)
        if mapped + output != ngl:
            raise DataInvalid(
                f"runs.csv 第 {line_no} 行 mapped_repeating({mapped}) + output({output}) ≠ ngl({ngl})",
                path=runs_path,
            )
        parsed.append(
            {
                "round": round_no,
                "ngl": ngl,
                "reported_repeating": reported,
                "mapped_repeating": mapped,
                "output": output,
                "pp256": pp,
                "tg64": tg,
                "buffer_MiB": buffer_mib,
                "delta_MiB": delta,
                "peak_degC": peak,
            }
        )
    if len(seen) != 18:
        raise DataInvalid("runs.csv 未覆盖九档 × 两轮全部组合", path=runs_path)

    tiers: list[dict] = []
    placement_map: dict[int, dict | None] = {}
    for ngl in OFFLOAD_LEVELS:
        items = sorted((item for item in parsed if item["ngl"] == ngl), key=lambda item: item["round"])
        if len(items) != 2:
            raise DataInvalid(f"{ngl} 层应有 2 轮记录，实际 {len(items)} 轮", path=runs_path)
        delta_max = max(item["delta_MiB"] for item in items)
        buffer_max = max(item["buffer_MiB"] for item in items)
        mapped = max(item["mapped_repeating"] for item in items)
        output = max(item["output"] for item in items)
        reported = max(item["reported_repeating"] for item in items)
        placement = _load_placement(dir_path, ngl)
        placement_map[ngl] = placement
        placement_consistent = None
        if placement is not None:
            placement_consistent = placement["cuda_count"] == ngl and placement["cuda_count"] + placement["cpu_count"] == 29
        tiers.append(
            {
                "ngl": ngl,
                "backend": "cpu" if ngl == 0 else "cuda",
                "rounds": 2,
                "pp256_mean": mean(item["pp256"] for item in items),
                "pp256_sd": sample_sd(item["pp256"] for item in items),
                "tg64_mean": mean(item["tg64"] for item in items),
                "tg64_sd": sample_sd(item["tg64"] for item in items),
                "gpu_delta_max": delta_max,
                "budget_delta_mib": 0.0 if ngl == 0 else delta_max,
                "buffer_mib": buffer_max,
                "reported_repeating": reported,
                "mapped_repeating": mapped,
                "output": output,
                "peak_degC_max": max(item["peak_degC"] for item in items),
                "placement": placement,
                "placement_consistent": placement_consistent,
            }
        )

    return {
        "spec": spec,
        "dir": dir_path,
        "tiers": tiers,
        "raw_rows": parsed,
        "placement_map": placement_map,
        "files_used": ["runs.csv"] + [f"placement/ngl{ngl:02d}.txt" for ngl in OFFLOAD_LEVELS],
        "note": (
            "0 层为 CPU 备选：预算口径记 0 MiB，原始两轮整卡最大波动仍保留在数据中，"
            "不把整卡波动视为 GPU 权重卸载；buffer_MiB 不是实测峰值。"
        ),
    }