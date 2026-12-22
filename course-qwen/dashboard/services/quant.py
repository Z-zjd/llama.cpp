"""实验一：量化精度、文件字节、两阶段吞吐与 16 题小测。"""

from __future__ import annotations

import math
from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import read_json
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir

PRECISIONS = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
BACKENDS = ("cpu", "gpu")
_BACKEND_LABELS = {"cpu": "CPU", "gpu": "GPU（Vulkan）"}


def _measurement_file(dir_path: Path, precision: str, backend: str) -> dict:
    path = dir_path / f"{precision}-{backend}.json"
    if not path.is_file():
        raise DataMissing(f"缺少量化测量文件：{precision}-{backend}.json", path=path)
    items = read_json(path)
    if not isinstance(items, list) or len(items) != 2:
        raise DataInvalid(f"{path.name} 应包含输入与生成两条记录", path=path)
    stages: dict[str, dict] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise DataInvalid(f"{path.name} 第 {index + 1} 条记录不是对象", path=path)
        n_prompt = item.get("n_prompt")
        n_gen = item.get("n_gen")
        if type(n_prompt) is not int or type(n_gen) is not int:
            raise DataInvalid(f"{path.name} 第 {index + 1} 条记录缺少整数 n_prompt/n_gen", path=path)
        if n_prompt > 0 and n_gen == 0:
            stage = "prompt"
        elif n_gen > 0 and n_prompt == 0:
            stage = "gen"
        else:
            raise DataInvalid(
                f"{path.name} 第 {index + 1} 条记录无法按 n_prompt/n_gen 区分阶段", path=path
            )
        if stage in stages:
            raise DataInvalid(f"{path.name} 阶段重复：{stage}", path=path)
        avg_ts = item.get("avg_ts")
        stddev_ts = item.get("stddev_ts", 0.0)
        if not isinstance(avg_ts, (int, float)) or isinstance(avg_ts, bool) or not math.isfinite(avg_ts) or avg_ts <= 0:
            raise DataInvalid(f"{path.name} 阶段 {stage} 的 avg_ts 无效", path=path)
        if not isinstance(stddev_ts, (int, float)) or isinstance(stddev_ts, bool) or not math.isfinite(stddev_ts):
            stddev_ts = 0.0
        stages[stage] = {
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "avg_ts": float(avg_ts),
            "stddev_ts": float(stddev_ts),
            "backends": str(item.get("backends", "")),
            "devices": str(item.get("devices", "")),
            "n_threads": item.get("n_threads"),
            "n_gpu_layers": item.get("n_gpu_layers"),
            "model_type": str(item.get("model_type", "")),
            "model_filename": str(item.get("model_filename", "")),
            "build_commit": str(item.get("build_commit", "")),
        }
    if set(stages) != {"prompt", "gen"}:
        raise DataInvalid(f"{path.name} 缺少输入或生成阶段记录", path=path)
    return stages


def _load_quiz(dir_path: Path, precision: str) -> list[dict]:
    path = dir_path / f"{precision}-quiz.json"
    if not path.is_file():
        raise DataMissing(f"缺少试题记录：{precision}-quiz.json", path=path)
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise DataInvalid(f"{path.name} 应为非空试题列表", path=path)
    quiz: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise DataInvalid(f"{path.name} 第 {index + 1} 题不是对象", path=path)
        correct = item.get("correct")
        if not isinstance(correct, bool):
            raise DataInvalid(f"{path.name} 第 {index + 1} 题缺少布尔 correct", path=path)
        quiz.append(
            {
                "index": index + 1,
                "question": str(item.get("question", "")),
                "expected": item.get("expected"),
                "output": item.get("output"),
                "correct": correct,
            }
        )
    return quiz


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["quant"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(
            f"未找到{spec.title}目录：{spec.dir_name}",
            path=Path(root) / spec.dir_name,
        )

    manifest_path = dir_path / "manifest.json"
    if not manifest_path.is_file():
        raise DataMissing("缺少量化文件清单 manifest.json", path=manifest_path)
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise DataInvalid("manifest.json 应为精度到文件信息的映射", path=manifest_path)
    for precision in PRECISIONS:
        entry = manifest.get(precision)
        if not isinstance(entry, dict):
            raise DataInvalid(f"manifest.json 缺少精度 {precision}", path=manifest_path)
        size = entry.get("bytes")
        if type(size) is not int or size <= 0:
            raise DataInvalid(f"manifest.json 中 {precision} 的 bytes 应为正整数", path=manifest_path)
        if not isinstance(entry.get("sha256"), str) or not entry.get("sha256"):
            raise DataInvalid(f"manifest.json 中 {precision} 缺少 sha256", path=manifest_path)

    f16_bytes = int(manifest["F16"]["bytes"])
    by_precision_backend: dict[tuple[str, str], dict] = {}
    rows: list[dict] = []
    files_used: list[str] = ["manifest.json"]
    for precision in PRECISIONS:
        file_bytes = int(manifest[precision]["bytes"])
        for backend in BACKENDS:
            stages = _measurement_file(dir_path, precision, backend)
            files_used.append(f"{precision}-{backend}.json")
            row = {
                "precision": precision,
                "backend": backend,
                "backend_label": _BACKEND_LABELS[backend],
                "raw_backends": stages["gen"]["backends"] or stages["prompt"]["backends"],
                "devices": stages["gen"]["devices"] or stages["prompt"]["devices"],
                "pp256": stages["prompt"]["avg_ts"],
                "pp256_sd": stages["prompt"]["stddev_ts"],
                "tg64": stages["gen"]["avg_ts"],
                "tg64_sd": stages["gen"]["stddev_ts"],
                "n_threads": stages["gen"]["n_threads"],
                "n_gpu_layers": stages["gen"]["n_gpu_layers"],
                "model_type": stages["gen"]["model_type"],
                "build_commit": stages["gen"]["build_commit"],
                "file_bytes": file_bytes,
                "file_mib": file_bytes / (1024 * 1024),
                "bytes_saved_pct": (1.0 - file_bytes / f16_bytes) * 100.0,
            }
            by_precision_backend[(precision, backend)] = row
            rows.append(row)

    for row in rows:
        reference = by_precision_backend[("F16", row["backend"])]
        row["pp_speedup_vs_f16"] = row["pp256"] / reference["pp256"]
        row["tg_speedup_vs_f16"] = row["tg64"] / reference["tg64"]

    quiz: dict[str, list[dict]] = {}
    quiz_counts: dict[str, dict] = {}
    for precision in PRECISIONS:
        items = _load_quiz(dir_path, precision)
        files_used.append(f"{precision}-quiz.json")
        quiz[precision] = items
        quiz_counts[precision] = {
            "correct": sum(1 for item in items if item["correct"]),
            "total": len(items),
        }

    return {
        "spec": spec,
        "dir": dir_path,
        "manifest": manifest,
        "rows": rows,
        "quiz": quiz,
        "quiz_counts": quiz_counts,
        "files_used": files_used,
        "model_label": "Qwen3-1.7B（自行转换 F16 → GGUF）",
        "hardware_label": "Ryzen 7 7745HX · RTX 4060 Laptop 8 GB（Vulkan）",
    }