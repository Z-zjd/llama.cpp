"""环境预实验 20261216-195346：单独展示，绝不混入六组正式实验。"""

from __future__ import annotations

import math
from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import read_json, read_text
from .paths import PRE_EXPERIMENT_DIR, discover_pre_experiment_dir


def _extract(path: Path) -> dict:
    if not path.is_file():
        raise DataMissing(f"缺少预实验文件：{path.name}", path=path)
    items = read_json(path)
    if not isinstance(items, list) or len(items) != 2:
        raise DataInvalid(f"{path.name} 应包含输入与生成两条记录", path=path)
    prompt = gen = None
    for item in items:
        if not isinstance(item, dict):
            raise DataInvalid(f"{path.name} 记录不是对象", path=path)
        n_prompt = item.get("n_prompt")
        n_gen = item.get("n_gen")
        avg_ts = item.get("avg_ts")
        if not isinstance(avg_ts, (int, float)) or isinstance(avg_ts, bool) or not math.isfinite(avg_ts) or avg_ts <= 0:
            raise DataInvalid(f"{path.name} 的 avg_ts 无效", path=path)
        if n_prompt and not n_gen:
            prompt = item
        elif n_gen and not n_prompt:
            gen = item
    if prompt is None or gen is None:
        raise DataInvalid(f"{path.name} 缺少输入或生成阶段", path=path)
    return {
        "pp256": float(prompt["avg_ts"]),
        "tg64": float(gen["avg_ts"]),
        "model_filename": str(gen.get("model_filename", "")),
        "model_type": str(gen.get("model_type", "")),
        "backends": str(gen.get("backends", "")),
        "n_threads": gen.get("n_threads"),
        "n_gpu_layers": gen.get("n_gpu_layers"),
        "build_commit": str(gen.get("build_commit", "")),
    }


def load(root: Path) -> dict:
    dir_path = discover_pre_experiment_dir(root)
    if dir_path is None:
        raise DataMissing(
            f"未找到预实验目录：{PRE_EXPERIMENT_DIR}",
            path=(Path(root) if root is not None else Path("<data_root>")) / PRE_EXPERIMENT_DIR,
        )
    cpu = _extract(dir_path / "cpu.json")
    gpu = _extract(dir_path / "gpu.json")
    readme = ""
    readme_path = dir_path / "README.md"
    if readme_path.is_file():
        readme = read_text(readme_path)
    return {
        "dir": dir_path,
        "rows": [
            {"backend": "CPU", "label": "Ryzen 7 7745HX · CPU", **cpu},
            {"backend": "Vulkan GPU", "label": "RTX 4060 Laptop · Vulkan", **gpu},
        ],
        "readme": readme.strip(),
        "files_used": ["cpu.json", "gpu.json", "README.md"],
        "note": "环境预实验使用 Qwen3-0.6B Q8_0，仅用于验证运行环境，不属于六组正式实验。",
    }