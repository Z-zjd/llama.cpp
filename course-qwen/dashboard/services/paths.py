"""数据目录发现：只识别六组正式实验与环境预实验的已知结构。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    dir_name: str
    prefix: str
    number: int
    title: str
    short_title: str


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("quant", "quant-20261220-194812", "quant", 1, "实验一 · 量化精度与质量", "量化精度"),
    ExperimentSpec("threads", "threads-20261220-195526", "threads", 2, "实验二 · CPU 多线程优化", "CPU 多线程"),
    ExperimentSpec("backends", "backends-20261220-200541", "backends", 3, "实验三 · 三后端对比", "三后端对比"),
    ExperimentSpec("offload", "offload-20261220-200939", "offload", 4, "实验四 · CUDA 卸载层数", "CUDA 卸载层数"),
    ExperimentSpec("kv", "kv-20261220-201622", "kv", 5, "实验五 · 上下文与 KV 缓存", "上下文与 KV 缓存"),
    ExperimentSpec("scale", "scale-20261220-204428", "scale", 6, "实验六 · 模型规模对照", "模型规模"),
)
EXPERIMENT_BY_KEY = {spec.key: spec for spec in EXPERIMENTS}
PRE_EXPERIMENT_DIR = "20261216-195346"
_PREFIX_PATTERNS = {
    spec.key: re.compile(rf"^{re.escape(spec.prefix)}-\d{{8}}-\d{{6}}$") for spec in EXPERIMENTS
}


def normalize_root(value: str | Path) -> Path:
    """把用户输入或环境变量转换为绝对路径，不要求路径已经存在。"""
    return Path(str(value).strip().strip('"').strip("'")).expanduser().resolve()


def resolve_data_root(
    explicit: str | Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path | None:
    """按显式参数 → QWEN_DATA_ROOT → 仓库相对位置 的顺序解析数据目录。

    没有找到任何目录时返回 None，由页面展示可读提示，而不是猜测或写入。
    """
    env = os.environ if environ is None else environ
    if explicit is not None and str(explicit).strip():
        return normalize_root(explicit)
    env_value = str(env.get("QWEN_DATA_ROOT", "")).strip()
    if env_value:
        return normalize_root(env_value)

    here = Path(__file__).resolve()
    candidates: list[Path] = []
    for parent in list(here.parents)[:6]:
        candidates.append(parent / "Qwen3-Inference-Optimization-Docs" / "data")
        candidates.append(parent / "data")
    cwd = Path.cwd().resolve()
    for parent in [cwd, *list(cwd.parents)[:4]]:
        candidates.append(parent / "Qwen3-Inference-Optimization-Docs" / "data")

    seen: set[Path] = set()
    unique: list[Path] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    for candidate in unique:
        if candidate.is_dir() and any((candidate / spec.dir_name).is_dir() for spec in EXPERIMENTS):
            return candidate
    for candidate in unique:
        if candidate.is_dir():
            return candidate
    return None


def discover_experiment_dir(root: Path | None, spec: ExperimentSpec) -> Path | None:
    """优先返回任务书给定目录名；不存在时接受同前缀的时间戳目录。"""
    if root is None:
        return None
    root = Path(root)
    exact = root / spec.dir_name
    if exact.is_dir():
        return exact
    if root.is_dir():
        matches = sorted(
            item for item in root.iterdir()
            if item.is_dir() and _PREFIX_PATTERNS[spec.key].match(item.name)
        )
        if matches:
            return matches[-1]
    return None


def expected_experiment_dir(root: Path | None, spec: ExperimentSpec) -> Path:
    base = Path(root) if root is not None else Path("<data_root>")
    return base / spec.dir_name


def discover_pre_experiment_dir(root: Path | None) -> Path | None:
    if root is None:
        return None
    path = Path(root) / PRE_EXPERIMENT_DIR
    return path if path.is_dir() else None


def scan_experiments(root: Path | None) -> list[dict]:
    """仅扫描六个已知实验结构，返回可用性与预期路径。"""
    entries: list[dict] = []
    for spec in EXPERIMENTS:
        found = discover_experiment_dir(root, spec) if root is not None else None
        entries.append(
            {
                "spec": spec,
                "path": found,
                "exists": found is not None,
                "expected_path": expected_experiment_dir(root, spec),
            }
        )
    return entries


def relative_to_root(path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return path.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return path.name