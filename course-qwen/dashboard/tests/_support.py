"""测试共享工具：定位只读数据目录与 dashboard 模块路径。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parents[1]
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

# dashboard/tests/_support.py -> dashboard -> course-qwen -> llama.cpp -> 父工作目录
WORK_PARENT = Path(__file__).resolve().parents[4]


def data_root() -> Path:
    """优先 QWEN_DATA_ROOT，其次同父目录下资料仓库的 data/。"""
    env = os.environ.get("QWEN_DATA_ROOT", "").strip()
    if env:
        path = Path(env).expanduser().resolve()
        if path.is_dir():
            return path
        raise FileNotFoundError(f"QWEN_DATA_ROOT 不存在：{path}")
    candidate = WORK_PARENT / "Qwen3-Inference-Optimization-Docs" / "data"
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(
        "未找到六组数据目录：请设置 QWEN_DATA_ROOT 指向资料仓库 data/，"
        f"或保证资料仓库位于 {WORK_PARENT}。"
    )