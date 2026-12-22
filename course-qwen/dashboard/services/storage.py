"""平台本地缓存目录：索引数据库与受控测速输出都写在这里，绝不写回归档。"""

from __future__ import annotations

import os
from pathlib import Path


def default_cache_dir() -> Path:
    """返回用户本地缓存目录，可用 QWEN_DASHBOARD_CACHE_DIR 覆盖。"""
    override = os.environ.get("QWEN_DASHBOARD_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return (Path(base) / "qwen3-dashboard").resolve()
    return (Path.home() / ".cache" / "qwen3-dashboard").resolve()