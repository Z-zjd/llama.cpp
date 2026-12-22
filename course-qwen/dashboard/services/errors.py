"""数据缺失与数据损坏错误，携带文件位置与可执行的恢复提示。"""

from __future__ import annotations

from pathlib import Path

DEFAULT_MISSING_HINT = (
    "请确认数据源指向资料仓库 data/ 目录，并检查该实验目录是否已完整复制；"
    "本平台只读，不会修改或补写归档数据。"
)
DEFAULT_INVALID_HINT = (
    "请从资料仓库重新获取对应原始文件，核对表头、列数与记录完整性；"
    "不要手工改动归档数据，也不要将缺失值当作 0。"
)


class DashboardDataError(Exception):
    """平台数据读取错误的基类。"""

    def __init__(self, message: str, *, path: Path | str | None = None, hint: str = ""):
        super().__init__(message)
        self.message = str(message)
        self.path = Path(path) if path is not None else None
        self.hint = hint or DEFAULT_MISSING_HINT


class DataMissing(DashboardDataError):
    """所需文件或目录不存在。"""

    def __init__(self, message: str, *, path: Path | str | None = None, hint: str = ""):
        super().__init__(message, path=path, hint=hint or DEFAULT_MISSING_HINT)


class DataInvalid(DashboardDataError):
    """数据文件结构或数值不符合口径。"""

    def __init__(self, message: str, *, path: Path | str | None = None, hint: str = ""):
        super().__init__(message, path=path, hint=hint or DEFAULT_INVALID_HINT)