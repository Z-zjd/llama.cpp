"""三人共享接口 v1：实验四显存预算推荐。

函数签名与返回结构见课程资料仓库 analysis/optimizer/plan.md。
本模块不执行外部命令、不写文件、不访问网络；原始数据只读。
"""

from __future__ import annotations

from pathlib import Path

from .dataset import DataInvalid, DataMissing, load_offload_tiers
from .search import OBJECTIVES, recommend_from_tiers

_ALLOWED_FIELDS = frozenset({"version", "objective", "budget_mib"})


def _error(code: str, message: str) -> dict:
    return {"version": 1, "ok": False, "error": {"code": code, "message": message}}


def _validate_request(request: object) -> tuple[dict | None, dict | None]:
    if not isinstance(request, dict):
        return None, _error("INVALID_REQUEST", "请求应为包含 version、objective、budget_mib 的 JSON 对象")
    keys = set(request)
    missing = sorted(_ALLOWED_FIELDS - keys)
    unknown = sorted(keys - _ALLOWED_FIELDS)
    if missing:
        return None, _error("INVALID_REQUEST", "缺少字段：" + "、".join(missing))
    if unknown:
        return None, _error("INVALID_REQUEST", "存在未知字段：" + "、".join(str(k) for k in unknown))

    version = request["version"]
    if type(version) is not int or version != 1:
        return None, _error("INVALID_REQUEST", "接口版本 version 应为整数 1")

    objective = request["objective"]
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        return None, _error(
            "INVALID_REQUEST",
            "优化目标 objective 应为 prompt、decode、balanced 之一",
        )

    budget = request["budget_mib"]
    if type(budget) is not int or budget < 0:
        return None, _error("INVALID_REQUEST", "显存预算应为非负整数")
    return {
        "version": 1,
        "objective": objective,
        "budget_mib": budget,
    }, None


def recommend(request: dict, *, data_root: Path) -> dict:
    """在显存预算内为实验四九档卸载配置给出推荐。

    参数
    ----
    request:
        ``{"version": 1, "objective": "prompt"|"decode"|"balanced", "budget_mib": int}``
    data_root:
        指向资料仓库 ``data/`` 目录，而不是其父目录。
    """
    validated, error = _validate_request(request)
    if error is not None:
        return error
    assert validated is not None
    try:
        root = Path(data_root)
    except TypeError:
        return _error("DATA_INVALID", "data_root 应为目录路径")
    try:
        tiers = load_offload_tiers(root)
    except DataMissing as exc:
        return _error("DATA_MISSING", str(exc))
    except DataInvalid as exc:
        return _error("DATA_INVALID", str(exc))
    except OSError as exc:
        return _error("DATA_MISSING", f"读取卸载数据失败：{exc}")
    try:
        return recommend_from_tiers(tiers, validated["objective"], validated["budget_mib"])
    except ValueError as exc:
        return _error("DATA_INVALID", f"无法生成推荐：{exc}")
