"""组员一共享接口 optimizer.api.recommend 的适配层。

真实模式只做进程内 Python 调用；模拟预览只在用户显式选择后返回任务书共享样例，
绝不在真实接口失败后回退到模拟数据。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

SHARED_SAMPLE_REQUEST = {"version": 1, "objective": "decode", "budget_mib": 1400}
SHARED_SAMPLE_RESPONSE = {
    "version": 1,
    "ok": True,
    "config": {
        "model": "Qwen3-1.7B",
        "weight": "Q4_K_M",
        "backend": "cuda",
        "threads": 8,
        "ngl": 24,
    },
    "metrics": {"pp256": 2097.550, "tg64": 60.246, "gpu_delta_mib": 1381},
    "source": "offload-20261220-200939/runs.csv",
    "reason": "在 1400 MiB 预算内，24 层的平均生成吞吐最高。",
}

ERROR_SUGGESTIONS = {
    "INVALID_REQUEST": (
        "检查请求：version 必须为整数 1；objective 为 prompt、decode、balanced 之一；"
        "budget_mib 必须是非负整数（不接受负数、布尔、浮点、字符串、缺字段或未知字段）。"
    ),
    "DATA_MISSING": (
        "确认数据源指向资料仓库的 data/ 目录（不是其父目录），"
        "并检查 offload-20261220-200939/runs.csv 是否存在。"
    ),
    "DATA_INVALID": (
        "检查 offload-20261220-200939/runs.csv 是否完整：九档 0/4/8/12/16/20/24/28/29 × 两轮共 18 行，"
        "无缺轮、重复轮次或非法数值。"
    ),
    "OPTIMIZER_UNAVAILABLE": (
        "当前环境未能导入 optimizer.api.recommend。请确认 PYTHONPATH 指向核心仓库的 course-qwen，"
        "或先合并组员一接口 PR；界面仍可显式切换到“模拟预览”查看共享样例，但不会启动推理。"
    ),
    "OPTIMIZER_ERROR": "调用真实接口时发生异常，请查看错误信息并确认 optimizer 模块与数据文件状态。",
}


def suggestion_for(code: str | None) -> str:
    return ERROR_SUGGESTIONS.get(str(code or ""), "请检查请求与数据源后重试。")


def _course_qwen_dir() -> Path:
    # services/optimizer_adapter.py -> dashboard -> course-qwen
    return Path(__file__).resolve().parents[2]


def load_recommend():
    """尝试导入共享接口；当前 PYTHONPATH 不可用时补充 dashboard 同级的 course-qwen。"""
    try:
        from optimizer.api import recommend  # type: ignore
        return recommend
    except Exception as first_error:
        course_qwen = _course_qwen_dir()
        if (course_qwen / "optimizer" / "api.py").is_file():
            text = str(course_qwen)
            if text not in sys.path:
                sys.path.insert(0, text)
            try:
                from optimizer.api import recommend  # type: ignore
                return recommend
            except Exception as second_error:
                raise second_error from first_error
        raise first_error


def availability() -> dict:
    try:
        load_recommend()
        return {"available": True, "message": "optimizer.api.recommend 已可导入"}
    except Exception as exc:  # 模块缺失、路径错误或内部导入错误都只报告不可用
        return {
            "available": False,
            "message": f"optimizer 模块未安装或无法导入：{type(exc).__name__}: {exc}",
        }


def _error_envelope(mode: str, code: str, message: str) -> dict:
    return {
        "mode": mode,
        "ok": False,
        "result": None,
        "error": {"code": code, "message": message},
        "suggestion": suggestion_for(code),
    }


def call_recommend(request: dict, data_root: Path | str) -> dict:
    """调用真实接口并返回统一信封：{mode, ok, result, error, suggestion}。"""
    try:
        recommend = load_recommend()
    except Exception as exc:
        return _error_envelope(
            "unavailable",
            "OPTIMIZER_UNAVAILABLE",
            f"optimizer 模块未安装或无法导入：{type(exc).__name__}: {exc}",
        )
    try:
        result = recommend(request, data_root=Path(data_root))
    except Exception as exc:
        return _error_envelope("real", "OPTIMIZER_ERROR", f"调用 recommend 失败：{exc}")
    if not isinstance(result, dict):
        return _error_envelope("real", "OPTIMIZER_ERROR", "recommend 返回值不是 JSON 对象")
    if result.get("ok") is True:
        return {
            "mode": "real",
            "ok": True,
            "result": result,
            "error": None,
            "suggestion": "",
        }
    error = result.get("error") if isinstance(result.get("error"), dict) else {}
    code = str(error.get("code") or "UNKNOWN_ERROR")
    message = str(error.get("message") or "真实接口返回失败，未提供错误信息")
    envelope = _error_envelope("real", code, message)
    envelope["result"] = result
    return envelope


def simulation_payload() -> dict:
    """返回任务书共享样例的副本，页面必须显式标注“模拟预览”。"""
    return {
        "mode": "simulated",
        "ok": True,
        "label": "模拟预览（共享样例，非实时推荐）",
        "request": copy.deepcopy(SHARED_SAMPLE_REQUEST),
        "result": copy.deepcopy(SHARED_SAMPLE_RESPONSE),
    }