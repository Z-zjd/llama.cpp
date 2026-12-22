"""本机资源监控：psutil 读取 CPU/内存，nvidia-smi 读取 GPU；不可用时明确降级。"""

from __future__ import annotations

import subprocess
from datetime import datetime
from typing import Callable

import psutil

DEFAULT_TIMEOUT_S = 3.0
DEFAULT_REFRESH_S = 5
GPU_UNAVAILABLE_PREFIX = "GPU 监控不可用"
NVIDIA_SMI_ARGS = [
    "nvidia-smi",
    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
    "--format=csv,noheader,nounits",
]


def collect_system(psutil_module=None) -> dict:
    ps = psutil_module or psutil
    memory = ps.virtual_memory()
    cpu_percent = float(ps.cpu_percent(interval=0.15))
    return {
        "cpu_percent": cpu_percent,
        "cpu_count_logical": ps.cpu_count(logical=True),
        "cpu_count_physical": ps.cpu_count(logical=False),
        "memory_total_mib": memory.total / (1024 * 1024),
        "memory_used_mib": memory.used / (1024 * 1024),
        "memory_available_mib": memory.available / (1024 * 1024),
        "memory_percent": float(memory.percent),
    }


def _gpu_unavailable(reason: str) -> dict:
    return {"available": False, "gpus": [], "message": f"{GPU_UNAVAILABLE_PREFIX}：{reason}"}


def collect_gpu(timeout: float = DEFAULT_TIMEOUT_S, runner: Callable | None = None) -> dict:
    """调用 nvidia-smi；失败、超时或解析失败都返回 available=False，绝不填 0。"""
    run = runner or subprocess.run
    try:
        proc = run(
            NVIDIA_SMI_ARGS,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return _gpu_unavailable("未找到 nvidia-smi（未安装 NVIDIA 驱动或不在 PATH）")
    except subprocess.TimeoutExpired:
        return _gpu_unavailable(f"nvidia-smi 超过 {timeout:g} 秒未返回")
    except OSError as exc:
        return _gpu_unavailable(f"无法执行 nvidia-smi（{exc}）")

    returncode = getattr(proc, "returncode", 1)
    stdout = getattr(proc, "stdout", "") or ""
    stderr = (getattr(proc, "stderr", "") or "").strip()
    if returncode != 0:
        detail = stderr.splitlines()[-1] if stderr else f"退出码 {returncode}"
        return _gpu_unavailable(f"nvidia-smi 返回错误（{detail}）")
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return _gpu_unavailable("nvidia-smi 无输出")
    gpus: list[dict] = []
    for index, line in enumerate(lines):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            return _gpu_unavailable(f"无法解析第 {index + 1} 行输出：{line}")
        name, util_raw, used_raw, total_raw, temp_raw = parts
        try:
            utilization = float(util_raw)
            memory_used = float(used_raw)
            memory_total = float(total_raw)
        except ValueError:
            return _gpu_unavailable(f"第 {index + 1} 行含非数值字段：{line}")
        try:
            temperature = float(temp_raw)
        except ValueError:
            temperature = None  # N/A 等值不伪装成 0
        gpus.append(
            {
                "index": index,
                "name": name,
                "utilization_gpu_pct": utilization,
                "memory_used_mib": memory_used,
                "memory_total_mib": memory_total,
                "temperature_c": temperature,
            }
        )
    return {"available": True, "gpus": gpus, "message": ""}


def collect_snapshot(timeout: float = DEFAULT_TIMEOUT_S, runner: Callable | None = None) -> dict:
    return {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "system": collect_system(),
        "gpu": collect_gpu(timeout=timeout, runner=runner),
    }