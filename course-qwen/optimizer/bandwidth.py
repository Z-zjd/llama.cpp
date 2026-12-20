"""CPU 主存带宽测量（标准库 + ctypes 调用 C 运行库，不依赖 numpy）。

测量三种访问模式：
* copy  : memcpy(dst, src, N)，字节计数按读 N + 写 N = 2N；
* write : memset(dst, 0, N)，字节计数按写 N；
* read  : memcmp(a, b, N)（两块相等缓冲区，强制完整比较），字节计数按读 2N。

工作集默认 256 MiB/缓冲区（双缓冲区共 512 MiB，大于常见 32 MiB L3），
先预热，再多轮重复，报告中位数与最小/最大值。输出 JSON 含字节计数、单位与环境。
注意：这是可复现的主存带宽估计，不是硬件理论峰值；未绑核、未锁频。
GPU 显存与 PCIe 由 `gpu_bandwidth.cu` 在 RTX 4060 实机测量。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

_DEFAULT_WORKING_SET_MIB = 256
_DEFAULT_REPEATS = 5
_DEFAULT_WARMUP = 1


def _load_libc() -> tuple[object, str]:
    candidates: list[str | None]
    if os.name == "nt":
        candidates = ["msvcrt", "ucrtbase", "msvcrt.dll", "ucrtbase.dll"]
    else:
        candidates = [None, "libc.so.6", "libc.dylib"]
    last_error: Exception | None = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            for fn in ("memcpy", "memset", "memcmp"):
                if not hasattr(lib, fn):
                    raise AttributeError(fn)
            lib.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.memcpy.restype = ctypes.c_void_p
            lib.memset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            lib.memset.restype = ctypes.c_void_p
            lib.memcmp.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            lib.memcmp.restype = ctypes.c_int
            return lib, str(name) if name is not None else "process_libc"
        except (OSError, AttributeError) as exc:
            last_error = exc
    raise RuntimeError(f"无法加载 C 运行库：{last_error}")


def _timed(fn, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e9)
    return samples


def _result(pattern: str, bytes_moved: int, samples: list[float]) -> dict:
    median_s = statistics.median(samples)
    return {
        "pattern": pattern,
        "bytes_moved": bytes_moved,
        "timings_s": [round(s, 9) for s in samples],
        "median_s": round(median_s, 9),
        "min_s": round(min(samples), 9),
        "max_s": round(max(samples), 9),
        "bandwidth_gbps": round(bytes_moved / median_s / 1e9, 3),
        "bandwidth_gibps": round(bytes_moved / median_s / (1024 ** 3), 3),
        "bandwidth_gbps_best": round(bytes_moved / min(samples) / 1e9, 3),
        "bandwidth_gbps_worst": round(bytes_moved / max(samples) / 1e9, 3),
    }


def measure_cpu_memory(
    working_set_mib: int = _DEFAULT_WORKING_SET_MIB,
    repeats: int = _DEFAULT_REPEATS,
    warmup: int = _DEFAULT_WARMUP,
) -> dict:
    if type(working_set_mib) is not int or working_set_mib <= 0:
        raise ValueError("working_set_mib 应为正整数")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats 应为正整数")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup 应为非负整数")
    nbytes = working_set_mib * 1024 * 1024
    lib, lib_name = _load_libc()
    buf_a = (ctypes.c_ubyte * nbytes)()
    buf_b = (ctypes.c_ubyte * nbytes)()
    ptr_a = ctypes.c_void_p(ctypes.addressof(buf_a))
    ptr_b = ctypes.c_void_p(ctypes.addressof(buf_b))

    def do_copy() -> None:
        lib.memcpy(ptr_a, ptr_b, nbytes)

    def do_write() -> None:
        lib.memset(ptr_b, 0, nbytes)

    def do_read() -> None:
        # 两块缓冲区均为 0，memcmp 必须读完整个区间才能返回 0。
        rc = lib.memcmp(ptr_a, ptr_b, nbytes)
        if rc != 0:
            raise RuntimeError("memcmp 返回非零，读取测量失效")

    copy_samples = _timed(do_copy, warmup, repeats)
    write_samples = _timed(do_write, warmup, repeats)
    read_samples = _timed(do_read, warmup, repeats)

    return {
        "version": 1,
        "ok": True,
        "device": "cpu_main_memory",
        "method": f"ctypes {lib_name}: memcpy/memset/memcmp",
        "working_set": {
            "buffer_mib": working_set_mib,
            "buffer_bytes": nbytes,
            "buffers": 2,
            "total_footprint_mib": 2 * working_set_mib,
            "note": (
                "默认每块 256 MiB（大于常见 32 MiB L3）；当前每块 "
                f"{working_set_mib} MiB，copy/read 使用两块缓冲区"
            ),
        },
        "warmup": warmup,
        "repeats": repeats,
        "units": "GB/s = 10^9 字节/秒；GiB/s = 2^30 字节/秒；字节计数见 bytes_moved",
        "results": [
            _result("copy (read+write)", 2 * nbytes, copy_samples),
            _result("write", nbytes, write_samples),
            _result("read (two buffers compared)", 2 * nbytes, read_samples),
        ],
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or platform.uname().processor,
            "python": sys.version.split()[0],
            "cpu_count_logical": os.cpu_count(),
            "note": "开发/测量机环境；正式实验需记录 RTX 4060 实验机并标注是否插电、后台负载",
        },
        "notes": [
            "memcmp 读取两块相等缓冲区，字节计数为 2N；memcpy 读 N 写 N，字节计数为 2N；memset 计写 N。",
            "该结果是应用层可复现带宽估计，不等于硬件标称峰值；未固定核心亲和性、未锁定频率。",
            "CPU 主存、GPU 显存与 PCIe 必须分开报告，不得互相替代。",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.bandwidth",
        description="CPU 主存带宽测量（工作集 > 缓存，预热 + 多轮重复）",
    )
    parser.add_argument("--working-set-mib", type=int, default=_DEFAULT_WORKING_SET_MIB,
                        help="单块缓冲区大小 MiB（双缓冲区总占用为其 2 倍）")
    parser.add_argument("--repeats", type=int, default=_DEFAULT_REPEATS, help="每种模式重复轮数")
    parser.add_argument("--warmup", type=int, default=_DEFAULT_WARMUP, help="每种模式预热轮数")
    parser.add_argument("--out", default="", help="可选：把 JSON 写入文件（UTF-8）")
    args = parser.parse_args(argv)
    try:
        result = measure_cpu_memory(args.working_set_mib, args.repeats, args.warmup)
    except (ValueError, RuntimeError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
