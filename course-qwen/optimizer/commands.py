"""实验四基准命令预览（只构造参数列表，绝不执行外部程序）。"""

from __future__ import annotations

BENCH_EXECUTABLE = "cuda124/llama-bench.exe"
BENCH_MODEL = "gguf17/Q4_K_M.gguf"
DEFAULT_THREADS = 8
DEFAULT_PROMPT_TOKENS = 256
DEFAULT_GEN_TOKENS = 64
DEFAULT_REPETITIONS = 3


def build_bench_command(
    ngl: int,
    *,
    threads: int = DEFAULT_THREADS,
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    repetitions: int = DEFAULT_REPETITIONS,
    executable: str = BENCH_EXECUTABLE,
    model: str = BENCH_MODEL,
) -> list[str]:
    """返回与实验四同口径的 llama-bench 参数列表。

    24 层示例对应::

        cuda124/llama-bench.exe -m gguf17/Q4_K_M.gguf -dev CUDA0 -ngl 24
            -t 8 -p 256 -n 64 -r 3 -o json

    0 层显式使用 ``-dev none -ngl 0``。返回值仅为列表，不拼接 shell 字符串。
    """
    if type(ngl) is not int or not 0 <= ngl <= 29:
        raise ValueError("ngl 应为 0 到 29 的整数")
    for name, value in (
        ("threads", threads),
        ("prompt_tokens", prompt_tokens),
        ("gen_tokens", gen_tokens),
        ("repetitions", repetitions),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 应为正整数")
    if not executable or not model:
        raise ValueError("executable 与 model 不能为空")
    device = "none" if ngl == 0 else "CUDA0"
    return [
        executable,
        "-m",
        model,
        "-dev",
        device,
        "-ngl",
        str(ngl),
        "-t",
        str(threads),
        "-p",
        str(prompt_tokens),
        "-n",
        str(gen_tokens),
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]
