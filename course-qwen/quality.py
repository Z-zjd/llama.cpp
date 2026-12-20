"""Small original architecture quiz. Greedy decoding, no thinking, exact numeric answers."""
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import URLError
from prepare import root, formats

questions = [
    ("1 KiB 等于多少字节", 1024),
    ("一个字节有多少位", 8),
    ("无符号8位整数最大值", 255),
    ("4位二进制补码的最小整数", -8),
    ("二进制101101转为十进制", 45),
    ("十六进制2F转为十进制", 47),
    ("32位数据总线每次传输多少字节", 4),
    ("64 KiB缓存每行64字节，共多少行", 1024),
    ("2 GHz处理器每秒有多少亿个周期", 20),
    ("运行100条指令共耗时250周期，平均CPI是多少", 2.5),
    ("地址线共16条，按字节寻址，最大寻址空间为多少KiB", 64),
    ("4 KiB页内偏移需要多少位", 12),
    ("有8个寄存器，编码寄存器编号至少需要几位", 3),
    ("200个FP16权重仅数据占多少字节", 400),
    ("单精度IEEE754浮点数的阶码占几位", 8),
    ("优化前耗时90秒，优化后30秒，加速比是多少", 3),
]
out = Path(sys.argv[1])
opener = build_opener(ProxyHandler({}))
url = "http://127.0.0.1:18179"
for fmt in formats:
    cmd = [root / "runtime/llama-server.exe", "-m", f"gguf17/{fmt}.gguf",
           "-dev", "Vulkan0", "-ngl", "99", "--host", "127.0.0.1", "--port", "18179",
           "--reasoning", "off", "-c", "1024", "-np", "1", "--no-webui"]
    with (out / f"{fmt}.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=root, stderr=log, stdout=log)
        try:
            for _ in range(120):
                if proc.poll() is not None:
                    raise RuntimeError("Server stopped")
                try:
                    with opener.open(url + "/health", timeout=2) as response:
                        break
                except URLError:
                    time.sleep(0.5)
            else:
                raise TimeoutError(fmt)
            answers = []
            for q, answer in questions:
                prompt = "只写最终答案的阿拉伯数字。例如：问：1+2等于多少？答：3。问：" + q + "？答："
                body = {"messages": [{"role": "user", "content": prompt}],
                        "temperature": 0, "seed": 42, "max_tokens": 24}
                req = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
                with opener.open(req, timeout=30) as response:
                    raw = json.load(response)["choices"][0]["message"]["content"].strip()
                ok = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", raw)) and float(raw) == answer
                answers.append(dict(question=q, expected=answer, output=raw, correct=ok))
            (out / (fmt + "-quiz.json")).write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf8")
            print(fmt, sum(x["correct"] for x in answers), flush=True)
        finally:
            proc.terminate()
            proc.wait()

