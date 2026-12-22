"""Validate the paired data/ and analysis/optimizer/roofline/ archive."""
import json
import math
from pathlib import Path
from statistics import median

LABELS = {
    "read": "CPU 读取", "copy": "CPU 复制", "write": "CPU 写入",
    "vram_read": "显存读取", "vram_copy": "显存复制", "vram_write": "显存写入",
    "pcie_h2d_pinned": "主机 → GPU", "pcie_d2h_pinned": "GPU → 主机",
}


def positive(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError("指标应为有限正数")
    return x


def load(root):
    root = Path(root).resolve()
    folder = root.parent / "analysis/optimizer/roofline"
    if root.name != "data" or not root.is_dir():
        raise ValueError("请选择与 analysis 同级的 data 目录")
    raw = json.loads((folder / "bandwidth_raw.json").read_text(encoding="utf8"))
    model = json.loads((folder / "roofline_model.json").read_text(encoding="utf8"))
    if raw["gpu"]["validation"] != "passed" or not raw["cpu"]["ok"]:
        raise ValueError("原始测量未通过校验")
    rates = {}
    for row in raw["cpu"]["results"] + raw["gpu"]["results"]:
        name = row["pattern"].split()[0]
        times = row["timings_s"]
        if name in rates or len(times) != raw["repeats"] or not times:
            raise ValueError("重复的带宽指标或轮次缺失")
        rate = positive(row["bytes_moved"]) / median(map(positive, times)) / 1e9
        if abs(rate - positive(row["bandwidth_gbps"])) > 0.001:
            raise ValueError("计时与带宽不一致")
        rates[name] = round(rate, 3)
    if rates.keys() != LABELS.keys():
        raise ValueError("需要八项带宽记录")
    peaks = model["peaks"]
    peak = positive(peaks["gpu"]["flops_tflops"])
    if rates["read"] != peaks["cpu"]["bandwidth_gbps"] or rates["vram_read"] != peaks["gpu"]["bandwidth_gbps"]:
        raise ValueError("Roofline 输入与原始带宽不匹配，请重新建模")
    rows = model["results"]
    expected = {(b, p) for b in ("cpu", "cuda", "vulkan") for p in ("pp256", "tg64")}
    if len(rows) != 6 or {(r["backend"], r["phase"]) for r in rows} != expected:
        raise ValueError("缺少后端或阶段")
    for row in rows:
        for key in ("arithmetic_intensity", "observed_tokens_s", "roofline_ceiling_tokens_s",
                    "achieved_effective_flops_tflops", "percent_of_ceiling"):
            positive(row[key])
    return rates, peak, rows, raw["repeats"], model["code_commit"]
