"""Rebuild summary and SVG from archived data without inference."""
import json
import sys
from pathlib import Path
from statistics import median

folder = Path(sys.argv[1])


def read(name):
    return json.loads((folder / name).read_text(encoding="utf8"))


models = read("manifest.json")
lines = ["# Qwen3-1.7B 量化对照", "",
         "速度单位为 token/s，显示三次均值 ± 样本标准差。加速比按同后端 tg64 相对 F16 计算。显存为 GPU 测试期间整卡峰值减前四次采样中位数，单位 MiB。", "",
         "|精度|MiB|节省|后端|pp256|tg64|生成加速|显存增量|答对/16|",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
base = {}
bars = []
for fmt, meta in models.items():
    score = sum(a["correct"] for a in read(fmt + "-quiz.json"))
    for backend in ["cpu", "gpu"]:
        stem = fmt + "-" + backend
        pp, tg = read(stem + ".json")
        assert pp["n_prompt"] == 256 and tg["n_gen"] == 64
        value = tg["avg_ts"]
        bars.append((fmt, backend, value))
        base.setdefault(backend, value)
        mem = [int(s.split(",")[-1]) for s in (folder / (stem + ".csv")).read_text().splitlines() if s.strip()]
        peak = str(round(max(mem) - median(mem[:4]))) if backend == "gpu" else "—"
        saved = 1 - meta["bytes"] / models["F16"]["bytes"]
        rates = "|".join(f'{r["avg_ts"]:.2f} ± {r["stddev_ts"]:.2f}' for r in [pp, tg])
        quiz = str(score) if backend == "gpu" else "—"
        lines.append(f'|{fmt}|{meta["bytes"]/2**20:.1f}|{saved:.1%}|{backend}|{rates}|{value/base[backend]:.2f}×|{peak}|{quiz}|')
lines += ["", "![生成速度对比](tg64.svg)", "", "小测仅在 Vulkan 后端运行。严格数字匹配，附带解释或单位也计为错误。"]
(folder / "summary.md").write_text("\n".join(lines), encoding="utf8")
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="480" font-family="Arial" font-size="16" fill="#15304a">',
       '<rect width="100%" height="100%" fill="white"/><text x="24" y="36" font-size="22">Qwen3-1.7B / tg64 · tokens/s</text>']
for i, (fmt, backend, value) in enumerate(bars):
    y = 65 + i*40
    w = 490*value/max(b[2] for b in bars)
    fill = "#1962ae" if backend == "cpu" else "#008479"
    svg.append(f'<text x="24" y="{y+16}">{fmt} {backend.upper()}</text><rect x="164" y="{y}" width="{w}" height="21" fill="{fill}"/><text x="{175+w}" y="{y+16}">{value:.2f}</text>')
(folder / "tg64.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf8")
