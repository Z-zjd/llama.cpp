"""Verify backend samples; regenerate tables and a paired speedup chart."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median, stdev
import sys
from backends import CONFIG, ORDER, check

data = Path(sys.argv[1])
rates = {(name, k): [] for name in CONFIG for k in range(2)}
memory = {name: [] for name in CONFIG}
rounds = []
for i, order in enumerate(ORDER, 1):
    for name in order:
        stem = f"{i}-{name}"
        rows = json.loads((data / (stem + ".json")).read_bytes())
        check(rows, name)
        log = (data / (stem + ".txt")).read_text(encoding="utf8")
        count = 0 if name == "cpu" else 29
        if f"offloaded {count}/29 layers" not in log:
            raise ValueError(stem)
        pair = []
        for k, r in enumerate(rows):
            v = [(r["n_prompt"] + r["n_gen"]) * 1e9 / x for x in r["samples_ns"]]
            if not all(isclose(a,b,abs_tol=1e-5) for a,b in
                       [(mean(v), r["avg_ts"]), (stdev(v), r["stddev_ts"])]):
                raise ValueError(stem)
            pair.append(round(mean(v), 3))
            rates[name, k].extend(v)
        with (data / (stem + ".csv")).open() as f:
            samples = list(csv.reader(f))
        if len(samples) < 6:
            raise ValueError("Missing GPU telemetry")
        mem = [int(s[1]) for s in samples]
        peak = max(mem) - median(mem[:4])
        memory[name].append(peak)
        rounds.append([i, name, *pair, peak, max(int(s[2]) for s in samples)])
with (data / "runs.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["round","backend","pp256","tg64","gpu_delta_mib","gpu_peak_degC"])
    w.writerows(rounds)
lines = ["# Qwen3-1.7B Q4_K_M · 三后端对照", "",
         "每项为 9 次吞吐均值 ± 样本标准差（token/s）。加速比按同阶段 CPU 均值计算。整卡显存增量取三轮中位数，单位 MiB。", "",
         "|后端|pp256|输入加速|tg64|生成加速|显存增量|",
         "|---|---:|---:|---:|---:|---:|"]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 350" font-family="Arial" font-size="16" fill="#16344c">',
       '<rect width="760" height="350" fill="white"/><text x="28" y="39" font-size="22">Speedup vs. CPU (8 threads)</text>',
       '<text x="480" y="38" fill="#204dc0">pp256</text><text x="595" y="38" fill="#00795c">tg64</text>']
ratios = {key:mean(v)/mean(rates["cpu",key[1]]) for key,v in rates.items()}
for j, name in enumerate(CONFIG):
    label = {"cpu":"CPU","vulkan":"Vulkan","cuda":"CUDA"}[name]
    cols = [label]
    svg.append(f'<text x="28" y="{101+j*91}">{label}</text>')
    for k, color in enumerate(["#204dc0", "#00795c"]):
        v = rates[name,k]
        ratio = ratios[name,k]
        cols += [f"{mean(v):.2f} ± {stdev(v):.2f}", f"{ratio:.2f}×"]
        width = ratio * 530 / max(ratios.values())
        y = 72 + 91*j + k*29
        svg.append(f'<rect x="118" y="{y}" width="{width}" height="22" fill="{color}"/><text x="{130+width}" y="{y+17}">{ratio:.2f}×</text>')
    cols.append(str(median(memory[name])) if name != "cpu" else "—")
    lines.append("|"+"|".join(cols)+"|")
(data / "speedup.svg").write_text("\n".join(svg+["</svg>"]), encoding="utf8")
(data / "summary.md").write_text("\n".join(lines+["","![两阶段加速比](speedup.svg)",""]),encoding="utf8")
