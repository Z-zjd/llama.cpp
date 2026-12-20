"""Validate and summarize CPU sweeps using only Python's standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from cpu_threads import ORDER, MODEL

folder = Path(sys.argv[1])
groups = {}
runs = []
for i, t in enumerate(ORDER, 1):
    path = folder / f"{i:02d}-t{t}.json"
    rows = json.loads(path.read_bytes())
    pair = []
    if len(rows) != 2:
        raise ValueError(path)
    for r, expected in zip(rows, [(256, 0), (0, 64)]):
        if ((r["n_prompt"], r["n_gen"]) != expected or r["devices"] != "none"
                or r["n_gpu_layers"] != 0 or r["n_threads"] != t
                or r["model_filename"] != MODEL or r["build_commit"] != "e51bee5e5"
                or len(r["samples_ns"]) != 3):
            raise ValueError(path)
        rates = [sum(expected)*1e9/x for x in r["samples_ns"]]
        if not all(math.isclose(a, b, abs_tol=0.00001) for a, b in
                   [(mean(rates), r["avg_ts"]), (stdev(rates), r["stddev_ts"])]):
            raise ValueError(f"Timing mismatch: {path}")
        pair.append(rates)
    runs.append([i, t, *map(mean, pair)])
    if i < len(ORDER):
        for k in range(2):
            groups.setdefault((t, k), []).extend(pair[k])

with (folder / "runs.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "threads", "pp256_tokens_s", "tg64_tokens_s"])
    w.writerows(runs)

threads = sorted(set(ORDER))
table = ["# Qwen3-1.7B Q4_K_M · CPU 线程扫描", "",
         "吞吐单位为 token/s，显示 6 个样本的均值 ± 样本标准差。加速比相对单线程，并行效率为加速比除以线程数。", "",
         "|线程|pp256|加速比|效率|tg64|加速比|效率|",
         "|---:|---:|---:|---:|---:|---:|---:|"]
for t in threads:
    cols = [str(t)]
    for k in range(2):
        samples = groups[t, k]
        speed = mean(samples)/mean(groups[1, k])
        cols.extend([f"{mean(samples):.2f} ± {stdev(samples):.2f}", f"{speed:.2f}×", f"{speed/t:.1%}"])
    table.append("|" + "|".join(cols) + "|")
table += ["", "![相对单线程加速比](speedup.svg)", "", "## 8 线程复测", ""]
for k, name in enumerate(["pp256", "tg64"]):
    a, b, c = [runs[i][k+2] for i in (0, -2, -1)]
    table.append(f"- {name} 两轮均值分别为 {a:.2f} 和 {b:.2f}，末次独立复测 {c:.2f}，相对首轮 {c/a-1:+.1%}。")
(folder / "summary.md").write_text("\n".join(table)+"\n", encoding="utf8")

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420" font-family="Arial" font-size="15" fill="#19334c">',
       '<rect width="800" height="420" fill="white"/><text x="32" y="35" font-size="21">CPU speedup vs. 1 thread</text>',
       '<text x="475" y="35" fill="#1157af">pp256 · prompt</text><text x="625" y="35" fill="#ae450e">tg64 · generation</text>']
scale = math.ceil(max(mean(v)/mean(groups[1,k]) for (t,k),v in groups.items()))+1
for n in range(scale+1):
    y = 352-280*n/scale
    svg.append(f'<path d="M62 {y} H763" stroke="#e1e8ef"/><text x="27" y="{y+5}">{n}×</text>')
for t in threads:
    svg.append(f'<text x="{70+(t-1)*45}" y="378" text-anchor="middle">{t}</text>')
for k, color in enumerate(["#1157af", "#ae450e"]):
    points = []
    for t in threads:
        x = 70+(t-1)*45
        y = 352-280*mean(groups[t,k])/mean(groups[1,k])/scale
        points.append(f"{x},{y}")
        svg.append(f'<circle cx="{x}" cy="{y}" r="{5-k*2}" fill="{color}"/>')
    svg.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
svg.append('<text x="369" y="406">Threads</text></svg>')
(folder / "speedup.svg").write_text("\n".join(svg),encoding="utf8")
