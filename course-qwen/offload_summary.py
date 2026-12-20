"""Rebuild the CUDA layer scan table, plot and measured-budget recommendations."""
import csv
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev
from offload_map import mapping
from offload import FIRST, ORDERS, verify

folder = Path(sys.argv[1])
layers = sorted(FIRST)
samples = {(n, k): [] for n in layers for k in range(2)}
peak = {n: [] for n in layers}
buffers = {}
runs = []
for i, order in enumerate(ORDERS, 1):
    for n in order:
        stem = f"{i}-ngl{n:02}"
        rows = json.loads((folder / (stem + ".json")).read_bytes())
        log = (folder / (stem + ".txt")).read_text(encoding="utf8")
        verify(rows, log, n)
        repeat = int(re.search(r"offloading (\d+) repeating layers", log)[1])
        output = int("offloading output layer" in log)
        devices = mapping((folder / "placement" / f"ngl{n:02}.txt").read_text(), n)
        actual = sum(devices[j] == "CUDA0" for j in range(28))
        if actual + output != n or (repeat != actual and (n, repeat) != (29, 27)):
            raise ValueError(stem)
        size = float(re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+)", log)[1]) if n else 0
        if buffers.setdefault(n, size) != size:
            raise ValueError("Device buffer mismatch")
        pair = []
        for k, r in enumerate(rows):
            v = [(r["n_prompt"]+r["n_gen"])*1e9/x for x in r["samples_ns"]]
            if not all(math.isclose(a,b,abs_tol=1e-5) for a,b in
                       [(mean(v), r["avg_ts"]), (stdev(v), r["stddev_ts"])]):
                raise ValueError(stem)
            samples[n, k].extend(v)
            pair.append(round(mean(v), 3))
        with (folder / (stem + ".csv")).open() as f:
            telemetry = list(csv.reader(f))
        if len(telemetry) < 6:
            raise ValueError("Insufficient telemetry")
        mem = [int(s[1]) for s in telemetry]
        delta = max(mem) - median(mem[:4])
        peak[n].append(delta)
        runs.append([i,n,repeat,actual,output,*pair,size,delta,max(int(s[2]) for s in telemetry)])
with (folder / "runs.csv").open("w",newline="") as f:
    w = csv.writer(f)
    w.writerow(["round","ngl","reported_repeating","mapped_repeating","output","pp256","tg64","buffer_MiB","delta_MiB","peak_degC"])
    w.writerows(runs)

lines = ["# CUDA 卸载层数与推理吞吐", "",
         "速度为六次均值 ± 样本标准差（token/s）。加速比相对同轮组 0 层均值。显存列单位 MiB，取两轮中较大的整卡增量。", "",
         "|层数|pp256|输入加速|tg64|生成加速|设备模型缓冲|显存增量|",
         "|---:|---:|---:|---:|---:|---:|---:|"]
for n in layers:
    cols = [str(n)]
    for k in (0,1):
        v = samples[n,k]
        cols += [f"{mean(v):.2f} ± {stdev(v):.2f}",f"{mean(v)/mean(samples[0,k]):.2f}×"]
    lines.append("|"+"|".join(cols+[f"{buffers[n]:.2f}",str(max(peak[n])) if n else "—"])+"|")
lines += ["", "![两阶段吞吐](throughput.svg)", "", "## 按实测显存增量筛选", "",
          "仅在已测九档中按平均吞吐选择，0 层作为 CPU 备选。观测峰值不能保证后续运行不超预算，实际部署需留余量。", "",
          "|参考增量 MiB|输入最快层数|生成最快层数|","|---:|---:|---:|"]
for budget in [768,1024,1280,1400,1536,2048]:
    valid = [n for n in layers if not n or max(peak[n]) <= budget]
    choices = [max(valid,key=lambda n: mean(samples[n,k])) for k in (0,1)]
    lines.append(f"|{budget}|{choices[0]}|{choices[1]}|")
(folder / "summary.md").write_text("\n".join(lines)+"\n", encoding="utf8")

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 550" font-family="Arial" font-size="14" fill="#20354c">',
       '<rect width="850" height="550" fill="white"/>']
for k, title, color, unit in [(0,"pp256 · prompt", "#2457ae",500),(1,"tg64 · generation","#007968",10)]:
    bottom = 215 + 255*k
    limit = math.ceil(max(mean(samples[n,k]) for n in layers)/unit)*unit
    svg.append(f'<text x="28" y="{bottom-183}" font-size="19">{title} (tokens/s)</text>')
    for tick in range(0,limit+1,unit):
        y = bottom-155*tick/limit
        svg.append(f'<path d="M72 {y} H818" stroke="#deE5ed"/><text text-anchor="end" x="60" y="{y+5}">{tick}</text>')
    pts = []
    for n in layers:
        x = 78+n*25
        y = bottom-155*mean(samples[n,k])/limit
        pts.append(f"{x},{y}")
        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/><text x="{x}" y="{bottom+22}" text-anchor="middle">{n}</text>')
    svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.5"/>')
svg.append('<text x="425" y="531" text-anchor="middle">Layers on GPU</text></svg>')
(folder / "throughput.svg").write_text("\n".join(svg),encoding="utf8")


