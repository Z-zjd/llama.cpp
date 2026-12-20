"""Offline audit and plots for the CUDA context experiment."""
import csv
import json
from math import isclose, log2
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys
from kv_context import TYPES, LENGTHS

folder = Path(sys.argv[1])
series = {(fmt,n):[] for fmt in TYPES for n in LENGTHS}
mem = {fmt:[] for fmt in TYPES}
kv = {}
# 28 blocks, 8 KV heads, 128 channels; bytes per 32 elements including scale
def mib(fmt,cells):
    return cells*28*8*128*2*{"f16":64,"q8_0":34,"q4_0":18}[fmt]/32/2**20


for fmt in TYPES:
    for i in range(1,4):
        stem = f"{i}-{fmt}"
        log = (folder / (stem+".txt")).read_text(encoding="utf8")
        if not all(k in log for k in ("RTX 4060","29/29 layers","enabled",f"K ({fmt})",f"V ({fmt})","8448 cells")):
            raise ValueError(stem)
        size = float(re.findall(r"llama_kv_cache: size =\s*([\d.]+) MiB",log)[-1])
        if abs(size-mib(fmt,8448)) > .011:
            raise ValueError(size)
        kv[fmt] = size
        with (folder / (stem+".csv")).open() as file:
            used = [int(r[1]) for r in csv.reader(file)]
        mem[fmt].append(max(used)-median(used[:4]))
        rows = [json.loads(line) for line in (folder / (stem+".jsonl")).read_text().splitlines()]
        if sorted(r["input"] for r in rows) != LENGTHS:
            raise ValueError(stem)
        for r in rows:
            n, t = r["input"], r["timings"]
            if (t["prompt_n"] != n or t["cache_n"] or t["predicted_n"] != 64
                    or len(r["output_ids"]) != 64 or r["ttft_ms"] <= 0):
                raise ValueError((stem,n))
            pp = n*1000/t["prompt_ms"]
            tg = 63*1000/t["predicted_ms"]
            if not isclose(pp,t["prompt_per_second"],rel_tol=1e-5) or not isclose(tg,t["predicted_per_second"],rel_tol=1e-5):
                raise ValueError((pp,tg))
            series[fmt,n].append((r["ttft_ms"],pp,tg))

def stats(fmt,n,k):
    v = [x[k] for x in series[fmt,n]]
    return mean(v),stdev(v)

lines = ["# CUDA 上下文测试", "", "## 固定窗口 8448 tokens", "",
         "下表为三轮均值 ± 样本标准差。TTFT 从本机发出请求计至首次收到非空 token ID 列表。", "",
         "|输入 tokens|K/V|TTFT (ms)|输入 token/s|生成 token/s|", "|---:|---|---:|---:|---:|"]
with (folder/"summary.csv").open("w",newline="") as file:
    w = csv.writer(file)
    w.writerow(["tokens","kv","ttft_ms","ttft_sd","pp","pp_sd","tg","tg_sd"])
    for n in LENGTHS:
        for fmt in TYPES:
            values = [stats(fmt,n,k) for k in range(3)]
            lines.append(f"|{n}|{fmt}|"+ "|".join(f"{a:.2f} ± {b:.2f}" for a,b in values)+"|")
            w.writerow([n,fmt]+[round(x,5) for pair in values for x in pair])
lines += ["","![延迟与吞吐](context.svg)","","|精度|KV 容量 MiB|比 F16 节省|整卡增量中位数 MiB|","|---|---:|---:|---:|"]
for fmt in TYPES:
    lines.append(f"|{fmt}|{kv[fmt]:.2f}|{1-mib(fmt,8448)/mib('f16',8448):.2%}|{median(mem[fmt]):.1f}|")
lines += ["","## 独立窗口分配验证", "", "窗口请求为输入预算加 64。表中为运行时实际分配的 KV MiB，短提示仅触发初始化，不计入延迟测试。", "",
          "|输入预算|申请窗口|实际槽位|F16|Q8_0|Q4_0|","|---:|---:|---:|---:|---:|---:|"]
with (folder/"capacity.csv").open() as file:
    cap = list(csv.reader(file))[1:]
if len(cap)!=21:
    raise ValueError("Incomplete allocation sweep")
for n in LENGTHS:
    subset = [r for r in cap if int(r[0])==n]
    if [r[3] for r in subset]!=TYPES or len({r[2] for r in subset})!=1:
        raise ValueError(n)
    for _,req,cells,fmt,size in subset:
        if int(req)!=n+64 or abs(mib(fmt,int(cells))-float(size))>.011:
            raise ValueError((n,fmt,size))
    lines.append(f"|{n}|{n+64}|{subset[0][2]}|"+"|".join(r[4] for r in subset)+"|")
(folder/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 590" font-family="Arial" font-size="14" fill="#1b3045">',
       '<rect width="850" height="590" fill="white"/>']
for k,title,bottom in [(0,"TTFT (ms, log scale)",246),(2,"Decode (tokens/s)",510)]:
    svg.append(f'<text x="32" y="{bottom-213}" font-size="19">{title}</text>')
    vals=[stats(f,n,k)[0] for f in TYPES for n in LENGTHS]
    ticks = [32,64,128,256,512,1024,2048,4096,8192] if not k else list(range(int(min(vals)//5)*5,int(max(vals)//5)*5+6,5))
    def y(v):
        transform = log2 if not k else float
        return bottom-176*(transform(v)-transform(ticks[0]))/(transform(ticks[-1])-transform(ticks[0]))
    for t in ticks:
        svg.append(f'<path d="M82 {y(t)} H808" stroke="#dae2ec"/><text x="70" y="{y(t)+5}" text-anchor="end">{t}</text>')
    for j,n in enumerate(LENGTHS):
        svg.append(f'<text x="{92+116*j}" y="{bottom+23}" text-anchor="middle">{n}</text>')
    for idx,(fmt,c) in enumerate(zip(TYPES,["#1956bc","#008373","#c15212"])):
        if not k:
            svg.append(f'<text x="{470+110*idx}" y="33" fill="{c}">{fmt.upper()}</text>')
        pts=[]
        for j,n in enumerate(LENGTHS):
            x,z=92+116*j,y(stats(fmt,n,k)[0])
            pts.append(f"{x},{z}")
            svg.append(f'<circle cx="{x}" cy="{z}" r="3.5" fill="{c}"/>')
        svg.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{c}" stroke-width="2"/>')
svg.append('<text x="425" y="570" text-anchor="middle">Input tokens (doubling)</text></svg>')
(folder/"context.svg").write_text("\n".join(svg),encoding="utf8")
