"""Audit saved measurements and rebuild the size comparison offline."""
import csv
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean, median, stdev
import sys
from scale import MODELS, SIZES, questions, check

folder = Path(sys.argv[1])
def score_quiz(folder,size):
    quiz = json.loads((folder/(size+"-quiz.json")).read_bytes())
    if [(x["question"],x["expected"]) for x in quiz] != questions:
        raise ValueError("Question mismatch")
    for x in quiz:
        s = x["output"]
        if x["correct"] != (bool(re.fullmatch(r"-?\d+(?:\.\d+)?",s)) and float(s)==x["expected"]):
            raise ValueError("Score mismatch")
    return sum(x["correct"] for x in quiz)


speeds = {}
summary = []
runs = []
for size in SIZES:
    score = score_quiz(folder,size)
    values = {256:[],1024:[]}
    memory = []
    for i in (1,2,3):
        stem = f"{i}-{size}"
        info = (folder/(stem+".txt")).read_text(encoding="utf8")
        check(info)
        layers = re.findall(r"offloaded (\d+/\d+) layers",info)[-1]
        with (folder/(stem+".csv")).open() as f:
            samples = [int(x[1]) for x in csv.reader(f)]
        if len(samples)<7:
            raise ValueError(stem)
        memory.append(max(samples)-median(samples[:4]))
        rows = json.loads((folder/(stem+".json")).read_bytes())
        if sorted(r["input"] for r in rows)!=[256,1024]:
            raise ValueError(stem)
        for r in rows:
            n,t = r["input"],r["timings"]
            if (t["cache_n"] or t["prompt_n"]!=n or t["predicted_n"]!=64
                    or len(r["output_ids"])!=64 or r["ttft_ms"]<=0):
                raise ValueError(stem)
            v = [r["ttft_ms"],1000*n/t["prompt_ms"],63000/t["predicted_ms"]]
            if not (isclose(v[1], t["prompt_per_second"],rel_tol=1e-5)
                    and isclose(v[2],t["predicted_per_second"],rel_tol=1e-5)):
                raise ValueError("Timing mismatch")
            values[n].append(v)
            runs.append([size,i,layers,n,*v,memory[-1]])
    for n,seq in values.items():
        cols = [size,str(n)]
        for k,group in enumerate(zip(*seq)):
            speeds[size,n,k] = mean(group)
            cols.append(f"{mean(group):.2f} ± {stdev(group):.2f}")
        summary.append("|"+"|".join(cols)+"|")
    speeds[size,0,0] = (MODELS[size]["bytes"]/2**20,median(memory),score,layers)
with (folder/"runs.csv").open("w",newline="") as f:
    writer=csv.writer(f)
    writer.writerow(["size","round","offload","tokens","ttft_ms","prompt_ts","decode_ts","session_gpu_delta_MiB"])
    writer.writerows(runs)
lines=["# Qwen3 · CUDA 模型规模对照","","|模型|文件 MiB|整卡显存增量 MiB|卸载层数|严格通过|",
       "|---|---:|---:|---:|---:|"]
for size in SIZES:
    mb,mem,score,layers=speeds[size,0,0]
    lines.append(f"|{size}|{mb:.1f}|{mem:.1f}|{layers}|{score}/16|")
lines+=["","三轮均值 ± 样本标准差。首 token 延迟单位 ms，吞吐单位 token/s。","",
        "|模型|输入长度|首 token 延迟|输入吞吐|生成吞吐|","|---|---:|---:|---:|---:|",
        *summary,"","![规模与生成速度](decode.svg)",""]
if (folder/"no-example").is_dir():
    lines += ["## 提示敏感性补测（通过数 / 16）", "", "|模型|原提示|移除示例|","|---|---:|---:|"]
    for size in SIZES:
        check((folder/"no-example"/f"1-{size}.txt").read_text(encoding="utf8"))
        lines.append(f"|{size}|{score_quiz(folder,size)}|{score_quiz(folder/'no-example',size)}|")
(folder/"summary.md").write_text("\n".join(lines),encoding="utf8")
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 380" font-family="Arial" font-size="16" fill="#1d3652">',
     '<rect width="800" height="380" fill="white"/><text x="26" y="38" font-size="23">Qwen3 · Decode speed (tokens/s)</text>',
     '<text x="26" y="69" fill="#2253af">256 input tokens</text><text x="220" y="69" fill="#00786a">1024 input tokens</text>']
maximum=max(speeds[s,n,2] for s in SIZES for n in (256,1024))
for i,s in enumerate(SIZES):
    svg.append(f'<text x="28" y="{136+90*i}">{s}</text>')
    for j,(n,c) in enumerate([(256,"#2253af"),(1024,"#00786a")]):
        v=speeds[s,n,2]
        w=550*v/maximum
        y=98+90*i+32*j
        svg.append(f'<rect x="115" y="{y}" width="{w}" height="25" fill="{c}"/><text x="{125+w}" y="{y+19}">{v:.2f}</text>')
(folder/"decode.svg").write_text("\n".join(svg+["</svg>"]),encoding="utf8")
