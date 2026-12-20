"""Matched Qwen3 size comparison. Run from the parent of llama.cpp."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request as http

from kv_context import ROOT, URL, CLIENT, measure
from scale_questions import questions

MODELS = json.loads(Path(__file__).with_name("scale_models.json").read_bytes())
SIZES = list(MODELS)


def verify(size, download=False):
    m = MODELS[size]
    path = ROOT / "scale6" / m["filename"]
    if download and not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f'https://huggingface.co/{m["repo"]}/resolve/{m["revision"]}/{path.name}'
        subprocess.run(["curl.exe","-fLsS","--retry","3",url,"-o",path],check=True)
    with path.open("rb") as file:
        if hashlib.file_digest(file,"sha256").hexdigest() != m["sha256"]:
            raise ValueError(path.name)


def quiz(example=True):
    answers = []
    for q, expected in questions:
        prompt = "只写最终答案的阿拉伯数字。例如：问：1+2等于多少？答：3。问：" + q + "？答："
        if not example:
            prompt = prompt.replace("例如：问：1+2等于多少？答：3。", "")
        body = dict(messages=[dict(role="user",content=prompt)],temperature=0,
                    seed=42,max_tokens=24,cache_prompt=False)
        req = http.Request(URL+"/v1/chat/completions",json.dumps(body).encode(),
                           {"Content-Type":"application/json"})
        with CLIENT.open(req,timeout=60) as response:
            text = json.load(response)["choices"][0]["message"]["content"].strip()
        ok = bool(re.fullmatch(r"-?\d+(?:\.\d+)?",text)) and float(text)==expected
        answers.append(dict(question=q, expected=expected, output=text, correct=ok))
    return answers


def session(folder, size, i, example=True):
    stem = f"{i}-{size}"
    cmd = ["cuda124/llama-server.exe","-m","scale6/"+MODELS[size]["filename"],
           "-dev","CUDA0","-ngl","99","-c","2048","-np","1","-t","8",
           "-ctk","f16","-ctv","f16","-fa","on","--reasoning","off","-lv","5",
           "--no-webui","--no-context-shift","--host","127.0.0.1","--port","18259"]
    with tempfile.TemporaryFile() as log, (folder/(stem+".csv")).open("wb") as file:
        monitor = subprocess.Popen(["nvidia-smi","-i","0","-lms","200",
            "--query-gpu=timestamp,memory.used,temperature.gpu","--format=csv,noheader,nounits"],stdout=file)
        proc = None
        try:
            time.sleep(1.5)
            proc = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log)
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError(stem)
                try:
                    with CLIENT.open(URL+"/health",timeout=2):
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise TimeoutError(stem)
            measure(256)
            rows = [measure(n) for n in ([256,1024] if i!=2 else [1024,256])]
            (folder/(stem+".json")).write_text(json.dumps(rows,indent=2))
            monitor.terminate()
            monitor.wait()
            if i==1:
                answers = quiz(example)
                (folder/(size+"-quiz.json")).write_text(json.dumps(answers,indent=2,ensure_ascii=False),encoding="utf8")
            print(stem, [round(r["timings"]["predicted_per_second"],2) for r in rows],flush=True)
        finally:
            for p in (proc,monitor):
                if p is not None and p.poll() is None:
                    p.terminate()
                    p.wait()
            log.seek(0)
            info = "\n".join(s for s in log.read().decode("utf8","replace").splitlines()
                if any(k in s for k in ["using device CUDA0","offloaded ","flash_attn ",
                                         "llama_kv_cache: size =","n_ctx_slot = 2048, kv_unified",
                                         "model params","CUDA0 model buffer size"]))
            (folder/(stem+".txt")).write_text(info+"\n",encoding="utf8")
    check(info)


def check(info):
    pairs = re.findall(r"offloaded (\d+)/(\d+) layers",info)
    if not pairs or any(a!=b or int(a)<1 for a,b in pairs) or not all(
            k in info for k in ("RTX 4060","enabled","K (f16)","V (f16)","2048 cells")):
        raise ValueError(info[:700])


if __name__=="__main__":
    for size in SIZES:
        verify(size, "--download" in sys.argv)
    if "--control" in sys.argv:
        control = Path(sys.argv[sys.argv.index("--control")+1])/"no-example"
        control.mkdir()
        for size in SIZES:
            session(control, size, 1, example=False)
        sys.exit()
    folder = ROOT/"results"/datetime.now().strftime("scale-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print(folder.name,flush=True)
    for i in range(3):
        for size in SIZES[i:]+SIZES[:i]:
            session(folder,size,i+1)

