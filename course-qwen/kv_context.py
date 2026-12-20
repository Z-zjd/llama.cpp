"""CUDA KV cache benchmark. Standard library, Python 3.12."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time
import urllib.request as http
from datetime import datetime
from cpu_threads import MODEL, ROOT, SHA

TYPES = ["f16", "q8_0", "q4_0"]
LENGTHS = [128, 256, 512, 1024, 2048, 4096, 8192]
URL = "http://127.0.0.1:18259"
CLIENT = http.build_opener(http.ProxyHandler({}))
TOKENS = random.Random(42).choices(range(1000, 10000), k=8192)


def measure(n):
    body = dict(prompt=TOKENS[:n], n_predict=64, temperature=0, seed=42, stream=True,
                ignore_eos=True, cache_prompt=False, return_tokens=True)
    req = http.Request(URL + "/completion", json.dumps(body).encode(),
                       {"Content-Type":"application/json"})
    first = None
    output = []
    timing = None
    start = time.perf_counter_ns()
    with CLIENT.open(req, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            item = json.loads(line[6:])
            if item.get("tokens"):
                if first is None:
                    first = time.perf_counter_ns()
                output.extend(item["tokens"])
            if item.get("stop"):
                timing = item["timings"]
                break
    if (not timing or timing["prompt_n"] != n or timing["cache_n"] != 0
            or timing["predicted_n"] != 64 or len(output) != 64):
        raise ValueError((n, timing, len(output)))
    return dict(input=n, ttft_ms=(first-start)/1e6, timings=timing, output_ids=output)


def session(out, i, fmt):
    stem = f"{i}-{fmt}"
    cmd = ["cuda124/llama-server.exe","-m",MODEL,"-dev","CUDA0","-ngl","29","-t","8",
           "-c","8448","-np","1","-fa","on","-ctk",fmt,"-ctv",fmt,"-lv","5",
           "--host","127.0.0.1","--port","18259","--no-webui","--no-context-shift"]
    with tempfile.TemporaryFile() as log, (out / (stem+".csv")).open("wb") as mem:
        mon = subprocess.Popen(["nvidia-smi","-i","0","-lms","200",
            "--query-gpu=timestamp,memory.used,temperature.gpu","--format=csv,noheader,nounits"],stdout=mem)
        proc = None
        try:
            time.sleep(1.5)
            proc = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=log)
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited")
                try:
                    with CLIENT.open(URL+"/health",timeout=2):
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise TimeoutError(stem)
            measure(256)
            order = LENGTHS.copy()
            random.Random(42+i).shuffle(order)
            with (out / (stem+".jsonl")).open("w") as f:
                for n in order:
                    sample = measure(n)
                    f.write(json.dumps(sample)+"\n")
                    f.flush()
                    print(stem,n,round(sample["ttft_ms"],1),flush=True)
        finally:
            for p in [proc,mon]:
                if p is not None and p.poll() is None:
                    p.terminate()
                    p.wait()
            log.seek(0)
            info = "\n".join(s for s in log.read().decode("utf8","replace").splitlines()
                if any(k in s for k in ["using device CUDA0","offloaded ","flash_attn ",
                                         "llama_kv_cache: size =", "n_ctx_slot ="]))
            (out / (stem+".txt")).write_text(info+"\n", encoding="utf8")
    if not all(k in info for k in ["RTX 4060","29/29 layers","enabled",f"K ({fmt})",
                                   f"V ({fmt})","8448 cells"]):
        raise ValueError(info[:900])


if __name__ == "__main__":
    with (ROOT / MODEL).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Model mismatch")
    out = ROOT / "results" / datetime.now().strftime("kv-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out.name,flush=True)
    for i in range(3):
        for fmt in TYPES[i:]+TYPES[:i]:
            session(out,i+1,fmt)
