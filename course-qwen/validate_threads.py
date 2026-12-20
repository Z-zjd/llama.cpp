"""Compare a fixed 8-thread baseline against independently selected -tb and -t."""
import csv
import hashlib
import re
from statistics import mean
import subprocess
import sys
from pathlib import Path
from cpu_threads import ROOT, MODEL, SHA, ORDER

folder = Path(sys.argv[1])
with (ROOT / MODEL).open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
        raise ValueError("Model mismatch")
with (folder / "runs.csv").open() as f:
    sweep = list(csv.reader(f))[1:-1]
def best(k):
    return max(sorted(set(ORDER)), key=lambda t: mean(float(r[k]) for r in sweep if int(r[1]) == t))

choice = best(2), best(3)
prompt = ("A student runs a language model on a laptop with eight physical cores and sixteen logical threads. "
          "The input is processed as a batch, while new output tokens are generated one at a time. "
          "Each step reads a large set of weights. The student notices that adding threads improves "
          "prompt processing but can slow down text generation. Explain how memory bandwidth, cache "
          "locality, synchronization and simultaneous multithreading could contribute. State which "
          "measurements would distinguish these hypotheses.\nAnswer:")
target = folder / "validation"
target.mkdir()
(target / "prompt.txt").write_text(prompt)
baseline = (8, 8)
with (target / "timings.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run","tb","t","prompt_tokens","eval_runs","prompt_ms","eval_ms","sum_ms","stdout_sha256"])
    for i, (tb, t) in enumerate([baseline, choice, choice, baseline, baseline, choice], 1):
        cmd = ["runtime/llama-completion.exe", "-m", MODEL, "-dev", "none", "-ngl", "0",
               "-tb", str(tb), "-t", str(t), "-no-cnv", "--no-display-prompt",
               "--ignore-eos", "--temp", "0", "-s", "42", "-n", "96", "-c", "512", "-p", prompt]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True, timeout=180)
        log = p.stderr.decode("utf8", "replace")
        lines = [s[s.index("eval time"): ] if "prompt eval time" not in s else s[s.index("prompt eval time"):]
                 for s in log.splitlines() if "eval time" in s and "ms /" in s]
        (target / f"{i}.txt").write_text("\n".join(lines))
        if len(lines) != 2:
            print(log[-1300:])
            raise ValueError("Missing timing")
        (a,n),(b,m) = [re.search(r"=\s*([\d.]+) ms /\s*(\d+)", line).groups() for line in lines]
        row = [i,tb,t,n,m,a,b,round(float(a)+float(b),3),hashlib.sha256(p.stdout).hexdigest()]
        print(row[:8], flush=True)
        w.writerow(row)
        f.flush()
