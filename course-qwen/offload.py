"""Two opposite-order CUDA sweeps. CPU baseline uses the same binary."""
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime
from cpu_threads import ROOT, MODEL, SHA

FIRST = [0, 16, 28, 8, 24, 4, 20, 12, 29]
ORDERS = [FIRST, FIRST[::-1]]


def verify(rows, log, n):
    device = "CUDA0" if n else "none"
    if set(re.findall(r"offloaded (\d+)/29 layers", log)) != {str(n)}:
        raise ValueError(f"Offload mismatch for {n}")
    if n and "using device CUDA0 (NVIDIA GeForce RTX 4060" not in log:
        raise ValueError("Unexpected GPU")
    if [(r["n_prompt"], r["n_gen"]) for r in rows] != [(256, 0), (0, 64)]:
        raise ValueError("Workload mismatch")
    for r in rows:
        if (r["build_commit"] != "e51bee5e5" or r["model_filename"] != MODEL
                or r["devices"] != device or r["n_gpu_layers"] != n
                or r["n_threads"] != 8 or len(r["samples_ns"]) != 3
                or (r["n_batch"], r["n_ubatch"]) != (2048, 512)):
            raise ValueError(f"Configuration mismatch for {n}")


def run():
    with (ROOT / MODEL).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Model mismatch")
    out = ROOT / "results" / datetime.now().strftime("offload-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out.name, flush=True)
    for i, order in enumerate(ORDERS, 1):
        for n in order:
            stem = f"{i}-ngl{n:02}"
            cmd = ["cuda124/llama-bench.exe", "-m", MODEL, "-dev", "CUDA0" if n else "none",
                   "-ngl", str(n), "-t", "8", "-p", "256", "-n", "64", "-r", "3", "-o", "json", "-v"]
            with (out / (stem + ".csv")).open("wb") as file:
                monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "-lms", "200",
                    "--query-gpu=timestamp,memory.used,temperature.gpu,utilization.gpu",
                    "--format=csv,noheader,nounits"], stdout=file)
                try:
                    time.sleep(1.5)
                    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=240)
                finally:
                    monitor.terminate()
                    monitor.wait()
            log = p.stderr.decode("utf8", "replace")
            if p.returncode:
                raise RuntimeError(log[-1200:])
            selected = "\n".join(s for s in log.splitlines() if any(k in s for k in
                ("using device ", "offloaded ", "offloading ", "CUDA0 model buffer size")))
            (out / (stem + ".txt")).write_text(selected+"\n", encoding="utf8")
            (out / (stem + ".json")).write_bytes(p.stdout)
            rows = json.loads(p.stdout)
            verify(rows, selected, n)
            print(stem, [round(r["avg_ts"], 2) for r in rows], flush=True)


if __name__ == "__main__":
    run()
