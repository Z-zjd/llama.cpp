"""Balanced CPU/Vulkan/CUDA benchmark on the same Q4_K_M model."""
import hashlib
import json
import subprocess
import time
from datetime import datetime
from cpu_threads import ROOT, MODEL, SHA

CONFIG = {"cpu": ("runtime", "none", 0), "vulkan": ("runtime", "Vulkan0", 99),
          "cuda": ("cuda124", "CUDA0", 99)}
ORDER = [("cpu", "vulkan", "cuda"), ("vulkan", "cuda", "cpu"), ("cuda", "cpu", "vulkan")]


def check(rows, name):
    _, device, layers = CONFIG[name]
    if [(r["n_prompt"], r["n_gen"]) for r in rows] != [(256, 0), (0, 64)]:
        raise ValueError("Workload mismatch")
    for r in rows:
        if (r["build_commit"] != "e51bee5e5" or r["model_filename"] != MODEL
                or r["devices"] != device or r["n_gpu_layers"] != layers
                or r["n_threads"] != 8 or len(r["samples_ns"]) != 3
                or (r["n_batch"], r["n_ubatch"]) != (2048, 512)):
            raise ValueError(f"Configuration mismatch: {name}")


def run():
    with (ROOT / MODEL).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Model SHA-256 mismatch")
    out = ROOT / "results" / datetime.now().strftime("backends-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out.name, flush=True)
    for i, order in enumerate(ORDER, 1):
        for name in order:
            folder, device, layers = CONFIG[name]
            stem = f"{i}-{name}"
            cmd = [folder + "/llama-bench.exe", "-m", MODEL, "-dev", device,
                   "-ngl", str(layers), "-t", "8", "-p", "256", "-n", "64",
                   "-r", "3", "-o", "json", "-v"]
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
                raise RuntimeError(log[-1400:])
            selected = [s for s in log.splitlines() if any(k in s for k in
                        ("using device ", "offloaded ", device + " model buffer size"))]
            if not layers and "offloaded 0/29 layers" not in log:
                raise ValueError(selected)
            if layers and (f"using device {device} (NVIDIA GeForce RTX 4060" not in log
                           or "offloaded 29/29 layers" not in log):
                raise ValueError(selected)
            (out / (stem + ".txt")).write_text("\n".join(selected) + "\n", encoding="utf8")
            (out / (stem + ".json")).write_bytes(p.stdout)
            rows = json.loads(p.stdout)
            check(rows, name)
            print(stem, [round(r["avg_ts"], 2) for r in rows], flush=True)


if __name__ == "__main__":
    run()

