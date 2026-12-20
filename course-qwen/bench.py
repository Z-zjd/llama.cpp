"""Benchmark from the workspace, retaining timings and device-wide memory samples."""
import json
import subprocess
import time
from datetime import datetime
from prepare import root, models, formats, digest

out = root / "results" / datetime.now().strftime("quant-%Y%m%d-%H%M%S")
out.mkdir(parents=True)
print(out, flush=True)
info = json.loads((models / "manifest.json").read_text())
exe = root / "runtime/llama-bench.exe"
devs = subprocess.check_output([exe, "--list-devices"], stderr=subprocess.STDOUT)
if b"Vulkan0: NVIDIA GeForce RTX 4060" not in devs:
    raise RuntimeError("Check device order")
for fmt in formats:
    rel = f"gguf17/{fmt}.gguf"
    if digest(root / rel) != info[fmt]["sha256"]:
        raise ValueError(fmt)
    for backend, device, layers in [("cpu", "none", "0"), ("gpu", "Vulkan0", "99")]:
        cmd = [exe, "-m", rel, "-dev", device, "-ngl", layers,
               "-t", "8", "-p", "256", "-n", "64", "-r", "3", "-o", "json"]
        name = f"{fmt}-{backend}"
        with (out / (name + ".csv")).open("wb") as samples:
            monitor = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used",
                                        "--format=csv,noheader,nounits", "-lms", "200"], stdout=samples)
            try:
                time.sleep(1.5)
                raw = subprocess.check_output(cmd, cwd=root, timeout=300)
            finally:
                monitor.terminate()
                monitor.wait()
        rows = json.loads(raw)
        if len(rows) != 2 or any(len(r["samples_ts"]) != 3 or r["devices"] != device for r in rows):
            raise ValueError(name)
        (out / (name + ".json")).write_bytes(raw)
        print(name, [r["avg_ts"] for r in rows], flush=True)
(out / "manifest.json").write_text(json.dumps(info, indent=2))
