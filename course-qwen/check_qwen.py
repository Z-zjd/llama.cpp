"""Local Qwen3 smoke test. Uses only Python's standard library."""
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[2]
model = root / "Qwen3-0.6B-Q8_0.gguf"
bench = root / "runtime" / "llama-bench.exe"
with model.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031":
        raise SystemExit("Model SHA-256 mismatch")
out = root / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
print(out, flush=True)
devices = subprocess.check_output([bench, "--list-devices"], stderr=subprocess.STDOUT)
(out / "devices.txt").write_bytes(devices)
if b"Vulkan0: NVIDIA GeForce RTX 4060" not in devices:
    raise SystemExit("Check device order in devices.txt")
for name, dev, layers in [("cpu", "none", "0"), ("gpu", "Vulkan0", "99")]:
    cmd = [str(bench), "-m", str(model), "-dev", dev, "-ngl", layers,
           "-t", "8", "-p", "256", "-n", "64", "-r", "3", "-o", "json"]
    with (out / (name + ".log")).open("wb") as log:
        data = subprocess.check_output(cmd, stderr=log, timeout=240)
    (out / (name + ".json")).write_bytes(data)
    for row in json.loads(data):
        print(name, "pp256" if row["n_prompt"] else "tg64", round(row["avg_ts"], 2), "tokens/s")

