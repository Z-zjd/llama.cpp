"""Two counterbalanced CPU sweeps plus a final 8-thread drift check."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gguf17/Q4_K_M.gguf"
SHA = "93b4f72dd49689940b23a6c941730db90ccda027e60965cfe260908edd954030"
FIRST = [8, 1, 12, 4, 16, 2]
ORDER = FIRST + FIRST[::-1] + [8]


def run():
    with (ROOT / MODEL).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Model SHA-256 mismatch")
    out = ROOT / "results" / datetime.now().strftime("threads-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print(out, flush=True)
    for i, t in enumerate(ORDER, 1):
        cmd = ["runtime/llama-bench.exe", "-m", MODEL, "-dev", "none", "-ngl", "0",
               "-t", str(t), "-p", "256", "-n", "64", "-r", "3", "-o", "json"]
        raw = subprocess.check_output(cmd, cwd=ROOT, timeout=300)
        path = out / f"{i:02d}-t{t}.json"
        path.write_bytes(raw)
        rows = json.loads(raw)
        if [(r["n_prompt"], r["n_gen"]) for r in rows] != [(256, 0), (0, 64)]:
            raise ValueError(path)
        if any(r["devices"] != "none" or r["n_gpu_layers"] or r["n_threads"] != t
               or len(r["samples_ns"]) != 3 or r["build_number"] != 13369 for r in rows):
            raise ValueError(path)
        print(path.name, [round(r["avg_ts"], 2) for r in rows], flush=True)


if __name__ == "__main__":
    run()
