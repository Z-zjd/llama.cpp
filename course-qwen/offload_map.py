"""Audit placement independently of performance runs. No timing data is used."""
from pathlib import Path
import re
import subprocess
import sys
from offload import ROOT, MODEL, FIRST


def mapping(log, n):
    pairs = re.findall(r"layer\s+(\d+) assigned to device ([^,\s]+)", log)
    devices = {int(i): d for i, d in pairs}
    expected = {i: "CUDA0" if i >= 29 - n else "CPU" for i in range(29)}
    if devices != expected:
        raise ValueError((n, devices))
    return devices


if __name__ == "__main__":
    out = Path(sys.argv[1]) / "placement"
    out.mkdir(exist_ok=True)
    for n in sorted(FIRST):
        cmd = ["cuda124/llama-bench.exe", "-m", MODEL, "-dev", "CUDA0" if n else "none",
               "-ngl", str(n), "-t", "8", "-p", "8", "-n", "0", "-r", "1", "-o", "json", "-v"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True, timeout=120)
        lines = [s for s in p.stderr.decode("utf8","replace").splitlines()
                 if "assigned to device" in s or "offloaded " in s or "offloading " in s]
        log = "\n".join(lines)+"\n"
        (out / f"ngl{n:02}.txt").write_text(log, encoding="utf8")
        devices = mapping(log, n)
        print(n, sum(d == "CUDA0" for d in devices.values()), flush=True)
