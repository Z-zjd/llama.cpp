"""Independent window allocation audit. No timing from this script enters throughput."""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys
from kv_context import ROOT, MODEL, SHA, LENGTHS, TYPES

folder = Path(sys.argv[1])
target = folder / "capacity"
target.mkdir(exist_ok=True)
with (ROOT / MODEL).open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
        raise ValueError("Model mismatch")

with (folder / "capacity.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["input_budget", "requested_ctx", "allocated_cells", "format", "kv_MiB"])
    for n in LENGTHS:
        for fmt in TYPES:
            dest = target / f"{n}-{fmt}.txt"
            cmd = ["cuda124/llama-completion.exe", "-m", MODEL, "-dev", "CUDA0", "-ngl", "29",
                   "-ctk",fmt,"-ctv",fmt,"-fa","on","-c",str(n+64),"-t","8","-lv","5",
                   "-no-cnv","--no-warmup","-n","1","-p","Hello"]
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=120)
            log = p.stderr.decode("utf8","replace")
            if p.returncode:
                raise RuntimeError(log[-1000:])
            selected = "\n".join(s for s in log.splitlines() if any(k in s for k in
                ["using device CUDA0", "offloaded ", "flash_attn ", "llama_kv_cache: size ="]))
            dest.write_text(selected+"\n", encoding="utf8")
            if not all(k in selected for k in ("RTX 4060","29/29 layers","enabled",f"K ({fmt})",f"V ({fmt})")):
                raise ValueError(selected[:800])
            size, cells = re.findall(r"size =\s*([\d.]+) MiB \(\s*(\d+) cells",selected)[-1]
            if int(cells) < n+64:
                raise ValueError(cells)
            w.writerow([n,n+64,cells,fmt,size])
            f.flush()
            print(n,fmt,cells,size,flush=True)
