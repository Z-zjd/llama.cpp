"""Download pinned Qwen3 weights and derive each GGUF independently."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

repo = Path(__file__).resolve().parents[1]
root = repo.parent
source = root / "q17verified"
models = root / "gguf17"
formats = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
revision = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    source.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    files = json.loads(Path(__file__).with_name("source.json").read_text())
    for name, sha in files.items():
        path = source / name
        if not path.exists():
            url = f"https://huggingface.co/Qwen/Qwen3-1.7B/resolve/{revision}/{name}"
            subprocess.run(["curl.exe", "-fsSL", "--retry", "4", url, "-o", path], check=True)
        if digest(path) != sha:
            raise ValueError(f"Check incomplete file: {name}")
    manifest = models / "manifest.json"
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    for fmt in formats:
        dest = models / (fmt + ".gguf")
        if dest.exists():
            if digest(dest) != info.get(fmt, {}).get("sha256"):
                raise ValueError(f"Unverified existing model: {fmt}")
            continue
        partial = dest.with_suffix(".part.gguf")
        if fmt == "F16":
            cmd = [sys.executable, repo / "convert_hf_to_gguf.py", source,
                   "--outtype", "f16", "--outfile", partial]
        else:
            cmd = [root / "runtime/llama-quantize.exe", models / "F16.gguf", partial, fmt, "8"]
        subprocess.run(cmd, check=True)
        partial.rename(dest)
        info[fmt] = {"bytes": dest.stat().st_size, "sha256": digest(dest)}
        manifest.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    prepare()

