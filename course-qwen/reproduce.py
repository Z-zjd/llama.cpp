"""Course entry point. Offline by default. Use Python 3.12 x64."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent
ENV = BASE / ".venv-qwen"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(*cmd):
    subprocess.run([str(v) for v in cmd], cwd=HERE, check=True)


def revision(repo):
    if not shutil.which("git"):
        return "unversioned"
    r = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=repo,
                       capture_output=True, text=True)
    return r.stdout.strip() if not r.returncode else "unversioned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="replay",
                        choices=["replay", "setup", "test", "dashboard", "hardware"])
    parser.add_argument("--docs", type=Path, default=BASE / "Qwen3-Inference-Optimization-Docs")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    docs = args.docs.resolve()
    root = docs / "data"
    archive = docs / "analysis/optimizer"
    os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(HERE),
                      QWEN_DATA_ROOT=str(root), STREAMLIT_BROWSER_GATHER_USAGE_STATS="false")
    os.environ.pop("QWEN_RUN_BENCH", None)
    if args.mode == "setup":
        if sys.version_info[:2] != (3, 12):
            raise SystemExit("Use Python 3.12 x64 to set up the UI.")
        if not PY.exists():
            run(sys.executable, "-m", "venv", ENV)
        run(PY, "-m", "pip", "install", "-r", HERE / "dashboard/requirements.txt")
        run(PY, "-m", "pip", "check")
        return
    if not root.is_dir() or not archive.is_dir():
        raise SystemExit(f"Missing data/ or analysis/optimizer/ in {docs}. Set --docs PATH.")
    if args.mode != "replay" and not PY.is_file():
        raise SystemExit("First run: python reproduce.py setup")
    if args.mode == "dashboard":
        run(PY, "-m", "streamlit", "run", HERE / "dashboard/app.py",
            "--server.address=127.0.0.1", f"--server.port={args.port}", "--server.headless=false")
        return
    if args.mode == "hardware":
        os.environ["QWEN_RUN_BENCH"] = "1"
    python = sys.executable if args.mode == "replay" else PY
    run(python, "-m", "unittest", "discover", "-s", "optimizer/tests")
    if args.mode != "replay":
        run(python, "-m", "unittest", "discover", "-s", "dashboard/tests")
        return
    run(python, "-m", "unittest", "discover", "-s", "dashboard/tests", "-p", "test_acceptance.py")
    from optimizer.api import recommend
    from optimizer.crossval import write_validation_artifacts
    from optimizer.quality import write_quality_artifacts
    from optimizer.roofline import build_roofline_outputs

    out = Path(tempfile.mkdtemp(prefix="qwen-replay-" + datetime.now().strftime("%Y%m%d-"), dir=BASE))
    print("Output:", out, flush=True)
    version = revision(HERE.parent)
    (out / "quality").mkdir()
    shutil.copyfile(archive / "quality/manual_review.csv", out / "quality/manual_review.csv")
    quality = write_quality_artifacts(root, out / "quality", code_commit=version)
    validation = write_validation_artifacts(root, out / "validation", code_commit=version)
    roof = build_roofline_outputs(root, out / "roofline", code_commit=version,
                                 measurements=archive / "roofline/bandwidth_raw.json")
    request = {"version": 1, "objective": "decode", "budget_mib": 1400}
    choice = recommend(request, data_root=root)
    status = {"core": version, "docs": revision(docs), "python": sys.version,
              "quality": quality, "validation": validation, "roofline": roof,
              "request": request, "recommendation": choice}
    text = json.dumps(status, ensure_ascii=False, indent=2)
    (out / "replay.json").write_text(text, encoding="utf8")
    print(text)
    if not (choice["ok"] and choice["config"]["ngl"] == 24
            and quality["final"] == dict(correct=72, wrong=104, pending=0, reviewed=9)
            and validation["rows"] == 45 and validation["over_budget_rows"] == 6
            and roof["results"] == 6 and abs(roof["gpu_ridge"] - 60.301) < 0.001):
        raise SystemExit("Archive differs from the course reference; inspect replay.json.")
    print("PASS: archived data and derived results verified.")


if __name__ == "__main__":
    main()
