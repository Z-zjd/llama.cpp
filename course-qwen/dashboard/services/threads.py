"""实验二：六档 CPU 线程、排除 run=13 的聚合与独立文本验证。"""

from __future__ import annotations

from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import parse_float, parse_int, read_csv_records, require_positive
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir
from .stats import mean, sample_sd

THREAD_LEVELS = (1, 2, 4, 8, 12, 16)
RUN_COLUMNS = ("run", "threads", "pp256_tokens_s", "tg64_tokens_s")
VALIDATION_COLUMNS = (
    "run", "tb", "t", "prompt_tokens", "eval_runs",
    "prompt_ms", "eval_ms", "sum_ms", "stdout_sha256",
)


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["threads"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(f"未找到{spec.title}目录：{spec.dir_name}", path=Path(root) / spec.dir_name)

    runs_path = dir_path / "runs.csv"
    raw = read_csv_records(runs_path, RUN_COLUMNS)
    if len(raw) != 13:
        raise DataInvalid(f"runs.csv 应为 13 行（12 条正式 + 1 条末次复测），实际 {len(raw)} 行", path=runs_path)

    parsed: list[dict] = []
    seen_runs: set[int] = set()
    for line_no, row in enumerate(raw, start=2):
        run_no = parse_int(row["run"], "run", path=runs_path, line=line_no)
        threads = parse_int(row["threads"], "threads", path=runs_path, line=line_no)
        pp = require_positive(parse_float(row["pp256_tokens_s"], "pp256_tokens_s", path=runs_path, line=line_no), "pp256_tokens_s", path=runs_path, line=line_no)
        tg = require_positive(parse_float(row["tg64_tokens_s"], "tg64_tokens_s", path=runs_path, line=line_no), "tg64_tokens_s", path=runs_path, line=line_no)
        if run_no in seen_runs:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 run={run_no} 重复", path=runs_path)
        seen_runs.add(run_no)
        if threads not in THREAD_LEVELS:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 threads={threads} 不在六档 {THREAD_LEVELS} 中", path=runs_path)
        parsed.append({"run": run_no, "threads": threads, "pp256_tokens_s": pp, "tg64_tokens_s": tg})

    if 13 not in seen_runs:
        raise DataMissing("runs.csv 缺少末次 8 线程漂移复测 run=13", path=runs_path)

    formal = [row for row in parsed if row["run"] != 13]
    excluded = [row for row in parsed if row["run"] == 13]
    grouped: dict[int, list[dict]] = {level: [] for level in THREAD_LEVELS}
    for row in formal:
        grouped[row["threads"]].append(row)
    for level, items in grouped.items():
        if len(items) != 2:
            raise DataInvalid(f"threads={level} 排除 run=13 后应有 2 轮记录，实际 {len(items)}", path=runs_path)

    rows: list[dict] = []
    for level in THREAD_LEVELS:
        items = grouped[level]
        pp_values = [item["pp256_tokens_s"] for item in items]
        tg_values = [item["tg64_tokens_s"] for item in items]
        rows.append(
            {
                "threads": level,
                "n": len(items),
                "runs": [item["run"] for item in items],
                "pp256_mean": mean(pp_values),
                "pp256_sd": sample_sd(pp_values),
                "tg64_mean": mean(tg_values),
                "tg64_sd": sample_sd(tg_values),
            }
        )
    fastest_prompt = max(rows, key=lambda row: (row["pp256_mean"], -row["threads"]))
    fastest_decode = max(rows, key=lambda row: (row["tg64_mean"], -row["threads"]))

    validation_dir = dir_path / "validation"
    timings_path = validation_dir / "timings.csv"
    if not timings_path.is_file():
        raise DataMissing("缺少独立验证文件 validation/timings.csv", path=timings_path)
    raw_timings = read_csv_records(timings_path, VALIDATION_COLUMNS)
    if len(raw_timings) != 6:
        raise DataInvalid(f"validation/timings.csv 应为 6 行（A/B 各 3 次），实际 {len(raw_timings)} 行", path=timings_path)

    timings: list[dict] = []
    for line_no, row in enumerate(raw_timings, start=2):
        item = {
            "run": parse_int(row["run"], "run", path=timings_path, line=line_no),
            "tb": parse_int(row["tb"], "tb", path=timings_path, line=line_no),
            "t": parse_int(row["t"], "t", path=timings_path, line=line_no),
            "prompt_tokens": parse_int(row["prompt_tokens"], "prompt_tokens", path=timings_path, line=line_no),
            "eval_runs": parse_int(row["eval_runs"], "eval_runs", path=timings_path, line=line_no),
            "prompt_ms": require_positive(parse_float(row["prompt_ms"], "prompt_ms", path=timings_path, line=line_no), "prompt_ms", path=timings_path, line=line_no),
            "eval_ms": require_positive(parse_float(row["eval_ms"], "eval_ms", path=timings_path, line=line_no), "eval_ms", path=timings_path, line=line_no),
            "sum_ms": require_positive(parse_float(row["sum_ms"], "sum_ms", path=timings_path, line=line_no), "sum_ms", path=timings_path, line=line_no),
            "stdout_sha256": row["stdout_sha256"],
        }
        if item["tb"] == 8 and item["t"] == 8:
            item["config"] = "A"
        elif item["tb"] == 16 and item["t"] == 4:
            item["config"] = "B"
        else:
            raise DataInvalid(
                f"validation/timings.csv 第 {line_no} 行不是已登记配置 A(8/8) 或 B(tb=16,t=4)",
                path=timings_path,
            )
        timings.append(item)

    configs: dict[str, dict] = {}
    for label, desc, tb, t in (("A", "固定 8 线程", 8, 8), ("B", "输入 16 线程、生成 4 线程", 16, 4)):
        items = [item for item in timings if item["config"] == label]
        if len(items) != 3:
            raise DataInvalid(f"独立验证配置 {label} 应有 3 次记录，实际 {len(items)} 次", path=timings_path)
        configs[label] = {
            "label": label,
            "desc": desc,
            "tb": tb,
            "t": t,
            "n": len(items),
            "prompt_ms_mean": mean(item["prompt_ms"] for item in items),
            "eval_ms_mean": mean(item["eval_ms"] for item in items),
            "sum_ms_mean": mean(item["sum_ms"] for item in items),
            "sum_ms_sd": sample_sd(item["sum_ms"] for item in items),
        }
    a, b = configs["A"], configs["B"]
    hashes = {item["stdout_sha256"] for item in timings}
    validation = {
        "rows": timings,
        "configs": configs,
        "sum_reduction_pct": (a["sum_ms_mean"] - b["sum_ms_mean"]) / a["sum_ms_mean"] * 100.0,
        "prompt_reduction_pct": (a["prompt_ms_mean"] - b["prompt_ms_mean"]) / a["prompt_ms_mean"] * 100.0,
        "eval_reduction_pct": (a["eval_ms_mean"] - b["eval_ms_mean"]) / a["eval_ms_mean"] * 100.0,
        "delta_ms": a["sum_ms_mean"] - b["sum_ms_mean"],
        "stdout_sha256": next(iter(hashes)) if len(hashes) == 1 else None,
        "stdout_sha_consistent": len(hashes) == 1,
        "prompt_tokens": timings[0]["prompt_tokens"],
        "eval_runs": timings[0]["eval_runs"],
    }

    return {
        "spec": spec,
        "dir": dir_path,
        "rows": rows,
        "raw_rows": parsed,
        "excluded_rows": excluded,
        "fastest_prompt": fastest_prompt,
        "fastest_decode": fastest_decode,
        "validation": validation,
        "files_used": ["runs.csv", "validation/timings.csv", "validation/prompt.txt"],
    }