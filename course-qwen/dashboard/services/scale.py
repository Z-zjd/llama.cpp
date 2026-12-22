"""实验六：三种模型规模、提示敏感性补测与显存会话口径。"""

from __future__ import annotations

from pathlib import Path

from .errors import DataInvalid, DataMissing
from .io_utils import read_json, parse_float, parse_int, read_csv_records, require_non_negative, require_positive
from .paths import EXPERIMENT_BY_KEY, discover_experiment_dir
from .stats import mean, median, sample_sd

SIZES = ("0.6B", "1.7B", "4B")
ROUNDS = (1, 2, 3)
TOKENS = (256, 1024)
RUN_COLUMNS = (
    "size", "round", "offload", "tokens", "ttft_ms",
    "prompt_ts", "decode_ts", "session_gpu_delta_MiB",
)


def _load_quiz(path: Path, expected_size: str) -> list[dict]:
    if not path.is_file():
        raise DataMissing(f"缺少 {expected_size} 试题文件 {path.name}", path=path)
    items = read_json(path)
    if not isinstance(items, list) or len(items) != 16:
        raise DataInvalid(f"{path.name} 应为 16 道题，实际 {len(items) if isinstance(items, list) else '非列表'}", path=path)
    quiz: list[dict] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("correct"), bool):
            raise DataInvalid(f"{path.name} 第 {index + 1} 题缺少布尔 correct", path=path)
        quiz.append(
            {
                "index": index + 1,
                "question": str(item.get("question", "")),
                "expected": item.get("expected"),
                "output": item.get("output"),
                "correct": bool(item["correct"]),
            }
        )
    return quiz


def load(root: Path) -> dict:
    spec = EXPERIMENT_BY_KEY["scale"]
    dir_path = discover_experiment_dir(root, spec)
    if dir_path is None:
        raise DataMissing(f"未找到{spec.title}目录：{spec.dir_name}", path=Path(root) / spec.dir_name)

    runs_path = dir_path / "runs.csv"
    raw = read_csv_records(runs_path, RUN_COLUMNS)
    if len(raw) != 18:
        raise DataInvalid(f"runs.csv 应为 3 规模 × 3 轮 × 2 输入长度共 18 行，实际 {len(raw)} 行", path=runs_path)

    parsed: list[dict] = []
    seen: set[tuple[str, int, int]] = set()
    for line_no, row in enumerate(raw, start=2):
        size = row["size"].strip()
        if size not in SIZES:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 size={size!r} 不在字符串标签 {SIZES} 中", path=runs_path)
        round_no = parse_int(row["round"], "round", path=runs_path, line=line_no)
        tokens = parse_int(row["tokens"], "tokens", path=runs_path, line=line_no)
        if round_no not in ROUNDS:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 round={round_no} 不在 {{1,2,3}} 中", path=runs_path)
        if tokens not in TOKENS:
            raise DataInvalid(f"runs.csv 第 {line_no} 行 tokens={tokens} 不在 {{256,1024}} 中", path=runs_path)
        key = (size, round_no, tokens)
        if key in seen:
            raise DataInvalid(f"runs.csv 重复记录：size={size}, round={round_no}, tokens={tokens}", path=runs_path)
        seen.add(key)
        parsed.append(
            {
                "size": size,
                "round": round_no,
                "offload": row["offload"].strip(),
                "tokens": tokens,
                "ttft_ms": require_non_negative(parse_float(row["ttft_ms"], "ttft_ms", path=runs_path, line=line_no), "ttft_ms", path=runs_path, line=line_no),
                "prompt_ts": require_positive(parse_float(row["prompt_ts"], "prompt_ts", path=runs_path, line=line_no), "prompt_ts", path=runs_path, line=line_no),
                "decode_ts": require_positive(parse_float(row["decode_ts"], "decode_ts", path=runs_path, line=line_no), "decode_ts", path=runs_path, line=line_no),
                "session_gpu_delta_MiB": require_non_negative(parse_float(row["session_gpu_delta_MiB"], "session_gpu_delta_MiB", path=runs_path, line=line_no), "session_gpu_delta_MiB", path=runs_path, line=line_no),
            }
        )
    if len(seen) != 18:
        raise DataInvalid("runs.csv 未覆盖 3 规模 × 3 轮 × 2 输入长度全部组合", path=runs_path)

    memory_rows: list[dict] = []
    for size in SIZES:
        by_round: dict[int, float] = {}
        for round_no in ROUNDS:
            items = [row for row in parsed if row["size"] == size and row["round"] == round_no]
            if len(items) != 2 or {item["tokens"] for item in items} != set(TOKENS):
                raise DataInvalid(f"{size} 第 {round_no} 轮应包含 256 与 1024 两种输入", path=runs_path)
            values = {item["session_gpu_delta_MiB"] for item in items}
            if len(values) != 1:
                raise DataInvalid(
                    f"{size} 第 {round_no} 轮两条记录的会话显存不一致；同一会话应只计一次显存",
                    path=runs_path,
                )
            by_round[round_no] = items[0]["session_gpu_delta_MiB"]
        memory_rows.append(
            {
                "size": size,
                "memory_by_round": by_round,
                "memory_median_mib": median(by_round.values()),
                "memory_min_mib": min(by_round.values()),
                "memory_max_mib": max(by_round.values()),
                "rounds_counted": len(by_round),
            }
        )

    summary_rows: list[dict] = []
    for size in SIZES:
        for tokens in TOKENS:
            items = [row for row in parsed if row["size"] == size and row["tokens"] == tokens]
            if len(items) != 3:
                raise DataInvalid(f"{size} tokens={tokens} 应有 3 轮记录，实际 {len(items)} 轮", path=runs_path)
            summary_rows.append(
                {
                    "size": size,
                    "tokens": tokens,
                    "n": len(items),
                    "ttft_ms_mean": mean(item["ttft_ms"] for item in items),
                    "ttft_ms_sd": sample_sd(item["ttft_ms"] for item in items),
                    "prompt_ts_mean": mean(item["prompt_ts"] for item in items),
                    "prompt_ts_sd": sample_sd(item["prompt_ts"] for item in items),
                    "decode_ts_mean": mean(item["decode_ts"] for item in items),
                    "decode_ts_sd": sample_sd(item["decode_ts"] for item in items),
                }
            )

    quiz: dict[str, dict[str, list[dict]]] = {}
    no_example_dir = dir_path / "no-example"
    if not no_example_dir.is_dir():
        raise DataMissing("缺少提示敏感性补测目录 no-example/", path=no_example_dir)
    for size in SIZES:
        original = _load_quiz(dir_path / f"{size}-quiz.json", size)
        without_example = _load_quiz(no_example_dir / f"{size}-quiz.json", size)
        quiz[size] = {"original": original, "no_example": without_example}

    return {
        "spec": spec,
        "dir": dir_path,
        "summary_rows": summary_rows,
        "memory_rows": memory_rows,
        "raw_rows": parsed,
        "quiz": quiz,
        "files_used": ["runs.csv", "scale_models.json", "no-example/"] + [f"{s}-quiz.json" for s in SIZES],
        "note": "0.6B/1.7B/4B 均为字符串标签；三轮整卡显存增量按会话计算，每个 size+round 只计一次。",
    }