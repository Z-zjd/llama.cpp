"""Read only completed llama-bench pp256/tg64 output."""
import json
import math
from pathlib import Path


def parse_result(directory):
    rows = json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("需要 pp256 和 tg64 两条测速结果")
    phases = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("测速记录格式错误")
        phase = {(256, 0): "pp256", (0, 64): "tg64"}.get((row.get("n_prompt"), row.get("n_gen")))
        samples = row.get("samples_ts")
        if not phase or phase in phases or not isinstance(samples, list) or len(samples) != 3:
            raise ValueError("阶段重复、缺失或采样轮次不符")
        if not all(type(x) in (float, int) and math.isfinite(x) and x > 0
                   for x in [row.get("avg_ts"), *samples]):
            raise ValueError("吞吐必须是有限正数")
        phases[phase] = {"avg": row["avg_ts"], "samples": samples}
    return phases
