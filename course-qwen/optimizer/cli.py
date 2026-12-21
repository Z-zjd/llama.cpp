"""命令行入口：推荐 JSON 输出到 stdout，候选表与排除原因输出到 stderr。

用法::

    python -m optimizer.cli --data-root <...>/data --objective decode --budget-mib 1400
    python -m optimizer.cli --data-root <...>/data --objective decode --budget-mib 1400 --table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .api import recommend
from .commands import build_bench_command
from .dataset import DataInvalid, DataMissing, load_offload_tiers
from .search import OBJECTIVES, rank_candidates


def _write_table(data_root: Path, objective: str, budget_mib: int) -> None:
    """把候选排名、被排除原因和命令预览写入 stderr。"""
    tiers = load_offload_tiers(data_root)
    ranked = rank_candidates(tiers, objective, budget_mib)
    best = next(item.tier for item in ranked if item.eligible)
    out = sys.stderr
    print(f"# 预算 {budget_mib} MiB · 目标 {objective}", file=out)
    print("# 候选（按目标降序；平局取更小显存，再取更少层）", file=out)
    print(f"{'排名':<4}{'层数':>4}{'后端':>6}{'显存MiB':>10}{'pp256':>10}{'tg64':>9}{'得分':>12}", file=out)
    for item in ranked:
        if not item.eligible:
            continue
        t = item.tier
        print(
            f"{item.rank:<4}{t.ngl:>4}{t.backend:>6}{t.gpu_delta_mib:>10g}"
            f"{t.pp256:>10.3f}{t.tg64:>9.3f}{item.score:>12.6f}",
            file=out,
        )
    excluded = [item for item in ranked if not item.eligible]
    print("# 被排除", file=out)
    if not excluded:
        print("（无）", file=out)
    for item in excluded:
        t = item.tier
        print(f"{t.ngl:>4} 层 {t.backend:<4} {item.excluded_reason}", file=out)
    print("# 推荐命令预览（仅参数列表，未执行）", file=out)
    print(json.dumps(build_bench_command(best.ngl), ensure_ascii=False), file=out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.cli",
        description="实验四 CUDA 卸载层数显存预算推荐（共享接口 v1）",
    )
    parser.add_argument("--data-root", required=True, help="资料仓库 data/ 目录")
    parser.add_argument("--objective", choices=OBJECTIVES, default="decode", help="优化目标")
    parser.add_argument("--budget-mib", type=int, required=True, help="显存增量预算，单位 MiB")
    parser.add_argument(
        "--table",
        action="store_true",
        help="在 stderr 输出候选表、被排除原因与命令预览；stdout 保持纯 JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_root = Path(args.data_root)
    result = recommend(
        {"version": 1, "objective": args.objective, "budget_mib": args.budget_mib},
        data_root=data_root,
    )
    if args.table:
        if result.get("ok"):
            try:
                _write_table(data_root, args.objective, args.budget_mib)
            except (DataMissing, DataInvalid) as exc:
                print(f"# 无法输出候选表：{exc}", file=sys.stderr)
        else:
            print(f"# 请求失败，无候选表：{result['error']['message']}", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
