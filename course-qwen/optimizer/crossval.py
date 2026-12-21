"""跨轮外部验证：第一轮选配置，第二轮独立检验。

与共享接口 v1 的全量两轮查表完全分开：
* 选择阶段只读第一轮（round=1）的吞吐与显存增量；
* 检验阶段读取第二轮（round=2）同配置的实测吞吐与显存增量；
* “第二轮事后最优可行策略”只作为上界参考，它使用了第二轮数据，不能用于部署选择。

0 层按预算约定记 0 MiB，正层数使用该轮观测 delta_MiB。
"""

from __future__ import annotations

import argparse
import csv
import json
from time import perf_counter_ns
from pathlib import Path
from typing import Iterable, Sequence

from .dataset import (
    EXPECTED_TIERS,
    OFFLOAD_RELATIVE,
    DataInvalid,
    DataMissing,
    load_offload_rows,
)
from .search import OBJECTIVES

DEFAULT_BUDGETS = (0, 768, 1024, 1200, 1279, 1280, 1284, 1300, 1350, 1360, 1380, 1381, 1400, 1536, 2048)

FIELDS = (
    "objective",
    "budget_mib",
    "selection_stage",
    "selection_ngl",
    "selection_backend",
    "round1_pp256",
    "round1_tg64",
    "round1_delta_mib",
    "round2_actual_pp256",
    "round2_actual_tg64",
    "round2_delta_mib",
    "over_budget",
    "round2_oracle_ngl",
    "round2_oracle_pp256",
    "round2_oracle_tg64",
    "metric_name",
    "actual_metric",
    "oracle_metric",
    "gap_abs",
    "gap_pct",
    "selection_ms",
    "evaluation_stage",
    "fixed_ngl",
    "fixed_metric",
    "gain_vs_fixed_pct",
    "code_commit",
)

FAILURE_FIELDS = (
    "case_type",
    "objective",
    "budget_mib",
    "selection_ngl",
    "round1_delta_mib",
    "round2_delta_mib",
    "over_budget",
    "round2_oracle_ngl",
    "actual_metric",
    "oracle_metric",
    "gap_abs",
    "gap_pct",
    "note",
    "code_commit",
)


def _round_maps(rows: Sequence[dict]) -> dict[int, dict[int, dict[str, float]]]:
    maps: dict[int, dict[int, dict[str, float]]] = {1: {}, 2: {}}
    for row in rows:
        rnd = int(row["round"])
        ngl = int(row["ngl"])
        maps[rnd][ngl] = {
            "pp256": float(row["pp256"]),
            "tg64": float(row["tg64"]),
            "raw_delta": float(row["delta_MiB"]),
            "budget_delta": 0.0 if ngl == 0 else float(row["delta_MiB"]),
        }
    return maps


def _scores(data: dict[int, dict[str, float]], objective: str) -> dict[int, float]:
    max_pp = max(item["pp256"] for item in data.values())
    max_tg = max(item["tg64"] for item in data.values())
    if max_pp <= 0 or max_tg <= 0:
        raise DataInvalid("全集最大吞吐必须为正")
    if objective == "prompt":
        return {n: item["pp256"] for n, item in data.items()}
    if objective == "decode":
        return {n: item["tg64"] for n, item in data.items()}
    if objective == "balanced":
        return {
            n: 0.5 * (item["pp256"] / max_pp + item["tg64"] / max_tg)
            for n, item in data.items()
        }
    raise ValueError(objective)


def _select(
    data: dict[int, dict[str, float]], scores: dict[int, float], budget_mib: int
) -> int:
    feasible = [n for n in EXPECTED_TIERS if data[n]["budget_delta"] <= budget_mib]
    if not feasible:
        raise DataInvalid("预算内没有可行档位")
    # 目标降序 → 该轮显存增量升序 → 层数升序。
    return min(
        feasible,
        key=lambda n: (-scores[n], data[n]["budget_delta"], n),
    )


def cross_round_validation(
    data_root: Path | str,
    budgets: Iterable[int] = DEFAULT_BUDGETS,
    *,
    code_commit: str = "",
) -> tuple[list[dict], list[dict]]:
    """返回 (全部验证行, 失败/偏离案例行)。"""
    rows = load_offload_rows(data_root)
    round_data = _round_maps(rows)
    for rnd in (1, 2):
        if sorted(round_data[rnd]) != list(EXPECTED_TIERS):
            raise DataInvalid(f"第 {rnd} 轮档位不完整")

    results: list[dict] = []
    failures: list[dict] = []
    for objective in OBJECTIVES:
        score1 = _scores(round_data[1], objective)
        score2 = _scores(round_data[2], objective)
        for budget in budgets:
            if type(budget) is not int or budget < 0:
                raise ValueError("budget 应为非负整数")
            start = perf_counter_ns()
            chosen = _select(round_data[1], score1, budget)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            oracle = _select(round_data[2], score2, budget)
            r1 = round_data[1][chosen]
            r2 = round_data[2][chosen]
            o2 = round_data[2][oracle]
            over = int(r2["budget_delta"] > budget)
            if objective == "balanced":
                metric_name = "normalized_score"
                actual_metric = score2[chosen]
                oracle_metric = score2[oracle]
            elif objective == "prompt":
                metric_name = "pp256_tokens_s"
                actual_metric = r2["pp256"]
                oracle_metric = o2["pp256"]
            else:
                metric_name = "tg64_tokens_s"
                actual_metric = r2["tg64"]
                oracle_metric = o2["tg64"]
            gap_abs = actual_metric - oracle_metric
            gap_pct = (actual_metric / oracle_metric - 1.0) * 100.0
            if abs(gap_pct) < 0.005:
                gap_pct = 0.0
            row = {
                "objective": objective,
                "budget_mib": budget,
                "selection_stage": "round1",
                "selection_ngl": chosen,
                "selection_backend": "cpu" if chosen == 0 else "cuda",
                "round1_pp256": round(r1["pp256"], 3),
                "round1_tg64": round(r1["tg64"], 3),
                "round1_delta_mib": round(r1["budget_delta"], 3),
                "round2_actual_pp256": round(r2["pp256"], 3),
                "round2_actual_tg64": round(r2["tg64"], 3),
                "round2_delta_mib": round(r2["budget_delta"], 3),
                "over_budget": over,
                "round2_oracle_ngl": oracle,
                "round2_oracle_pp256": round(o2["pp256"], 3),
                "round2_oracle_tg64": round(o2["tg64"], 3),
                "metric_name": metric_name,
                "actual_metric": round(actual_metric, 4),
                "oracle_metric": round(oracle_metric, 4),
                "gap_abs": round(gap_abs, 4),
                "gap_pct": round(gap_pct, 3),
                "selection_ms": elapsed_ms,
                "evaluation_stage": "round2",
                "fixed_ngl": 0,
                "fixed_metric": round(score2[0], 4),
                "gain_vs_fixed_pct": "" if over else round((actual_metric / score2[0] - 1) * 100, 3),
                "code_commit": code_commit,
            }
            results.append(row)

            if over:
                failures.append(
                    {
                        "case_type": "预算超限（保留安全余量）",
                        "objective": objective,
                        "budget_mib": budget,
                        "selection_ngl": chosen,
                        "round1_delta_mib": round(r1["budget_delta"], 3),
                        "round2_delta_mib": round(r2["budget_delta"], 3),
                        "over_budget": over,
                        "round2_oracle_ngl": oracle,
                        "actual_metric": round(actual_metric, 4),
                        "oracle_metric": round(oracle_metric, 4),
                        "gap_abs": round(gap_abs, 4),
                        "gap_pct": round(gap_pct, 3),
                        "note": (
                            f"第一轮选择 {chosen} 层，观测增量 {r1['budget_delta']:g} MiB；"
                            f"第二轮同配置增量 {r2['budget_delta']:g} MiB，"
                            f"在 {budget} MiB 预算下超限。该案例保留，用于说明需预留安全余量。"
                        ),
                        "code_commit": code_commit,
                    }
                )
            elif gap_pct <= -0.05:
                failures.append(
                    {
                        "case_type": "跨轮排名变化（未超预算）",
                        "objective": objective,
                        "budget_mib": budget,
                        "selection_ngl": chosen,
                        "round1_delta_mib": round(r1["budget_delta"], 3),
                        "round2_delta_mib": round(r2["budget_delta"], 3),
                        "over_budget": over,
                        "round2_oracle_ngl": oracle,
                        "actual_metric": round(actual_metric, 4),
                        "oracle_metric": round(oracle_metric, 4),
                        "gap_abs": round(gap_abs, 4),
                        "gap_pct": round(gap_pct, 3),
                        "note": (
                            f"第一轮选 {chosen} 层，在第二轮同预算下落后于事后最优 "
                            f"{oracle} 层 {abs(gap_pct):.2f}%。"
                        ),
                        "code_commit": code_commit,
                    }
                )
    return results, failures


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _md_summary(results: Sequence[dict], failures: Sequence[dict], code_commit: str) -> str:
    lines = [
        "# 跨轮外部验证：第一轮选择、第二轮检验",
        "",
        f"- 代码提交：`{code_commit or '未标注'}`",
        f"- 数据源：`{OFFLOAD_RELATIVE}`",
        "- 复算命令：`python -m optimizer.crossval --data-root <DATA_ROOT> --out <OUT_DIR> --code-commit <SHORT_SHA>`",
        "- 口径：选择只用 round=1 的吞吐与观测显存增量；检验读取 round=2 同配置实测。"
        " `round2_oracle` 是使用 round=2 数据事后选出的可行最优上界，仅作参考，不用于部署决策。",
        "- 0 层按预算约定记 0 MiB；`over_budget` 按第二轮观测增量是否超过预算判定。",
        "",
        "- 固定策略始终使用 0 层卸载，预算增量按约定为零。收益按第二轮同目标指标相对固定值计算，超限不计收益。",
        "- 耗时用 perf_counter_ns 测量单次第一轮查表选择，排除文件读取、预计算评分与第二轮评估，随机器负载变化。",
        "",
        "## 全部验证结果",
        "",
    ]
    for objective in OBJECTIVES:
        subset = [r for r in results if r["objective"] == objective]
        lines += [
            f"### 目标 `{objective}`",
            "",
            "|预算 MiB|第一轮选择|第一轮增量|第二轮实测增量|超预算|固定0层|选参 ms|相对固定收益|第二轮实测|第二轮事后最优|差距|差距%|",
            "|" + "---:|" * 12,
        ]
        for r in subset:
            gain = "超限" if r["over_budget"] else f"{r['gain_vs_fixed_pct']:+.2f}%"
            metric_actual = r["actual_metric"]
            metric_oracle = r["oracle_metric"]
            unit = " token/s" if r["metric_name"] != "normalized_score" else ""
            lines.append(
                f"|{r['budget_mib']}|{r['selection_ngl']} 层|{r['round1_delta_mib']:g} MiB|"
                f"{r['round2_delta_mib']:g} MiB|{r['over_budget']}|"
                f"{r['fixed_metric']:.3f}{unit}|{r['selection_ms']:.6f}|{gain}|"
                f"{metric_actual:.3f}{unit}|{metric_oracle:.3f}{unit}（{r['round2_oracle_ngl']} 层）|"
                f"{r['gap_abs']:+.3f}{unit}|{r['gap_pct']:+.2f}%|"
            )
        lines.append("")
    lines += [
        "## 失败与偏离案例",
        "",
        f"共记录 {len(failures)} 条。预算超限与跨轮排名变化均保留，不删除失败案例。",
        "",
    ]
    over_rows = [f for f in failures if f["over_budget"]]
    if over_rows:
        lines += [
            "### 预算超限：保留安全余量",
            "",
            "|目标|预算 MiB|第一轮选择|第一轮增量|第二轮增量|固定0层|选参 ms|相对固定收益|第二轮实测|第二轮事后最优|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for f in over_rows:
            lines.append(
                f"|{f['objective']}|{f['budget_mib']}|{f['selection_ngl']} 层|"
                f"{f['round1_delta_mib']:g} MiB|{f['round2_delta_mib']:g} MiB|"
                f"{f['actual_metric']:.3f}|{f['oracle_metric']:.3f}（{f['round2_oracle_ngl']} 层）|"
            )
        lines += [
            "",
            "典型保留案例：第一轮 20 层观测增量为 1279 MiB，第二轮同配置为 1284 MiB，"
            "在 1280 MiB 预算下会超限。预算筛选是离线近似，不是驱动硬限额；部署应预留安全余量。",
            "",
        ]
    gap_rows = [f for f in failures if not f["over_budget"] and f["gap_pct"] < 0]
    if gap_rows:
        lines += [
            "### 跨轮排名变化（未超预算）",
            "",
            "|目标|预算 MiB|第一轮选择|第二轮事后最优|差距|差距%|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for f in gap_rows:
            lines.append(
                f"|{f['objective']}|{f['budget_mib']}|{f['selection_ngl']} 层|"
                f"{f['round2_oracle_ngl']} 层|{f['gap_abs']:+.3f}|{f['gap_pct']:+.2f}%|"
            )
        lines += [
            "",
            "这些行说明两轮样本波动会改变最优层数；单轮选择不一定等于第二轮可行最优。",
            "",
        ]
    lines += [
        "## 与共享接口 v1 的关系",
        "",
        "v1 的推荐使用两轮算术均值与两轮最大显存增量做全量查表，供三人联调；"
        "本验证把选择与检验分开，用于评估选择规则的泛化与预算超限风险，不修改 v1 的返回结构。",
        "",
    ]
    return "\n".join(lines)


def write_validation_artifacts(
    data_root: Path | str, out_dir: Path | str, *, code_commit: str = ""
) -> dict:
    results, failures = cross_round_validation(data_root, code_commit=code_commit)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "cross_round_validation.csv", FIELDS, results)
    _write_csv(out / "failure_cases.csv", FAILURE_FIELDS, failures)
    (out / "summary.md").write_text(
        _md_summary(results, failures, code_commit), encoding="utf-8"
    )
    metadata = {
        "code_commit": code_commit,
        "source": OFFLOAD_RELATIVE,
        "budgets": list(DEFAULT_BUDGETS),
        "rows": len(results),
        "failure_rows": len(failures),
        "over_budget_rows": sum(int(f["over_budget"]) for f in failures),
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.crossval",
        description="实验四第一轮选择、第二轮独立检验与预算超限检测",
    )
    parser.add_argument("--data-root", required=True, help="资料仓库 data/ 目录")
    parser.add_argument("--out", required=True, help="验证结果输出目录")
    parser.add_argument("--code-commit", default="", help="核心仓库代码提交号（写入 CSV/元数据）")
    args = parser.parse_args(argv)
    try:
        meta = write_validation_artifacts(args.data_root, args.out, code_commit=args.code_commit)
    except (DataMissing, DataInvalid) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
