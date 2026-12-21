"""预算过滤、三种目标排序、确定性平局规则与推荐结构生成。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .dataset import OFFLOAD_RELATIVE, TierRecord

OBJECTIVES = ("prompt", "decode", "balanced")


@dataclass(frozen=True)
class RankedCandidate:
    """带得分与排序信息的候选档位。"""

    tier: TierRecord
    score: float
    eligible: bool
    rank: int | None
    excluded_reason: str


def _num(value: float) -> int | float:
    """整数值输出为 int，其余保留浮点，便于 JSON 展示。"""
    rounded = round(float(value), 6)
    if rounded.is_integer():
        return int(rounded)
    return round(float(value), 3)


def metric_score(
    tier: TierRecord, objective: str, max_pp256: float, max_tg64: float
) -> float:
    """按目标计算得分；balanced 使用过滤前全集的最大值作分母。"""
    if objective == "prompt":
        return tier.pp256
    if objective == "decode":
        return tier.tg64
    if objective == "balanced":
        return 0.5 * (tier.pp256 / max_pp256 + tier.tg64 / max_tg64)
    raise ValueError(f"未知目标：{objective!r}")


def rank_candidates(
    tiers: Sequence[TierRecord], objective: str, budget_mib: int
) -> list[RankedCandidate]:
    """返回按目标降序排列的候选；被排除项附原因并置于末尾。

    排序键：目标得分降序 → 显存增量升序 → 层数升序。
    目标得分用未舍入值比较；balanced 的分母取过滤前九档全集。
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"目标应为 {OBJECTIVES} 之一，实际 {objective!r}")
    if not tiers:
        raise ValueError("没有可用的卸载档位")
    max_pp256 = max(t.pp256 for t in tiers)
    max_tg64 = max(t.tg64 for t in tiers)
    if max_pp256 <= 0 or max_tg64 <= 0:
        raise ValueError("全集最大吞吐必须为正")

    eligible: list[tuple[TierRecord, float]] = []
    excluded: list[RankedCandidate] = []
    for tier in tiers:
        score = metric_score(tier, objective, max_pp256, max_tg64)
        if tier.gpu_delta_mib <= budget_mib:
            eligible.append((tier, score))
        else:
            over = tier.gpu_delta_mib - budget_mib
            excluded.append(
                RankedCandidate(
                    tier=tier,
                    score=score,
                    eligible=False,
                    rank=None,
                    excluded_reason=f"超出预算 {over:g} MiB",
                )
            )
    eligible.sort(key=lambda pair: (-pair[1], pair[0].gpu_delta_mib, pair[0].ngl))
    ranked: list[RankedCandidate] = []
    for rank, (tier, score) in enumerate(eligible, start=1):
        ranked.append(
            RankedCandidate(
                tier=tier,
                score=score,
                eligible=True,
                rank=rank,
                excluded_reason="",
            )
        )
    excluded.sort(key=lambda item: (-item.score, item.tier.gpu_delta_mib, item.tier.ngl))
    return ranked + excluded


def _reason(objective: str, best: TierRecord, budget_mib: int) -> str:
    label = "0 层（CPU 备选）" if best.ngl == 0 else f"{best.ngl} 层"
    if objective == "prompt":
        detail = "平均输入处理吞吐最高"
    elif objective == "decode":
        detail = "平均生成吞吐最高"
    else:
        detail = "输入处理与生成两项归一化综合得分最高"
    return f"在 {budget_mib} MiB 预算内，{label}的{detail}。"


def recommend_from_tiers(
    tiers: Sequence[TierRecord], objective: str, budget_mib: int
) -> dict:
    """根据已聚合的九档记录生成共享接口成功对象。"""
    ranked = rank_candidates(tiers, objective, budget_mib)
    feasible = [item for item in ranked if item.eligible]
    if not feasible:
        raise ValueError("预算内没有可用档位（0 层 CPU 备选应始终可用）")
    best = feasible[0].tier
    return {
        "version": 1,
        "ok": True,
        "config": {
            "model": "Qwen3-1.7B",
            "weight": "Q4_K_M",
            "backend": best.backend,
            "threads": 8,
            "ngl": best.ngl,
        },
        "metrics": {
            "pp256": round(best.pp256, 3),
            "tg64": round(best.tg64, 3),
            "gpu_delta_mib": _num(best.gpu_delta_mib),
        },
        "source": OFFLOAD_RELATIVE,
        "reason": _reason(objective, best, budget_mib),
    }
