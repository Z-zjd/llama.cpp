"""实验五 · 上下文与 KV 缓存（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from services import kv
from services.errors import DashboardDataError
from views.common import (
    ARCHIVE_BADGE,
    bullet_lines,
    page_header,
    render_data_error,
    render_sources,
    require_root,
    show_table,
    style_figure,
)

_COLORS = {"f16": "#4C78A8", "q8_0": "#F58518", "q4_0": "#54A24B"}
_LABELS = {"f16": "F16", "q8_0": "Q8_0", "q4_0": "Q4_0"}


def _metric_chart(rows: list[dict], metric: str, sd_key: str, title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for fmt in kv.KV_FORMATS:
        items = [row for row in rows if row["kv"] == fmt]
        fig.add_trace(
            go.Scatter(
                x=[row["tokens"] for row in items],
                y=[row[metric] for row in items],
                error_y=dict(type="data", array=[row[sd_key] for row in items], visible=True),
                mode="lines+markers",
                name=_LABELS[fmt],
                line=dict(color=_COLORS[fmt], width=2),
                marker=dict(size=7),
            )
        )
    style_figure(fig, title=title, x_title="输入 tokens（对数刻度）", y_title=y_title, height=420)
    fig.update_xaxes(type="log", tickvals=list(kv.TOKEN_LEVELS), ticktext=[str(t) for t in kv.TOKEN_LEVELS])
    return fig


def render(data_root: Path | None) -> None:
    page_header("实验五 · 上下文与 KV 缓存", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = kv.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    slots = data["slot_summary"]
    f16_slot = slots["kv_mib"]["f16"]
    q4_slot = slots["kv_mib"]["q4_0"]
    q8_slot = slots["kv_mib"]["q8_0"]
    rows = data["summary_rows"]
    at_8192 = {row["kv"]: row for row in rows if row["tokens"] == 8192}

    st.subheader("研究问题")
    st.markdown(
        "固定 Qwen3-1.7B Q4_K_M、CUDA 全卸载与 8448 窗口，"
        "输入长度从 128 增至 8192 时，F16 / Q8_0 / Q4_0 三种 KV 缓存精度的首 token 延迟、输入吞吐与解码吞吐如何变化？"
        "独立窗口容量核验中实际分配的槽位与 KV MiB 是多少？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                f"**7 档长度 × 3 种 KV 精度**共 21 个组合（三轮均值 ± 样本标准差）。",
                f"**8448 槽位独立容量核验**：F16 **{f16_slot:.2f} MiB**，Q8_0 {q8_slot:.2f} MiB"
                f"（节省 {slots['savings_pct_vs_f16']['q8_0']:.2f}%），Q4_0 **{q4_slot:.2f} MiB**"
                f"（节省 {slots['savings_pct_vs_f16']['q4_0']:.2f}%）。",
                f"**8192 输入**：F16 首 token 延迟 {at_8192['f16']['ttft_ms']:.0f} ms、解码 {at_8192['f16']['tg']:.2f} token/s；"
                f"Q4_0 延迟 {at_8192['q4_0']['ttft_ms']:.0f} ms、解码 {at_8192['q4_0']['tg']:.2f} token/s。"
                "短输入延迟波动较大，不能只凭单个长度判定优劣。",
            ]
        )
    )

    st.subheader("固定窗口流式测量（由 summary.csv 动态生成，可缩放）")
    tabs = st.tabs(["首 token 延迟 TTFT（ms）", "输入吞吐 pp（token/s）", "生成吞吐 tg（token/s）"])
    with tabs[0]:
        st.plotly_chart(_metric_chart(rows, "ttft_ms", "ttft_sd", "首 token 延迟 vs 输入长度（均值 ± SD）", "ms"))
    with tabs[1]:
        st.plotly_chart(_metric_chart(rows, "pp", "pp_sd", "输入处理吞吐 vs 输入长度（均值 ± SD）", "token/s"))
    with tabs[2]:
        st.plotly_chart(_metric_chart(rows, "tg", "tg_sd", "逐词生成吞吐 vs 输入长度（均值 ± SD）", "token/s"))

    st.subheader("独立窗口容量核验（capacity.csv 单独成图）")
    capacity = data["capacity_rows"]
    budgets = list(kv.TOKEN_LEVELS)
    fig_cap = go.Figure()
    for fmt in kv.KV_FORMATS:
        items = {row["input_budget"]: row for row in capacity if row["format"] == fmt}
        fig_cap.add_trace(
            go.Bar(
                x=[str(b) for b in budgets],
                y=[items[b]["kv_MiB"] for b in budgets],
                name=_LABELS[fmt],
                marker_color=_COLORS[fmt],
                text=[f"{items[b]['kv_MiB']:.2f}" for b in budgets],
                textposition="outside",
                cliponaxis=False,
            )
        )
    style_figure(
        fig_cap,
        title="实际分配的 KV 容量（按运行时槽位计量，MiB）",
        x_title="输入预算 tokens",
        y_title="KV 容量（MiB）",
        height=440,
    )
    fig_cap.update_layout(barmode="group")
    st.plotly_chart(fig_cap)

    st.subheader("数据表")
    tab1, tab2 = st.tabs(["流式测量汇总（21 行）", "窗口容量核验（21 行）"])
    with tab1:
        show_table(
            [
                {
                    "tokens": row["tokens"],
                    "KV": _LABELS[row["kv"]],
                    "TTFT 均值 (ms)": round(row["ttft_ms"], 2),
                    "TTFT SD": round(row["ttft_sd"], 2),
                    "pp 均值 (token/s)": round(row["pp"], 2),
                    "pp SD": round(row["pp_sd"], 2),
                    "tg 均值 (token/s)": round(row["tg"], 2),
                    "tg SD": round(row["tg_sd"], 2),
                }
                for row in rows
            ]
        )
    with tab2:
        show_table(
            [
                {
                    "输入预算 tokens": row["input_budget"],
                    "申请窗口": row["requested_ctx"],
                    "实际槽位": row["allocated_cells"],
                    "格式": _LABELS[row["format"]],
                    "KV 容量 (MiB)": row["kv_MiB"],
                }
                for row in capacity
            ]
        )

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "输入为随机种子 42 的合成 token ID，不能据此评价回答质量；三轮样本较少，不把微小差距解读为稳定提升。",
                "独立容量核验（capacity）与流式测速分开：容量表是实际分配槽位对齐后的逻辑 KV 容量，不能视为已有同等数量有效历史 token。",
                "整卡显存增量包含模型、工作区和其他应用影响，每个会话跑 7 个长度，不能把会话峰值归给某一个长度。",
                "本组只改变 KV 精度，权重始终为 Q4_K_M；未对长文本任务做回答质量验证。",
            ]
        )
    )
    render_sources(data, root)