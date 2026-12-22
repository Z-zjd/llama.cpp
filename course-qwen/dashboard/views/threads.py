"""实验二 · CPU 多线程优化（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from services import threads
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


def render(data_root: Path | None) -> None:
    page_header("实验二 · CPU 多线程优化", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = threads.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    rows = data["rows"]
    fp = data["fastest_prompt"]
    fd = data["fastest_decode"]
    val = data["validation"]
    a, b = val["configs"]["A"], val["configs"]["B"]

    st.subheader("研究问题")
    st.markdown(
        "固定 Qwen3-1.7B Q4_K_M、CPU 后端（`-dev none -ngl 0`），在 1、2、4、8、12、16 六档线程下，"
        "输入处理与逐词生成是否存在不同的最优线程数？独立英文文本能否验证分阶段选择？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                f"**六档线程**（排除 `run=13` 末次 8 线程漂移复测后，每档两轮）：输入处理最快 **{fp['threads']} 线程**"
                f"（{fp['pp256_mean']:.2f} token/s），逐词生成最快 **{fd['threads']} 线程**（{fd['tg64_mean']:.2f} token/s）。",
                f"**独立文本验证**：A 固定 8 线程两段内部耗时合计均值 {a['sum_ms_mean']:.2f} ms，"
                f"B 输入 16 / 生成 4 为 {b['sum_ms_mean']:.2f} ms，平均减少 **{val['delta_ms']:.2f} ms（{val['sum_reduction_pct']:.2f}%）**。",
                f"提示处理均值下降 {val['prompt_reduction_pct']:.2f}%，解码均值下降 {val['eval_reduction_pct']:.2f}%；"
                f"六次标准输出 SHA-256 {'一致' if val['stdout_sha_consistent'] else '不一致'}。",
            ]
        )
    )

    st.subheader("图表（由 runs.csv 与 validation/timings.csv 动态生成，可缩放）")
    thread_values = [row["threads"] for row in rows]
    col1, col2 = st.columns(2)
    with col1:
        fig_pp = go.Figure(
            go.Scatter(
                x=thread_values,
                y=[row["pp256_mean"] for row in rows],
                error_y=dict(type="data", array=[row["pp256_sd"] for row in rows], visible=True),
                mode="lines+markers+text",
                text=[f"{row['pp256_mean']:.1f}" for row in rows],
                textposition="top center",
                line=dict(color="#4C78A8", width=2),
                marker=dict(size=8),
                name="pp256 均值 ± SD",
            )
        )
        fig_pp.add_vline(x=fp["threads"], line_dash="dash", line_color="#E45756")
        style_figure(fig_pp, title="输入处理吞吐 vs 线程数", x_title="线程数", y_title="token/s", height=380)
        fig_pp.update_xaxes(dtick=1)
        st.plotly_chart(fig_pp)
    with col2:
        fig_tg = go.Figure(
            go.Scatter(
                x=thread_values,
                y=[row["tg64_mean"] for row in rows],
                error_y=dict(type="data", array=[row["tg64_sd"] for row in rows], visible=True),
                mode="lines+markers+text",
                text=[f"{row['tg64_mean']:.1f}" for row in rows],
                textposition="top center",
                line=dict(color="#F58518", width=2),
                marker=dict(size=8),
                name="tg64 均值 ± SD",
            )
        )
        fig_tg.add_vline(x=fd["threads"], line_dash="dash", line_color="#E45756")
        style_figure(fig_tg, title="逐词生成吞吐 vs 线程数", x_title="线程数", y_title="token/s", height=380)
        fig_tg.update_xaxes(dtick=1)
        st.plotly_chart(fig_tg)

    fig_val = go.Figure()
    for key, label, color in (("prompt_ms_mean", "提示处理", "#72B7B2"), ("eval_ms_mean", "解码", "#F58518"), ("sum_ms_mean", "两段合计", "#4C78A8")):
        fig_val.add_trace(
            go.Bar(
                x=[f"A · {a['desc']}", f"B · {b['desc']}"],
                y=[a[key], b[key]],
                name=label,
                marker_color=color,
                text=[f"{a[key]:.1f}", f"{b[key]:.1f}"],
                textposition="outside",
                cliponaxis=False,
            )
        )
    style_figure(fig_val, title="独立文本验证：三次平均内部耗时（ms，不含加载/采样）", height=400, y_title="ms")
    fig_val.update_layout(barmode="group")
    st.plotly_chart(fig_val)

    st.subheader("数据表")
    display_rows = [
        {
            "线程数": row["threads"],
            "纳入轮次": "、".join(map(str, row["runs"])),
            "pp256 均值 (token/s)": round(row["pp256_mean"], 2),
            "pp256 SD": round(row["pp256_sd"], 2),
            "tg64 均值 (token/s)": round(row["tg64_mean"], 2),
            "tg64 SD": round(row["tg64_sd"], 2),
        }
        for row in rows
    ]
    show_table(display_rows)

    st.markdown("**独立文本验证明细**（`validation/timings.csv`）")
    show_table(
        [
            {
                "配置": item["config"],
                "run": item["run"],
                "tb（提示线程）": item["tb"],
                "t（生成线程）": item["t"],
                "输入 tokens": item["prompt_tokens"],
                "解码步数": item["eval_runs"],
                "提示 ms": item["prompt_ms"],
                "解码 ms": item["eval_ms"],
                "合计 ms": item["sum_ms"],
            }
            for item in val["rows"]
        ]
    )

    with st.expander("查看全部 13 行原始 runs.csv（含被排除的 run=13）"):
        show_table(
            [
                {
                    "run": row["run"],
                    "threads": row["threads"],
                    "pp256_tokens_s": round(row["pp256_tokens_s"], 3),
                    "tg64_tokens_s": round(row["tg64_tokens_s"], 3),
                    "是否纳入聚合": "否（末次复测，仅检查漂移）" if row["run"] == 13 else "是",
                }
                for row in data["raw_rows"]
            ]
        )

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "仅在 Ryzen 7 7745HX 平衡电源方案下测量，未绑核、未采集硬件计数器，不能单独归因于 SMT。",
                "独立验证只有一条 89 token 的英文输入与 3 次重复，不能代表所有负载；耗时为两段内部计算之和，不含加载、采样与界面开销。",
                "固定 8 线程末测（run=13）比首轮低约 7%，可能受温度与后台负载影响，已排除在六样本均值外。",
                "本页结论针对 CPU 后端；实验四固定 8 线程，两组线程数口径分开陈述。",
            ]
        )
    )
    render_sources(data, root)