"""实验三 · 三后端对比（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from services import backends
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

_COLORS = {"cpu": "#7F7F7F", "vulkan": "#F58518", "cuda": "#54A24B"}


def render(data_root: Path | None) -> None:
    page_header("实验三 · 三后端对比", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = backends.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    rows = data["rows"]
    by_backend = {row["backend"]: row for row in rows}
    cpu, cuda, vulkan = by_backend["cpu"], by_backend["cuda"], by_backend["vulkan"]

    st.subheader("研究问题")
    st.markdown(
        "固定 Qwen3-1.7B Q4_K_M、8 线程、batch 2048/ubatch 512，"
        "CPU、Vulkan、CUDA 三个后端在输入处理（pp256）与逐词生成（tg64）上相差多少？整卡显存增量如何？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                f"**CUDA**：pp256 均值 **{cuda['pp256_mean']:.2f} token/s**、tg64 均值 **{cuda['tg64_mean']:.2f} token/s**；"
                f"相对 CPU 分别为 **{cuda['pp_speedup_vs_cpu']:.2f}×** 与 **{cuda['tg_speedup_vs_cpu']:.2f}×**。",
                f"**Vulkan**：pp256 {vulkan['pp256_mean']:.2f} token/s、tg64 {vulkan['tg64_mean']:.2f} token/s；"
                f"相对 CPU 为 {vulkan['pp_speedup_vs_cpu']:.2f}× 与 {vulkan['tg_speedup_vs_cpu']:.2f}×。",
                f"**整卡显存增量中位数（MiB）**：Vulkan {vulkan['gpu_delta_median']:.0f}，CUDA {cuda['gpu_delta_median']:.0f}；"
                "CPU 组不使用 GPU 卸载，显示为“—”（原始整卡波动保留在原始记录中）。",
            ]
        )
    )

    st.subheader("图表（由 runs.csv 三轮均值动态生成，可缩放）")
    backends_order = ["cpu", "vulkan", "cuda"]
    labels = [by_backend[b]["label"] for b in backends_order]
    col1, col2, col3 = st.columns(3)
    with col1:
        fig_pp = go.Figure(
            go.Bar(
                x=labels,
                y=[by_backend[b]["pp256_mean"] for b in backends_order],
                error_y=dict(type="data", array=[by_backend[b]["pp256_sd"] for b in backends_order], visible=True),
                marker_color=[_COLORS[b] for b in backends_order],
                text=[f"{by_backend[b]['pp256_mean']:.1f}" for b in backends_order],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_pp, title="输入处理 pp256（token/s）", height=360, y_title="token/s")
        st.plotly_chart(fig_pp)
    with col2:
        fig_tg = go.Figure(
            go.Bar(
                x=labels,
                y=[by_backend[b]["tg64_mean"] for b in backends_order],
                error_y=dict(type="data", array=[by_backend[b]["tg64_sd"] for b in backends_order], visible=True),
                marker_color=[_COLORS[b] for b in backends_order],
                text=[f"{by_backend[b]['tg64_mean']:.1f}" for b in backends_order],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_tg, title="逐词生成 tg64（token/s）", height=360, y_title="token/s")
        st.plotly_chart(fig_tg)
    with col3:
        gpu_backends = ["vulkan", "cuda"]
        fig_mem = go.Figure(
            go.Bar(
                x=[by_backend[b]["label"] for b in gpu_backends],
                y=[by_backend[b]["gpu_delta_median"] for b in gpu_backends],
                marker_color=[_COLORS[b] for b in gpu_backends],
                text=[f"{by_backend[b]['gpu_delta_median']:.0f}" for b in gpu_backends],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_mem, title="显存增量中位数（MiB）", height=360, y_title="MiB")
        st.plotly_chart(fig_mem)

    st.subheader("数据表")
    display_rows = []
    for backend in backends_order:
        row = by_backend[backend]
        display_rows.append(
            {
                "后端": row["label"],
                "轮次": row["n"],
                "pp256 均值 (token/s)": round(row["pp256_mean"], 2),
                "pp256 SD": round(row["pp256_sd"], 2),
                "输入加速 vs CPU": f"{row['pp_speedup_vs_cpu']:.2f}×",
                "tg64 均值 (token/s)": round(row["tg64_mean"], 2),
                "tg64 SD": round(row["tg64_sd"], 2),
                "生成加速 vs CPU": f"{row['tg_speedup_vs_cpu']:.2f}×",
                "显存增量中位数 (MiB)": "—" if row["gpu_delta_median"] is None else f"{row['gpu_delta_median']:.0f}",
            }
        )
    show_table(display_rows)

    with st.expander("查看 9 行逐轮原始记录"):
        show_table(
            [
                {
                    "round": row["round"],
                    "backend": row["backend"],
                    "pp256": row["pp256"],
                    "tg64": row["tg64"],
                    "gpu_delta_mib": row["gpu_delta_mib"],
                    "gpu_peak_degC": row["gpu_peak_degC"],
                }
                for row in data["raw_rows"]
            ]
        )
    st.caption(data["note"])

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "每阶段每后端 9 个样本（3 轮 × 3 次重复）；未采集内核级带宽或计算计数器，无法把差距归因于单一机制。",
                "显存增量为整卡峰值减启动前基线的三轮中位数，包含运行库、工作区和其他应用影响，也可能漏掉短时峰值。",
                "Vulkan 首轮输入均值波动明显（约 593–709 token/s），结论只覆盖本机本次测试。",
                "3 个后端均固定 8 线程，未采用实验二的分阶段线程寻优。",
            ]
        )
    )
    render_sources(data, root)