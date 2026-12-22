"""实验四 · CUDA 卸载层数与显存预算数据页（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from services import offload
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
    page_header("实验四 · CUDA 卸载层数", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = offload.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    tiers = data["tiers"]
    by_ngl = {tier["ngl"]: tier for tier in tiers}
    t0, t24, t29 = by_ngl[0], by_ngl[24], by_ngl[29]

    st.subheader("研究问题")
    st.markdown(
        "固定 Qwen3-1.7B Q4_K_M、8 线程与 b13369 CUDA 12.4，在 0、4、8、12、16、20、24、28、29 九档卸载层数下，"
        "输入处理与逐词生成吞吐、整卡显存增量如何变化？逐层放置是否与卸载层数一致？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                f"**24 层**：两轮均值输入 **{t24['pp256_mean']:.2f} token/s**、生成 **{t24['tg64_mean']:.2f} token/s**；"
                f"两轮观测显存增量最大值 **{t24['gpu_delta_max']:.0f} MiB**（决策口径取两轮最大）。",
                f"**29 层（全卸载）**：输入 {t29['pp256_mean']:.2f} token/s、生成 {t29['tg64_mean']:.2f} token/s，"
                f"两轮显存增量最大值 {t29['gpu_delta_max']:.0f} MiB；九档中两阶段均值均最高。",
                f"**0 层（CPU 备选）**：输入 {t0['pp256_mean']:.2f} token/s、生成 {t0['tg64_mean']:.2f} token/s；"
                f"预算口径记 0 MiB，原始两轮整卡最大波动 {t0['gpu_delta_max']:.1f} MiB 仍保留，不当作 GPU 权重占用。",
                "逐层核对：九档 `mapped_repeating + output = ngl` 全部成立，placement 日志中 CUDA0 分配的层数与 ngl 一致。",
            ]
        )
    )

    st.subheader("图表（由 runs.csv 动态计算，可缩放）")
    ngl_values = [tier["ngl"] for tier in tiers]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=ngl_values,
            y=[tier["pp256_mean"] for tier in tiers],
            name="pp256 均值（左轴）",
            marker_color="#4C78A8",
            text=[f"{tier['pp256_mean']:.0f}" for tier in tiers],
            textposition="outside",
            cliponaxis=False,
            error_y=dict(type="data", array=[tier["pp256_sd"] for tier in tiers], visible=True),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=ngl_values,
            y=[tier["tg64_mean"] for tier in tiers],
            name="tg64 均值（右轴）",
            mode="lines+markers+text",
            text=[f"{tier['tg64_mean']:.1f}" for tier in tiers],
            textposition="top center",
            line=dict(color="#F58518", width=2),
            marker=dict(size=8),
            error_y=dict(type="data", array=[tier["tg64_sd"] for tier in tiers], visible=True),
        ),
        secondary_y=True,
    )
    style_figure(fig, title="九档卸载层数的两阶段平均吞吐（两轮均值 ± SD）", x_title="GPU 卸载层数 ngl", height=460)
    fig.update_yaxes(title_text="pp256（token/s）", secondary_y=False)
    fig.update_yaxes(title_text="tg64（token/s）", secondary_y=True)
    fig.update_xaxes(dtick=4)
    st.plotly_chart(fig)

    fig_mem = go.Figure(
        go.Bar(
            x=ngl_values,
            y=[tier["gpu_delta_max"] for tier in tiers],
            marker_color="#54A24B",
            text=[f"{tier['gpu_delta_max']:.0f}" for tier in tiers],
            textposition="outside",
            cliponaxis=False,
            name="两轮观测显存增量最大值",
        )
    )
    style_figure(
        fig_mem,
        title="两轮观测整卡显存增量最大值（MiB；0 层为整卡波动，预算口径按 0 计）",
        x_title="GPU 卸载层数 ngl",
        y_title="MiB",
        height=400,
    )
    fig_mem.update_xaxes(dtick=4)
    st.plotly_chart(fig_mem)

    st.subheader("九档聚合表")
    show_table(
        [
            {
                "ngl": tier["ngl"],
                "后端": tier["backend"],
                "pp256 均值 (token/s)": round(tier["pp256_mean"], 2),
                "pp256 SD": round(tier["pp256_sd"], 2),
                "tg64 均值 (token/s)": round(tier["tg64_mean"], 2),
                "tg64 SD": round(tier["tg64_sd"], 2),
                "两轮显存最大 (MiB)": round(tier["gpu_delta_max"], 1),
                "预算口径显存 (MiB)": round(tier["budget_delta_mib"], 1),
                "buffer_MiB（非实测峰值）": round(tier["buffer_mib"], 2),
            }
            for tier in tiers
        ]
    )

    st.subheader("逐层核对（mapped_repeating 与 output）")
    show_table(
        [
            {
                "ngl": tier["ngl"],
                "reported_repeating": tier["reported_repeating"],
                "mapped_repeating": tier["mapped_repeating"],
                "output": tier["output"],
                "mapped + output": tier["mapped_repeating"] + tier["output"],
                "placement CUDA0 层数": None if tier["placement"] is None else tier["placement"]["cuda_count"],
                "placement CPU 层数": None if tier["placement"] is None else tier["placement"]["cpu_count"],
                "放置核验": "一致" if tier["placement_consistent"] else ("缺失" if tier["placement"] is None else "不一致"),
            }
            for tier in tiers
        ]
    )
    selected_ngl = st.selectbox("查看逐层放置日志 placement/nglXX.txt", list(offload.OFFLOAD_LEVELS), index=6, key="offload_placement_ngl")
    placement = data["placement_map"].get(selected_ngl)
    if placement is not None:
        st.caption(
            f"{placement['file']}：CUDA0 分配 {placement['cuda_count']} 层，CPU 分配 {placement['cpu_count']} 层；"
            f"CUDA0 层号 {placement['cuda_layers']}"
        )
        st.code(placement["text"], language="text")
    else:
        st.warning(f"缺少 placement/ngl{selected_ngl:02d}.txt，逐层放置证据不可用（不显示为 0）。")

    with st.expander("查看 18 行逐轮原始 runs.csv"):
        show_table(
            [
                {
                    "round": row["round"],
                    "ngl": row["ngl"],
                    "reported_repeating": row["reported_repeating"],
                    "mapped_repeating": row["mapped_repeating"],
                    "output": row["output"],
                    "pp256": row["pp256"],
                    "tg64": row["tg64"],
                    "buffer_MiB": row["buffer_MiB"],
                    "delta_MiB": row["delta_MiB"],
                    "peak_degC": row["peak_degC"],
                }
                for row in data["raw_rows"]
            ]
        )

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "显存预算只是离线筛选条件，不是驱动硬限额；观测峰值包含整卡其他进程与采样误差，实际部署需留显存余量。",
                "`buffer_MiB` 来自加载日志的设备模型缓冲区，不是实测峰值，也不包含全部运行期开销。",
                "0 层为 CPU 备选（backend=cpu、预算口径 0 MiB 是约定）；原始整卡波动仍保留。",
                "九档结果只适用于本机 Qwen3-1.7B Q4_K_M 与本次上下文设置，不能外推到所有模型或上下文长度。",
                "参数推荐页调用共享接口 `optimizer.api.recommend`；本页只展示归档数据，不在界面重写推荐算法。",
            ]
        )
    )
    render_sources(data, root)