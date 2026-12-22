"""环境预实验 20261216-195346：单列展示，不混入六组正式实验。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from services import preexperiment
from services.errors import DashboardDataError
from views.common import (
    ARCHIVE_BADGE,
    page_header,
    render_data_error,
    render_sources,
    require_root,
    show_table,
    style_figure,
)


def render(data_root: Path | None) -> None:
    page_header(
        "环境预实验（单列）· Qwen3-0.6B Q8_0",
        ARCHIVE_BADGE,
        "目录 20261216-195346 单独展示，不进入六组正式实验导航与索引",
    )
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = preexperiment.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    st.subheader("用途与边界")
    st.markdown(
        "本目录是运行环境预实验（Qwen3-0.6B Q8_0、8 线程、每项 3 次），仅用于验证 CPU 与 Vulkan 环境可用，"
        "**不属于六组正式实验**；不得与本平台其他实验的吞吐或显存数据拼接比较。"
    )

    st.subheader("关键结果（归档预实验数据，只读）")
    st.markdown(
        "- CPU：pp256 **{:.2f} token/s**、tg64 **{:.2f} token/s**。\n"
        "- Vulkan GPU：pp256 **{:.2f} token/s**、tg64 **{:.2f} token/s**。".format(
            data["rows"][0]["pp256"], data["rows"][0]["tg64"],
            data["rows"][1]["pp256"], data["rows"][1]["tg64"],
        )
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_pp = go.Figure(
            go.Bar(
                x=[row["backend"] for row in data["rows"]],
                y=[row["pp256"] for row in data["rows"]],
                marker_color=["#7F7F7F", "#F58518"],
                text=[f"{row['pp256']:.2f}" for row in data["rows"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_pp, title="预实验 · 输入处理 pp256（token/s）", height=360, y_title="token/s")
        st.plotly_chart(fig_pp)
    with col2:
        fig_tg = go.Figure(
            go.Bar(
                x=[row["backend"] for row in data["rows"]],
                y=[row["tg64"] for row in data["rows"]],
                marker_color=["#7F7F7F", "#F58518"],
                text=[f"{row['tg64']:.2f}" for row in data["rows"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_tg, title="预实验 · 逐词生成 tg64（token/s）", height=360, y_title="token/s")
        st.plotly_chart(fig_tg)

    show_table(
        [
            {
                "后端": row["backend"],
                "硬件": row["label"],
                "模型": row["model_filename"],
                "模型类型": row["model_type"],
                "pp256 (token/s)": round(row["pp256"], 2),
                "tg64 (token/s)": round(row["tg64"], 2),
                "线程": row["n_threads"],
                "加载后端库": row["backends"],
                "build": row["build_commit"],
            }
            for row in data["rows"]
        ]
    )
    if data["readme"]:
        st.caption(f"预实验 README：{data['readme']}")
    st.subheader("限制")
    st.markdown(
        "- 数据仅用于验证运行环境，样本为预实验口径，不能作为正式实验结论。\n"
        "- 预实验目录在首页和侧边栏单独标注，不参与归档索引、统计聚合或推荐计算。"
    )
    render_sources(data, root)