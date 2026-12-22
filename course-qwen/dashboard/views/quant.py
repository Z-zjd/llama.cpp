"""实验一 · 量化精度与质量（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from services import quant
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
    page_header("实验一 · 量化精度与质量", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = quant.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    rows = data["rows"]
    by_key = {(row["precision"], row["backend"]): row for row in rows}
    cpu_f16 = by_key[("F16", "cpu")]
    cpu_q4 = by_key[("Q4_K_M", "cpu")]
    gpu_rows = [row for row in rows if row["backend"] == "gpu"]
    gpu_best_pp = max(gpu_rows, key=lambda row: row["pp256"])
    gpu_best_tg = max(gpu_rows, key=lambda row: row["tg64"])
    gpu_q4 = by_key[("Q4_K_M", "gpu")]
    quiz = data["quiz_counts"]
    quiz_text = "、".join(f"{p} {quiz[p]['correct']}/{quiz[p]['total']}" for p in quant.PRECISIONS)

    st.subheader("研究问题")
    st.markdown(
        "同一 Qwen3-1.7B F16 基线量化为 Q8_0、Q6_K、Q5_K_M、Q4_K_M 后，"
        "文件空间、输入处理（pp256）与逐词生成（tg64）吞吐、以及 16 道计算机组成小测如何变化？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                f"**CPU 生成**：Q4_K_M 均值 **{cpu_q4['tg64']:.2f} token/s**，F16 为 {cpu_f16['tg64']:.2f} token/s，"
                f"约 **{cpu_q4['tg_speedup_vs_f16']:.2f} 倍**；文件从 {cpu_f16['file_mib']:.1f} MiB 降至 "
                f"{cpu_q4['file_mib']:.1f} MiB，节省 **{cpu_q4['bytes_saved_pct']:.1f}%**。",
                f"**GPU（Vulkan）**：输入处理最快为 {gpu_best_pp['precision']}（{gpu_best_pp['pp256']:.2f} token/s）；"
                f"生成最快为 {gpu_best_tg['precision']}（{gpu_best_tg['tg64']:.2f} token/s）；"
                f"Q4_K_M 相对 F16 的生成加速为 {gpu_q4['tg_speedup_vs_f16']:.2f} 倍。",
                f"**16 题小测**（仅 Vulkan，严格纯数字匹配）：{quiz_text}；样本很小，不能据此推断通用能力提升。",
            ]
        )
    )

    st.subheader("图表（由原始 JSON 动态生成，可缩放）")
    precisions = list(quant.PRECISIONS)
    colors = {"cpu": "#4C78A8", "gpu": "#F58518"}
    fig = make_subplots(rows=1, cols=2, subplot_titles=("输入处理 pp256（token/s）", "逐词生成 tg64（token/s）"))
    for backend, label in (("cpu", "CPU"), ("gpu", "GPU（Vulkan）")):
        for col_index, metric in ((1, "pp256"), (2, "tg64")):
            values = [by_key[(p, backend)][metric] for p in precisions]
            fig.add_trace(
                go.Bar(
                    x=precisions,
                    y=values,
                    name=label,
                    legendgroup=backend,
                    showlegend=col_index == 1,
                    marker_color=colors[backend],
                    text=[f"{v:.1f}" for v in values],
                    textposition="outside",
                    cliponaxis=False,
                ),
                row=1,
                col=col_index,
            )
    style_figure(fig, title="五档量化 × 两种后端的阶段吞吐", height=490, y_title="token/s")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="right", x=1),
        margin=dict(t=70, b=60),
    )
    st.plotly_chart(fig)

    col1, col2 = st.columns(2)
    with col1:
        fig_size = go.Figure(
            go.Bar(
                x=precisions,
                y=[data["manifest"][p]["bytes"] / (1024 * 1024) for p in precisions],
                marker_color="#54A24B",
                text=[f"{data['manifest'][p]['bytes'] / (1024 * 1024):.0f}" for p in precisions],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_size, title="量化文件大小（MiB）", height=360, y_title="MiB")
        st.plotly_chart(fig_size)
    with col2:
        fig_quiz = go.Figure(
            go.Bar(
                x=precisions,
                y=[quiz[p]["correct"] for p in precisions],
                marker_color="#B279A2",
                text=[f"{quiz[p]['correct']}/{quiz[p]['total']}" for p in precisions],
                textposition="outside",
                cliponaxis=False,
            )
        )
        style_figure(fig_quiz, title="16 题小测答对数（仅 Vulkan）", height=360, y_title="答对题数")
        st.plotly_chart(fig_quiz)

    st.subheader("数据表")
    display_rows = [
        {
            "精度": row["precision"],
            "后端": row["backend_label"],
            "pp256 均值 (token/s)": round(row["pp256"], 2),
            "pp256 SD": round(row["pp256_sd"], 2),
            "tg64 均值 (token/s)": round(row["tg64"], 2),
            "tg64 SD": round(row["tg64_sd"], 2),
            "输入加速 vs F16": f"{row['pp_speedup_vs_f16']:.2f}×",
            "生成加速 vs F16": f"{row['tg_speedup_vs_f16']:.2f}×",
            "文件 (MiB)": round(row["file_mib"], 1),
            "节省": f"{row['bytes_saved_pct']:.1f}%",
        }
        for row in rows
    ]
    show_table(display_rows)

    st.markdown("**16 题小测明细（试题单独展示，严格匹配纯数字）**")
    st.markdown(
        "\n".join(
            f"- {p}：答对 {quiz[p]['correct']}/{quiz[p]['total']}"
            for p in quant.PRECISIONS
        )
    )
    selected = st.selectbox("选择精度查看逐题回答", precisions, key="quant_quiz_precision")
    quiz_rows = [
        {
            "题号": item["index"],
            "题目": item["question"],
            "标准答案": str(item["expected"]),
            "模型输出": str(item["output"]),
            "判定": "通过" if item["correct"] else "未通过",
        }
        for item in data["quiz"][selected]
    ]
    show_table(quiz_rows)

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "16 题小测同时考查格式遵循和答题表现，样本很小，不能推断通用知识准确率。",
                "GPU 组使用 Vulkan 发行包（JSON 的 backends 字段记录 Vulkan），不是 CUDA；CPU 与 GPU 分开比较。",
                "吞吐来自 llama-bench 的 avg_ts 均值，不含模型加载；小测只在 Vulkan 后端运行。",
                "1.7B 权重为自行由 F16 转换并量化的 GGUF，与实验六的 Unsloth 模型文件不同，不能跨实验拼接速度。",
            ]
        )
    )
    with st.expander("计量口径与字段"):
        st.markdown(
            "- 阶段由 `n_prompt` / `n_gen` 区分：`n_prompt=256, n_gen=0` 为 pp256；`n_prompt=0, n_gen=64` 为 tg64。\n"
            "- 文件大小来自 `manifest.json` 的 `bytes`；节省比例按 `1 − bytes / F16 bytes` 计算。\n"
            "- 加速比按同后端 tg64 / pp256 相对 F16 计算。"
        )
    render_sources(data, root)