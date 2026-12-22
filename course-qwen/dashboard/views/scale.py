"""实验六 · 模型规模对照（归档实测）。"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from services import scale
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

_COLORS = {"0.6B": "#4C78A8", "1.7B": "#F58518", "4B": "#54A24B"}


def render(data_root: Path | None) -> None:
    page_header("实验六 · 模型规模对照", ARCHIVE_BADGE)
    root = require_root(data_root)
    if root is None:
        return
    try:
        data = scale.load(root)
    except DashboardDataError as exc:
        render_data_error(exc, root)
        return

    summary = data["summary_rows"]
    memory = data["memory_rows"]
    by_size_tokens = {(row["size"], row["tokens"]): row for row in summary}
    mem_by_size = {row["size"]: row for row in memory}
    quiz_counts = {
        size: {
            "original": sum(1 for item in data["quiz"][size]["original"] if item["correct"]),
            "no_example": sum(1 for item in data["quiz"][size]["no_example"] if item["correct"]),
            "total": len(data["quiz"][size]["original"]),
        }
        for size in scale.SIZES
    }

    st.subheader("研究问题")
    st.markdown(
        "同一发布者的 Qwen3 0.6B / 1.7B / 4B（Q4_K_M、CUDA 全卸载、F16 KV），"
        "在 256 与 1024 两种输入长度下，首 token 延迟、输入吞吐、生成吞吐和整卡显存增量如何随规模变化？"
        "移除格式示例后，16 题严格通过数如何变化？"
    )

    st.subheader("关键结果")
    st.markdown(
        bullet_lines(
            [
                "**1024 输入生成吞吐（三轮均值）**："
                + "、".join(
                    f"{size} 约 **{by_size_tokens[(size, 1024)]['decode_ts_mean']:.2f} token/s**"
                    for size in scale.SIZES
                )
                + "；0.6B/1.7B/4B 是字符串标签。",
                "**整卡显存增量中位数**（每个 size+round 只计一次）："
                + "、".join(f"{size} {mem_by_size[size]['memory_median_mib']:.0f} MiB" for size in scale.SIZES)
                + "；4B 约为 0.6B 的 "
                f"{mem_by_size['4B']['memory_median_mib'] / mem_by_size['0.6B']['memory_median_mib']:.2f} 倍。",
                "**16 题严格通过数（原提示 → 移除示例）**："
                + "、".join(
                    f"{size} {quiz_counts[size]['original']}/{quiz_counts[size]['total']} → "
                    f"{quiz_counts[size]['no_example']}/{quiz_counts[size]['total']}"
                    for size in scale.SIZES
                )
                + "；该评分同时衡量格式遵循与答题，不能当作通用知识准确率。",
            ]
        )
    )

    st.subheader("图表（由 runs.csv 与试题 JSON 动态生成，可缩放）")
    col1, col2 = st.columns(2)
    with col1:
        fig_decode = go.Figure()
        for size in scale.SIZES:
            fig_decode.add_trace(
                go.Bar(
                    x=["256 输入", "1024 输入"],
                    y=[
                        by_size_tokens[(size, 256)]["decode_ts_mean"],
                        by_size_tokens[(size, 1024)]["decode_ts_mean"],
                    ],
                    error_y=dict(
                        type="data",
                        array=[
                            by_size_tokens[(size, 256)]["decode_ts_sd"],
                            by_size_tokens[(size, 1024)]["decode_ts_sd"],
                        ],
                        visible=True,
                    ),
                    name=size,
                    marker_color=_COLORS[size],
                    text=[
                        f"{by_size_tokens[(size, 256)]['decode_ts_mean']:.1f}",
                        f"{by_size_tokens[(size, 1024)]['decode_ts_mean']:.1f}",
                    ],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
        style_figure(fig_decode, title="生成吞吐 vs 模型规模（均值 ± SD）", y_title="token/s", height=400)
        fig_decode.update_layout(barmode="group")
        st.plotly_chart(fig_decode)
    with col2:
        fig_mem = go.Figure(
            go.Bar(
                x=list(scale.SIZES),
                y=[mem_by_size[size]["memory_median_mib"] for size in scale.SIZES],
                error_y=dict(
                    type="data",
                    array=[
                        mem_by_size[size]["memory_max_mib"] - mem_by_size[size]["memory_min_mib"]
                        for size in scale.SIZES
                    ],
                    visible=True,
                ),
                marker_color=[_COLORS[size] for size in scale.SIZES],
                text=[f"{mem_by_size[size]['memory_median_mib']:.0f}" for size in scale.SIZES],
                textposition="outside",
                cliponaxis=False,
                name="三轮会话显存增量中位数",
            )
        )
        style_figure(fig_mem, title="整卡显存增量中位数（MiB，每个 size+round 计一次）", y_title="MiB", height=400)
        st.plotly_chart(fig_mem)

    st.subheader("数据表")
    show_table(
        [
            {
                "模型": row["size"],
                "输入 tokens": row["tokens"],
                "轮次": row["n"],
                "TTFT 均值 (ms)": round(row["ttft_ms_mean"], 2),
                "TTFT SD": round(row["ttft_ms_sd"], 2),
                "输入吞吐均值 (token/s)": round(row["prompt_ts_mean"], 2),
                "输入吞吐 SD": round(row["prompt_ts_sd"], 2),
                "生成吞吐均值 (token/s)": round(row["decode_ts_mean"], 2),
                "生成吞吐 SD": round(row["decode_ts_sd"], 2),
            }
            for row in summary
        ]
    )

    st.markdown("**显存口径核对：同一会话两条记录共享一个显存增量，不重复计入**")
    show_table(
        [
            {
                "模型": row["size"],
                "第 1 轮 (MiB)": row["memory_by_round"][1],
                "第 2 轮 (MiB)": row["memory_by_round"][2],
                "第 3 轮 (MiB)": row["memory_by_round"][3],
                "有效轮次": row["rounds_counted"],
                "中位数 (MiB)": row["memory_median_mib"],
            }
            for row in memory
        ]
    )

    st.subheader("提示敏感性补测（主目录 vs no-example/，分开统计）")
    fig_quiz = go.Figure()
    fig_quiz.add_trace(
        go.Bar(
            x=list(scale.SIZES),
            y=[quiz_counts[s]["original"] for s in scale.SIZES],
            name="原提示",
            marker_color="#4C78A8",
            text=[f"{quiz_counts[s]['original']}/16" for s in scale.SIZES],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_quiz.add_trace(
        go.Bar(
            x=list(scale.SIZES),
            y=[quiz_counts[s]["no_example"] for s in scale.SIZES],
            name="移除示例（no-example）",
            marker_color="#F58518",
            text=[f"{quiz_counts[s]['no_example']}/16" for s in scale.SIZES],
            textposition="outside",
            cliponaxis=False,
        )
    )
    style_figure(fig_quiz, title="严格通过数：原提示 vs 移除示例", y_title="通过题数 / 16", height=380)
    fig_quiz.update_layout(barmode="group")
    st.plotly_chart(fig_quiz)
    quiz_table = [
        {
            "模型": size,
            "原提示通过": f"{quiz_counts[size]['original']}/{quiz_counts[size]['total']}",
            "移除示例通过": f"{quiz_counts[size]['no_example']}/{quiz_counts[size]['total']}",
        }
        for size in scale.SIZES
    ]
    show_table(quiz_table)
    for size in scale.SIZES:
        with st.expander(f"{size} 逐题回答（原提示 / 移除示例）"):
            tab_original, tab_no_example = st.tabs(["原提示", "移除示例"])
            for tab, key in ((tab_original, "original"), (tab_no_example, "no_example")):
                with tab:
                    show_table(
                        [
                            {
                                "题号": item["index"],
                                "题目": item["question"],
                                "标准答案": str(item["expected"]),
                                "模型输出": str(item["output"]),
                                "判定": "通过" if item["correct"] else "未通过",
                            }
                            for item in data["quiz"][size][key]
                        ]
                    )

    with st.expander("查看 18 行逐轮原始 runs.csv"):
        show_table(
            [
                {
                    "size": row["size"],
                    "round": row["round"],
                    "offload": row["offload"],
                    "tokens": row["tokens"],
                    "ttft_ms": row["ttft_ms"],
                    "prompt_ts": round(row["prompt_ts"], 4),
                    "decode_ts": round(row["decode_ts"], 4),
                    "session_gpu_delta_MiB": row["session_gpu_delta_MiB"],
                }
                for row in data["raw_rows"]
            ]
        )

    st.subheader("限制")
    st.markdown(
        bullet_lines(
            [
                "三种模型来自 Unsloth Q4_K_M，与实验一自行转换的权重不是同一文件，不能与前五组速度或质量数据直接拼接。",
                "显存增量包含模型加载、预热与测速，按会话计算并在三轮取中位数；同一会话的 256/1024 两条记录不重复计显存。",
                "输入为合成 token ID，答案为贪心生成；16 题严格匹配纯数字，带单位或解释也判错，不能推断通用推理能力。",
                "0.6B 在原提示下全部输出 3，其中两题标准答案恰为 3；因此另开 no-example 独立会话，补测测速不计入主实验三轮均值。",
                "1.7B 文件与此前实验的本地转换版不同；规模标签 0.6B / 1.7B / 4B 为字符串。",
            ]
        )
    )
    render_sources(data, root)