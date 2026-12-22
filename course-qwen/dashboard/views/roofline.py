"""Read-only measured bandwidth and phase limits."""
import plotly.graph_objects as go
import streamlit as st

from services.roofline import LABELS, load
from views.common import page_header, require_root, style_figure


def render(data_root):
    page_header("Roofline · 推理性能分析", "实验三归档实测与模型估算 · Qwen3-1.7B Q4_K_M")
    root = require_root(data_root)
    if root is None:
        return
    try:
        rates, peak, rows, repeats, commit = load(root)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        st.warning(f"无法读取配套分析：{exc}")
        st.info("请恢复 data 同级的 analysis/optimizer/roofline 下的 bandwidth_raw.json 与 roofline_model.json。")
        return

    bw = rates["vram_read"]
    ridge = peak * 1000 / bw
    cols = st.columns(3)
    cols[0].metric("CPU 读取 · GB/s", f"{rates['read']:.3f}")
    cols[1].metric("显存读取 · GB/s", f"{bw:.3f}")
    cols[2].metric("GPU 拐点 · FLOP/B", f"{ridge:.2f}")
    st.caption(f"GPU 算力采用标称 FP32 {peak:g} TFLOP/s。带宽按 {repeats} 轮中位耗时复算。")
    st.subheader("输入处理与逐词生成落在哪个区域？")
    fig = go.Figure()
    fig.add_scatter(x=[0.1, ridge, 1000], y=[0.1 * bw / 1000, peak, peak],
                    mode="lines", name="GPU 模型上界", line_color="#64748B")
    fig.add_vline(x=ridge, line_dash="dot", line_color="#94A3B8")
    for backend, color in (("cuda", "#087F79"), ("vulkan", "#345DC6")):
        group = [r for r in rows if r["backend"] == backend]
        fig.add_scatter(x=[r["arithmetic_intensity"] for r in group],
                        y=[r["achieved_effective_flops_tflops"] for r in group],
                        text=[r["phase"] for r in group], mode="markers", name=backend.upper(),
                        marker=dict(size=12, color=color),
                        hovertemplate="%{text} · %{x:.2f} FLOP/B · %{y:.3f} TFLOP/s<extra>%{fullData.name}</extra>")
    style_figure(fig, x_title="算术强度 · FLOP/B", y_title="有效算力估算 · TFLOP/s")
    fig.update_layout(xaxis_type="log", yaxis_type="log", hovermode="closest")
    st.plotly_chart(fig)
    for row in rows:
        if row["backend"] == "cuda":
            intensity = row["arithmetic_intensity"]
            limit = "算力" if intensity >= ridge else "带宽"
            st.write(f"**{row['phase']}** · {intensity:.2f} FLOP/B，模型取{limit}边界，CUDA 观测占比 {row['percent_of_ceiling']:.2f}%。")

    st.subheader("三后端吞吐对照")
    phase = st.radio("阶段", ["pp256", "tg64"], horizontal=True)
    subset = [r for r in rows if r["phase"] == phase]
    bars = go.Figure()
    for field, label, color in (("observed_tokens_s", "实测", "#087F79"),
                                ("roofline_ceiling_tokens_s", "模型边界", "#94A3B8")):
        bars.add_bar(name=label, x=[r["backend"].upper() for r in subset],
                     y=[r[field] for r in subset], texttemplate="%{y:.2f}", marker_color=color)
    st.plotly_chart(style_figure(bars, y_title="token/s", height=340))
    st.caption("CPU 仅以单线程 memcmp 标出带宽参考线，推理使用 8 线程。占比不能证明硬件饱和。")

    st.subheader("八项带宽实测")
    bandwidth = go.Figure(go.Bar(y=list(LABELS.values()), x=[rates[k] for k in LABELS],
                                 orientation="h", texttemplate="%{x:.3f}", textposition="outside",
                                 marker_color=["#345DC6"] * 3 + ["#087F79"] * 3 + ["#B45309"] * 2))
    bandwidth.update_xaxes(range=[0, max(rates.values()) * 1.2])
    bandwidth.update_yaxes(autorange="reversed")
    st.plotly_chart(style_figure(bandwidth, x_title="GB/s").update_layout(hovermode="closest"))
    st.caption("PCIe 为页锁定内存单向传输，单独展示。模型权重常驻显存时按本地读取带宽建模。")
    st.caption(f"来源 {root.parent / 'analysis/optimizer/roofline'} · bandwidth_raw.json / roofline_model.json · 建模版本 {commit}")
