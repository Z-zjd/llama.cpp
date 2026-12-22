"""本机监控：psutil CPU/内存 + nvidia-smi GPU（实时测量，不可用时明确降级）。"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from services import monitor
from views.common import LIVE_BADGE, page_header


def _render_snapshot(timeout: float) -> None:
    snapshot = monitor.collect_snapshot(timeout=timeout)
    st.caption(f"上次刷新：{snapshot['timestamp']}（仅本机实时测量，不写入归档或索引）")
    system = snapshot["system"]
    st.subheader("CPU 与内存（psutil）")
    cols = st.columns(4)
    cols[0].metric("CPU 使用率", f"{system['cpu_percent']:.1f}%")
    cols[1].metric("逻辑 / 物理核心", f"{system['cpu_count_logical']} / {system['cpu_count_physical']}")
    cols[2].metric("内存使用率", f"{system['memory_percent']:.1f}%")
    cols[3].metric(
        "已用 / 总量（MiB）",
        f"{system['memory_used_mib']:.0f} / {system['memory_total_mib']:.0f}",
        f"可用 {system['memory_available_mib']:.0f} MiB",
    )

    st.subheader("GPU（nvidia-smi）")
    gpu = snapshot["gpu"]
    if not gpu["available"]:
        st.warning(gpu["message"])
        st.caption("GPU 监控不可用时不显示任何 0 值占位；下方保留原始采集结果供排查。")
    else:
        for item in gpu["gpus"]:
            with st.container(border=True):
                st.markdown(f"**GPU {item['index']} · {item['name']}**")
                gcols = st.columns(3)
                gcols[0].metric("GPU 利用率", f"{item['utilization_gpu_pct']:.0f}%")
                gcols[1].metric(
                    "显存",
                    f"{item['memory_used_mib']:.0f} / {item['memory_total_mib']:.0f} MiB",
                )
                if item["temperature_c"] is None:
                    gcols[2].metric("温度", "不可用")
                else:
                    gcols[2].metric("温度", f"{item['temperature_c']:.0f} °C")
    with st.expander("原始采集结果"):
        st.json({"timestamp": snapshot["timestamp"], "system": system, "gpu": gpu})


def render(data_root: Path | None) -> None:
    page_header("本机监控", LIVE_BADGE, "psutil + nvidia-smi；无 NVIDIA 驱动时显示“GPU 监控不可用”")
    controls = st.columns([1, 1, 1])
    with controls[0]:
        timeout = st.number_input(
            "nvidia-smi 超时（秒）",
            min_value=1.0,
            max_value=10.0,
            value=float(monitor.DEFAULT_TIMEOUT_S),
            step=0.5,
            key="monitor_timeout",
        )
    with controls[1]:
        interval = st.selectbox(
            "刷新间隔（秒）",
            options=[2, 5, 10, 30],
            index=1,
            key="monitor_interval",
        )
    with controls[2]:
        auto = st.toggle("自动刷新", value=False, key="monitor_auto")
        if not auto:
            st.button("刷新一次", key="monitor_refresh")

    if auto:
        @st.fragment(run_every=f"{int(interval)}s")
        def _live_body() -> None:
            _render_snapshot(float(timeout))

        _live_body()
        st.caption(f"自动刷新：每 {int(interval)} 秒调用一次本机采集（超时 {float(timeout):g} 秒）。")
    else:
        _render_snapshot(float(timeout))
        st.caption(f"手动刷新：可设置刷新间隔 {int(interval)} 秒并开启自动刷新。")