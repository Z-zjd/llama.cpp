"""首页：项目、数据来源、设备环境与六个实验入口。"""

from __future__ import annotations

import platform
from pathlib import Path

import psutil
import streamlit as st

from services import monitor, paths, preexperiment
from services.errors import DashboardDataError
from views.common import (
    MODE_LEGEND,
    PAGE_LABEL_BY_ID,
    go_to,
)

_EXPERIMENT_DESC = {
    "quant": "Qwen3-1.7B 五档权重：文件字节、CPU/Vulkan 吞吐与 16 题小测",
    "threads": "CPU 六档线程：排除 run=13 后聚合，独立文本验证",
    "backends": "CPU / Vulkan / CUDA 三轮均值与显存中位数",
    "offload": "CUDA 九档卸载层数：两轮均值、峰值显存与逐层放置核验",
    "kv": "7 档输入长度 × 3 种 KV 精度，与 8448 槽位容量核验",
    "scale": "0.6B / 1.7B / 4B 三种规模、提示敏感性补测与显存口径",
}


def _device_card() -> None:
    st.subheader("设备环境（本机实时探测）")
    memory = psutil.virtual_memory()
    cols = st.columns(4)
    cols[0].metric("操作系统", platform.system(), platform.release())
    cols[1].metric("Python", platform.python_version())
    cols[2].metric("CPU 逻辑核心", psutil.cpu_count(logical=True), f"物理 {psutil.cpu_count(logical=False)}")
    cols[3].metric("内存总量", f"{memory.total / (1024 ** 3):.1f} GiB")
    gpu = monitor.collect_gpu(timeout=1.5)
    if gpu["available"]:
        for item in gpu["gpus"]:
            st.caption(
                f"GPU {item['index']}：{item['name']}　｜　利用率 {item['utilization_gpu_pct']:.0f}%　｜　"
                f"显存 {item['memory_used_mib']:.0f} / {item['memory_total_mib']:.0f} MiB"
            )
    else:
        st.info(gpu["message"])


def render(data_root: Path | None) -> None:
    st.title("Qwen3 量化与异构推理性能优化 · 实验管理与可视化平台")
    st.caption(
        "课程项目《基于 llama.cpp 的 Qwen3 大语言模型量化与异构推理性能优化研究》· 组员二交付　｜　"
        "仅绑定本机 127.0.0.1　｜　原始归档只读，不写回资料仓库"
    )
    st.info(MODE_LEGEND)

    if data_root is None:
        st.error("未配置数据源目录：未设置 QWEN_DATA_ROOT，也未自动找到资料仓库 data/ 目录。")
        st.info("请在左侧“数据源”输入资料仓库 data/ 的本地路径并点击“应用数据目录”。")
        root = None
    else:
        root = Path(data_root)
        st.markdown(f"**数据来源：** `{root}`")
        if not root.is_dir():
            st.error(f"数据源目录不存在：{root}")
            root = None

    st.subheader("六个正式实验入口")
    entries = paths.scan_experiments(root) if root is not None else [
        {"spec": spec, "path": None, "exists": False, "expected_path": None}
        for spec in paths.EXPERIMENTS
    ]
    for row_start in range(0, 6, 3):
        cols = st.columns(3)
        for col, entry in zip(cols, entries[row_start:row_start + 3]):
            spec = entry["spec"]
            with col:
                with st.container(border=True):
                    st.markdown(f"**{spec.title}**")
                    st.caption(_EXPERIMENT_DESC.get(spec.key, ""))
                    if entry["exists"]:
                        st.markdown("🟦 **归档实测 · 已发现**")
                        st.code(str(entry["path"]), language=None)
                    else:
                        st.markdown("⬜ **缺失 · 未找到实验目录**")
                        if entry["expected_path"] is not None:
                            st.caption(f"预期位置：{entry['expected_path']}")
                    st.button(
                        f"进入{spec.short_title}",
                        key=f"home_go_{spec.key}",
                        on_click=go_to,
                        args=(spec.key,),
                        width="stretch",
                    )

    st.subheader("环境预实验（单列，不计入六组正式实验）")
    with st.container(border=True):
        pre_dir = paths.discover_pre_experiment_dir(root) if root is not None else None
        if pre_dir is not None:
            st.markdown("🟦 **已发现环境预实验**：Qwen3-0.6B Q8_0，8 线程；仅用于验证运行环境。")
            try:
                pre = preexperiment.load(root)
                cols = st.columns(2)
                for col, row in zip(cols, pre["rows"]):
                    col.metric(
                        f"{row['backend']} · pp256 / tg64（token/s）",
                        f"{row['pp256']:.2f} / {row['tg64']:.2f}",
                    )
            except DashboardDataError as exc:
                st.warning(f"预实验文件不完整：{exc.message}")
            st.button("查看预实验（单列页）", key="home_go_pre", on_click=go_to, args=("preexperiment",), width="stretch")
        else:
            st.markdown("⬜ 未找到预实验目录 `20261216-195346`（不影响六组正式实验）。")

    st.subheader("平台功能")
    cols = st.columns(4)
    labels = [
        ("archive", "归档索引与导出", "SQLite 本地索引、筛选、对照、原始记录与 UTF-8 CSV"),
        ("recommend", "参数推荐（实验四）", "真实接口 optimizer.api.recommend / 显式模拟预览"),
        ("monitor", "本机监控", "psutil CPU/内存；nvidia-smi GPU，不可用时明确降级"),
        ("runner", "执行任务（受控测速）", "参数预览、显式点击启动、隔离输出、可取消本人任务"),
    ]
    for col, (page_id, title, desc) in zip(cols, labels):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)
                st.button(
                    "打开",
                    key=f"home_open_{page_id}",
                    on_click=go_to,
                    args=(page_id,),
                    width="stretch",
                )

    st.button("查看 Roofline 与八项带宽实测", on_click=go_to, args=("roofline",), width="stretch")
    _device_card()
    with st.expander("导航说明"):
        st.markdown("\n".join(f"- {label}" for _, label in [
            (page_id, PAGE_LABEL_BY_ID[page_id]) for page_id, _ in [
                ("quant", "实验一"), ("threads", "实验二"), ("backends", "实验三"),
                ("offload", "实验四"), ("kv", "实验五"), ("scale", "实验六"),
            ]
        ]))