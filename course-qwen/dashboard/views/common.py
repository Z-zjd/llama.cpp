"""视图层共享组件：导航、数据性质标识、错误提示、图表主题与表格。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from services.errors import DashboardDataError

NAV_ITEMS: tuple[tuple[str, str], ...] = (
    ("home", "首页 · 总览"),
    ("quant", "实验一 · 量化精度"),
    ("threads", "实验二 · CPU 多线程"),
    ("backends", "实验三 · 三后端对比"),
    ("offload", "实验四 · CUDA 卸载层数"),
    ("kv", "实验五 · 上下文与 KV 缓存"),
    ("scale", "实验六 · 模型规模"),
    ("roofline", "Roofline · 性能建模"),
    ("archive", "归档索引与导出"),
    ("recommend", "参数推荐（实验四）"),
    ("monitor", "本机监控"),
    ("runner", "执行任务（受控测速）"),
    ("preexperiment", "预实验（单列）"),
)
PAGE_LABEL_BY_ID = dict(NAV_ITEMS)
PAGE_ID_BY_LABEL = {label: page_id for page_id, label in NAV_ITEMS}

ARCHIVE_BADGE = "数据性质：🟦 归档实测（只读）"
LIVE_BADGE = "数据性质：🟩 实时测量（本机）"
SIM_BADGE = "数据性质：🟨 模拟预览（共享样例，非实测、非实时推荐）"
MISSING_BADGE = "数据性质：⬜ 缺失值（给出位置与恢复方法，不显示为 0）"
MODE_LEGEND = (
    "🟦 归档实测：来自资料仓库六组原始数据的只读重算　｜　"
    "🟩 实时测量：本机 psutil / nvidia-smi　｜　"
    "🟨 模拟预览：任务书共享样例，仅用于联调界面　｜　"
    "⬜ 缺失值：显示原因、文件位置与恢复方法，不显示为 0"
)


def go_to(page_id: str) -> None:
    label = PAGE_LABEL_BY_ID.get(page_id)
    if label is None:
        return
    st.session_state["next_page"] = label
    try:
        st.query_params["page"] = page_id
    except Exception:
        pass
    st.rerun()


def require_root(data_root: Path | str | None) -> Path | None:
    """校验数据源目录；不可用时给出可读提示与恢复方法。"""
    if data_root is None:
        st.error("未配置数据源目录：未设置 QWEN_DATA_ROOT，也未自动找到资料仓库的 data/ 目录。")
        st.info(
            "请在左侧“数据源”输入本地数据目录并点击“应用数据目录”，"
            "或设置环境变量 QWEN_DATA_ROOT 后重启本页面。"
        )
        return None
    root = Path(data_root)
    if not root.is_dir():
        st.error(f"数据源目录不存在：{root}")
        st.info(
            "请确认路径指向资料仓库的 data/ 目录（不是其父目录），"
            "或在左侧重新选择本地数据目录。"
        )
        return None
    return root


def page_header(title: str, badge: str, subtitle: str | None = None) -> None:
    st.title(title)
    st.caption(badge + (f"　｜　{subtitle}" if subtitle else ""))


def render_data_error(exc: DashboardDataError, data_root: Path | str | None) -> None:
    st.error(f"数据不可用：{exc.message}")
    st.markdown(f"**文件位置：** `{exc.path}`" if exc.path is not None else "**文件位置：** 未确定")
    st.info(f"**恢复方法：** {exc.hint}")
    if data_root is not None:
        st.caption(f"当前数据源：{data_root}")


def render_sources(data: dict, data_root: Path | str | None) -> None:
    dir_path = data.get("dir")
    files = data.get("files_used", [])
    st.markdown("**来源（只读）：**")
    lines = []
    if dir_path is not None:
        base = Path(dir_path)
        for name in files:
            lines.append(f"- `{base / name}`")
    st.markdown("\n".join(lines))
    if data_root is not None:
        st.caption(f"数据源根目录：{data_root}")


def style_figure(fig: go.Figure, *, title: str | None = None, height: int = 420,
                 x_title: str | None = None, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)) if title else None,
        height=height,
        margin=dict(l=20, r=20, t=60 if title else 30, b=20),
        template="plotly_white",
        font=dict(family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    if x_title:
        fig.update_xaxes(title_text=x_title)
    if y_title:
        fig.update_yaxes(title_text=y_title)
    return fig


def show_table(rows: list[dict], columns: list[str] | None = None, *, height: int | None = None) -> None:
    df = pd.DataFrame(rows)
    if columns:
        df = df[columns]
    kwargs = {"hide_index": True, "width": "stretch"}
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def bullet_lines(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)