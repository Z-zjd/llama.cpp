"""组员二离线平台入口：Streamlit 页面导航、数据源设置与页面分发。

启动示例（在包含 llama.cpp 与资料仓库的父目录，或任意目录）：
    python -m streamlit run course-qwen/dashboard/app.py --server.address 127.0.0.1
数据源优先读取环境变量 QWEN_DATA_ROOT，也可在左侧手动应用本地数据目录。
"""

from __future__ import annotations

import sys
from pathlib import Path

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Qwen3 推理优化实验平台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

from services import paths  # noqa: E402
from views import (  # noqa: E402
    archive,
    backends,
    home,
    kv,
    monitor,
    offload,
    preexperiment,
    quant,
    recommend,
    runner,
    roofline,
    scale,
    threads,
)
from views.common import NAV_ITEMS, PAGE_ID_BY_LABEL, PAGE_LABEL_BY_ID  # noqa: E402

_RENDERERS = {
    "home": home.render,
    "quant": quant.render,
    "threads": threads.render,
    "backends": backends.render,
    "offload": offload.render,
    "kv": kv.render,
    "scale": scale.render,
    "archive": archive.render,
    "recommend": recommend.render,
    "monitor": monitor.render,
    "runner": runner.render,
    "roofline": roofline.render,
    "preexperiment": preexperiment.render,
}


def _sync_page_query() -> None:
    label = st.session_state.get("nav_label")
    page_id = PAGE_ID_BY_LABEL.get(label)
    if page_id:
        try:
            st.query_params["page"] = page_id
        except Exception:
            pass


def main() -> None:
    auto_root = paths.resolve_data_root()

    if "nav_label" not in st.session_state:
        st.session_state["nav_label"] = PAGE_LABEL_BY_ID["home"]
    try:
        query_page = st.query_params.get("page")
        if isinstance(query_page, list):
            query_page = query_page[0] if query_page else None
    except Exception:
        query_page = None
    if query_page in PAGE_LABEL_BY_ID and st.session_state.get("_applied_query_page") != query_page:
        st.session_state["nav_label"] = PAGE_LABEL_BY_ID[query_page]
        st.session_state["_applied_query_page"] = query_page

    if "next_page" in st.session_state:
        st.session_state["nav_label"] = st.session_state.pop("next_page")

    if "data_root_input" not in st.session_state:
        st.session_state["data_root_input"] = str(auto_root) if auto_root else ""

    def _apply_data_root() -> None:
        value = str(st.session_state.get("data_root_input", "")).strip()
        st.session_state["data_root_override"] = str(paths.normalize_root(value)) if value else ""

    def _reset_data_root() -> None:
        st.session_state["data_root_override"] = ""
        st.session_state["data_root_input"] = str(auto_root) if auto_root else ""

    st.sidebar.title("实验平台导航")
    st.sidebar.caption("组员二 · 离线优先 · 原始数据只读")
    st.sidebar.radio(
        "页面",
        options=[label for _, label in NAV_ITEMS],
        key="nav_label",
        on_change=_sync_page_query,
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown("**数据源（只读）**")
    st.sidebar.text_input(
        "本地数据目录",
        key="data_root_input",
        help="指向资料仓库 data/ 目录或本地副本；优先使用环境变量 QWEN_DATA_ROOT。",
    )
    btn_cols = st.sidebar.columns(2)
    btn_cols[0].button("应用数据目录", on_click=_apply_data_root, key="apply_data_root_btn", width="stretch")
    btn_cols[1].button("恢复默认", on_click=_reset_data_root, key="reset_data_root_btn", width="stretch")

    override = str(st.session_state.get("data_root_override", "") or "").strip()
    active_root = paths.normalize_root(override) if override else auto_root
    # A recommendation and its handoff belong to one archive only.
    source = str(active_root) if active_root else None
    if st.session_state.get("active_archive") != source:
        st.session_state.pop("recommend_last", None)
        st.session_state.pop("runner_pending_spec", None)
        st.session_state["active_archive"] = source
    if active_root is None:
        st.sidebar.warning("未找到数据目录：请手动输入资料仓库 data/ 的本地路径并应用。")
    elif Path(active_root).is_dir():
        st.sidebar.caption(f"当前数据源：`{active_root}`")
    else:
        st.sidebar.error(f"数据目录不存在：{active_root}")

    st.sidebar.divider()
    st.sidebar.caption(
        "仅绑定 127.0.0.1 · 缓存写用户本地缓存目录 · "
        "不修改原始归档，不向资料仓库写入运行结果。"
    )

    choice = st.session_state.get("nav_label", PAGE_LABEL_BY_ID["home"])
    page_id = PAGE_ID_BY_LABEL.get(choice, "home")
    _RENDERERS[page_id](active_root)


main()