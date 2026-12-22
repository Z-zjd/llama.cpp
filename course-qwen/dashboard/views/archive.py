"""归档索引与导出：本地 SQLite 索引、筛选、对照、原始记录与 UTF-8 CSV。"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from services import index, paths
from services.errors import DashboardDataError
from services.storage import default_cache_dir
from views.common import (
    ARCHIVE_BADGE,
    page_header,
    require_root,
)

_EXPERIMENT_SHORT = {spec.key: spec.title for spec in paths.EXPERIMENTS}


def _experiment_label(key: str) -> str:
    return _EXPERIMENT_SHORT.get(key, key)


def render(data_root: Path | None) -> None:
    page_header("归档索引与导出", ARCHIVE_BADGE, "索引写入用户本地缓存目录，不写入资料仓库")
    root = require_root(data_root)
    if root is None:
        return

    cache_dir = default_cache_dir()
    st.caption(f"本地索引库：`{index.db_path(cache_dir)}`（六组正式实验；预实验 20261216-195346 不混入索引）")

    sync_key = f"archive_sync::{root}"
    if sync_key not in st.session_state:
        with st.spinner("正在同步六组归档到本地 SQLite 索引…"):
            try:
                st.session_state[sync_key] = index.sync_index(root, cache_dir=cache_dir)
            except DashboardDataError as exc:
                st.error(f"索引同步失败：{exc.message}")
                st.info(exc.hint)
                return
    stats = st.session_state[sync_key]

    if st.button("增量同步 / 检查源文件更新", key="archive_sync_button"):
        try:
            stats = index.sync_index(root, cache_dir=cache_dir)
            st.session_state[sync_key] = stats
            st.success(
                f"同步完成：总计 {stats['total']} 条，本次新增 {stats['inserted']} 条，"
                f"替换来源 {stats['replaced_sources']} 个，未变化来源 {stats['unchanged_sources']} 个，"
                f"移除 {stats['removed']} 条。"
            )
        except DashboardDataError as exc:
            st.error(f"索引同步失败：{exc.message}")
            st.info(exc.hint)

    cols = st.columns(5)
    cols[0].metric("索引记录总数", stats["total"])
    cols[1].metric("本次新增", stats["inserted"])
    cols[2].metric("替换来源", stats["replaced_sources"])
    cols[3].metric("未变化来源", stats["unchanged_sources"])
    cols[4].metric("移除记录", stats["removed"])
    st.caption(f"最近同步：{stats['last_sync']}　｜　数据源：{stats['data_root']}")
    if stats["missing_experiments"]:
        st.warning(
            "当前数据源缺少以下实验（其余页面与索引仍可使用）："
            + "、".join(_experiment_label(k) for k in stats["missing_experiments"])
        )
    if stats["errors"]:
        with st.expander(f"解析错误（{len(stats['errors'])} 个来源已跳过）"):
            for item in stats["errors"]:
                st.markdown(f"- `{item['path']}`：{item['message']}")

    conn = index.connect(cache_dir)
    try:
        exp_options = ["全部"] + index.distinct_values(conn, "experiment")
        model_options = ["全部"] + index.distinct_values(conn, "model")
        backend_options = ["全部"] + index.distinct_values(conn, "backend")

        filter_cols = st.columns(4)
        with filter_cols[0]:
            exp_choice = st.selectbox(
                "实验",
                exp_options,
                format_func=lambda v: "全部" if v == "全部" else _experiment_label(v),
                key="archive_filter_exp",
            )
        with filter_cols[1]:
            model_choice = st.selectbox("模型", model_options, key="archive_filter_model")
        with filter_cols[2]:
            backend_choice = st.selectbox("后端", backend_options, key="archive_filter_backend")
        with filter_cols[3]:
            text_query = st.text_input("配置/指标/来源关键词", key="archive_filter_text", placeholder="如 ngl, 24, cuda")

        rows = index.query_records(
            conn,
            experiment=None if exp_choice == "全部" else exp_choice,
            model=None if model_choice == "全部" else model_choice,
            backend=None if backend_choice == "全部" else backend_choice,
            text=text_query or None,
        )
        st.caption(f"筛选命中 {len(rows)} 条。")

        preview_rows = [
            {
                "id": row["id"],
                "实验": _experiment_label(row["experiment"]),
                "模型": row["model"],
                "后端": row["backend"],
                "轮次": "—" if row["round"] is None else str(row["round"]),
                "来源": row["source"],
                "记录号": row["record_no"],
                "配置": row["config_json"],
                "指标": row["metrics_json"],
            }
            for row in rows
        ]
        st.dataframe(preview_rows, hide_index=True, width="stretch", height=320)

        st.download_button(
            "导出筛选结果 CSV（UTF-8，含 BOM 便于 Excel 打开）",
            data=index.export_csv(rows),
            file_name="dashboard_records.csv",
            mime="text/csv",
            key="archive_download_csv",
            disabled=not rows,
        )

        st.subheader("对照（最多选择 4 条）")
        label_by_id = {
            row["id"]: (
                f"#{row['id']} · {_experiment_label(row['experiment'])} · {row['model']} · "
                f"{row['backend']} · {row['source']}#{row['record_no']}"
            )
            for row in rows
        }
        selected_ids = st.multiselect(
            "选择要对照的记录",
            options=[row["id"] for row in rows],
            format_func=lambda i: label_by_id.get(i, str(i)),
            max_selections=4,
            placeholder="搜索并选择记录（最多 4 条）",
            key="archive_compare_ids",
        )
        if selected_ids:
            selected_rows = index.records_by_ids(conn, selected_ids)
            columns = st.columns(len(selected_rows))
            for col, row in zip(columns, selected_rows):
                with col:
                    st.markdown(f"**记录 #{row['id']}**")
                    st.caption(f"{_experiment_label(row['experiment'])} · {row['source']}#{row['record_no']}")
                    st.markdown("配置 JSON")
                    st.json(json.loads(row["config_json"]))
                    st.markdown("指标 JSON")
                    st.json(json.loads(row["metrics_json"]))

        st.subheader("查看单条原始记录")
        if rows:
            raw_id = st.selectbox(
                "选择记录 id",
                options=[row["id"] for row in rows],
                format_func=lambda i: label_by_id.get(i, str(i)),
                key="archive_raw_id",
            )
            raw = index.records_by_ids(conn, [raw_id])
            if raw:
                st.json(index.parse_json_fields(raw[0]))
        else:
            st.info("当前筛选条件下没有记录；不会显示 0 行占位数据。")
    finally:
        conn.close()

    st.subheader("索引口径")
    st.markdown(
        "- 唯一键：`sha256(相对路径 | 文件哈希 | 记录编号)`；重复导入相同数据不会增加行数。\n"
        "- 源文件内容变化（哈希变化）时删除该来源旧记录并写入新记录；源文件删除后对应索引记录移除。\n"
        "- 索引库与导出文件都在用户本地缓存目录；原始归档数据始终只读。"
    )