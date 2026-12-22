"""执行任务页：受控单次 CPU/CUDA 测速（默认不启动，显式点击才运行）。"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import streamlit as st
import plotly.graph_objects as go

from services.results import parse_result

from services import runner
from services.storage import default_cache_dir
from views.common import page_header

_STATUS_LABELS = {
    "running": "运行中",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "已取消",
}

# 同一 Streamlit 服务进程内跨会话共享一个 JobManager，保留 Popen 句柄以回收退出码；
# 真正的互斥与任务历史由缓存目录中的文件锁和 job.json 跨进程保证。
_MANAGERS_LOCK = threading.Lock()
_MANAGERS: dict[str, runner.JobManager] = {}


def _get_manager() -> runner.JobManager:
    cache_dir = default_cache_dir()
    key = str(cache_dir)
    with _MANAGERS_LOCK:
        manager = _MANAGERS.get(key)
        if manager is None:
            manager = runner.JobManager(cache_dir=cache_dir)
            _MANAGERS[key] = manager
        return manager


def _flash(message: str, level: str = "success") -> None:
    st.session_state["runner_flash"] = (level, message)


def _show_flash() -> None:
    flash = st.session_state.pop("runner_flash", None)
    if not flash:
        return
    level, message = flash
    if level == "error":
        st.error(message)
    elif level == "warning":
        st.warning(message)
    else:
        st.success(message)


def show_results(job):
    try:
        phases = parse_result(job["output_dir"])
    except FileNotFoundError:
        st.caption("历史任务未保存独立 result.json，可查看原始日志。")
        return
    except (ValueError, TypeError, OSError) as exc:
        st.warning(f"结果无法读取：{exc}")
        return
    st.caption("本机实测 · 三轮吞吐，虚线为 llama-bench 报告的均值")
    for col, phase, title, color in zip(st.columns(2), ("pp256", "tg64"),
                                        ("输入处理", "逐词生成"), ("#087F79", "#345DC6")):
        data = phases[phase]
        col.metric(f"{title} {phase} · token/s", f"{data['avg']:.3f}")
        fig = go.Figure(go.Bar(x=["第 1 轮", "第 2 轮", "第 3 轮"], y=data["samples"],
                               marker_color=color, texttemplate="%{y:.2f}", textposition="inside"))
        fig.add_hline(y=data["avg"], line_dash="dash", line_color="#E58823")
        fig.update_layout(height=255, yaxis_title="token/s", margin=dict(t=15, b=20))
        col.plotly_chart(fig, key=f"{job['job_id']}_{phase}")


def render(data_root: Path | None) -> None:
    page_header(
        "执行任务 · 受控单次测速",
        "数据性质：执行页（默认不启动；只有显式点击“启动测速”才会运行）",
        "仅登记脚本、模型与枚举值；subprocess 参数列表、shell=False、隔离输出目录、仅本机",
    )
    manager = _get_manager()
    try:
        owner = runner.load_or_create_local_owner(manager.cache_dir)
    except runner.JobError as exc:
        st.error(f"无法初始化本机任务标识：{exc}")
        return
    st.session_state["runner_owner"] = owner

    pending = st.session_state.pop("runner_pending_spec", None)
    if pending:
        st.session_state["run_backend"] = pending["backend"]
        st.session_state["run_model"] = pending["model"]
        st.session_state["run_threads"] = pending["threads"]
        if pending["backend"] == "cuda":
            st.session_state["run_ngl"] = pending["ngl"]
        st.info(
            "已从参数推荐页带入配置："
            f"{pending['model']} · {pending['backend']} · {pending['threads']} 线程 · ngl={pending['ngl']}；"
            "仍需在本页显式点击“启动测速”。"
        )

    st.caption(
        f"工作目录（runtime/ 与模型所在父目录）：`{manager.workspace_root}`　｜　"
        f"输出缓存：`{manager.runs_dir}`（不写归档；任务锁与历史记录跨标签页/重启共享）"
    )

    st.subheader("1. 参数选择（仅登记枚举）")
    cols = st.columns(4)
    with cols[0]:
        backend = st.selectbox(
            "测速脚本 / 后端",
            options=list(manager.registry.scripts.keys()),
            format_func=lambda key: manager.registry.scripts[key].title,
            key="run_backend",
        )
    with cols[1]:
        model = st.selectbox("模型（已登记）", options=list(manager.registry.models.keys()), key="run_model")
    with cols[2]:
        thread_options = list(manager.registry.allowed_threads)
        threads = st.selectbox(
            "线程数 t",
            options=thread_options,
            index=thread_options.index(8) if 8 in thread_options else 0,
            key="run_threads",
        )
    with cols[3]:
        if backend == "cpu":
            ngl = 0
            st.text_input("卸载层数 ngl（CPU 固定）", value="0", disabled=True, key="run_ngl_disabled")
        else:
            ngl_options = list(manager.registry.allowed_ngl_cuda)
            ngl = st.selectbox(
                "卸载层数 ngl",
                options=ngl_options,
                index=ngl_options.index(24) if 24 in ngl_options else 0,
                key="run_ngl",
            )

    spec = {"backend": backend, "model": model, "threads": threads, "ngl": ngl}
    preview = manager.preview(spec)

    st.subheader("2. 参数预览（仅预览，未启动任何进程）")
    if preview["command"]:
        st.markdown(f"**脚本：** {preview.get('script_title', '')}")
        st.code(subprocess.list2cmdline(preview["command"]), language="text", wrap_lines=True)
        with st.expander("参数列表与工作目录"):
            st.json({"argv": preview["command"], "cwd": preview["cwd"], "shell": False})
        st.caption(
            f"隔离输出目录将在运行时创建于 `{preview['output_base']}/job-<时间戳>-<随机后缀>/`；"
            "日志与元数据只写本地缓存，不写资料仓库。固定参数：pp256、tg64、重复 3 次、JSON 输出。"
        )
    if not preview["ok"]:
        for problem in preview["problems"]:
            st.error(f"预检未通过：{problem}")
    else:
        st.success("预检通过：可执行文件与模型文件存在（尚未启动，需点击下方按钮）。")

    _show_flash()
    try:
        running = manager.running_job()
    except runner.JobError as exc:
        st.warning(f"读取任务状态失败：{exc}")
        running = None
    if running is not None:
        @st.fragment(run_every=2)
        def watch():
            if manager.running_job() is None:
                st.rerun()
        watch()
        st.info(f"已有任务正在运行（job_id={running['job_id']}）；重复启动会被阻止，请等待完成或取消本人任务。")

    start_disabled = (not preview["ok"]) or (running is not None)
    if st.button("启动测速（显式点击才会启动）", type="primary", disabled=start_disabled, key="runner_start"):
        try:
            job = manager.start(spec, owner)
            _flash(f"已启动任务 {job['job_id']}；输出目录：{job['output_dir']}")
            st.rerun()
        except runner.JobError as exc:
            st.error(f"启动失败：{exc}")
    if not preview["ok"]:
        st.caption("预检未通过时启动按钮已禁用；请按上方错误提示准备运行包/权重或改选已登记项。")

    st.subheader("3. 本人启动的任务（跨会话历史）")
    try:
        jobs = manager.list_jobs(owner)
    except runner.JobError as exc:
        st.error(f"读取任务历史失败：{exc}")
        jobs = []
    if not jobs:
        st.caption("当前本机尚无任务记录。页面加载、切换选项与重新渲染都不会自动启动推理进程。")
    st.caption("任务列表从本地缓存目录恢复：新开标签页、刷新会话或重启平台后仍可查看状态与日志，并仅允许取消本人启动的运行中任务。")
    for job in jobs:
        with st.container(border=True):
            head_cols = st.columns([2, 1, 1])
            head_cols[0].markdown(f"**{job['job_id']}**　·　`{_STATUS_LABELS.get(job['status'], job['status'])}`")
            head_cols[1].caption(f"开始：{job['started_at']}")
            head_cols[2].caption(f"结束：{job['ended_at'] or '—'}")
            spec_job = job["spec"]
            st.markdown(
                f"配置：{spec_job['model']} · {spec_job['backend']} · {spec_job['threads']} 线程 · ngl={spec_job['ngl']}　｜　"
                f"退出码：{'—' if job['returncode'] is None else job['returncode']}"
            )
            st.caption(f"输出目录：{job['output_dir']}")
            if job.get("status_note"):
                st.caption(f"状态说明：{job['status_note']}")
            if job["status"] == "completed":
                show_results(job)
            if job.get("log_tail"):
                with st.expander("日志末尾（run.log）"):
                    st.code(job["log_tail"], language="text")
            action_cols = st.columns([1, 1, 4])
            if action_cols[0].button("刷新状态", key=f"refresh_{job['job_id']}"):
                st.rerun()
            if job["status"] == "running":
                if action_cols[1].button("取消本人任务", key=f"cancel_{job['job_id']}"):
                    try:
                        manager.cancel(job["job_id"], owner)
                        _flash(f"已取消任务 {job['job_id']}", "warning")
                        st.rerun()
                    except runner.JobError as exc:
                        st.error(f"取消失败：{exc}")

    st.subheader("限制与边界")
    st.markdown(
        "- 仅支持单次 CPU 或 CUDA 测速；模型聊天、复杂实时曲线属于增强项，未在本页实现。\n"
        "- 禁止任意终端输入：页面没有命令文本框，参数只能是已登记的脚本、模型与枚举值。\n"
        "- 启动前会校验可执行文件与模型文件是否存在；缺少运行包或权重时给出可读错误并禁用启动（本机未随仓库分发权重）。\n"
        "- 单任务锁与任务历史保存在本地缓存目录，跨标签页、新会话和平台重启后生效；仅允许取消本人（本机缓存目录对应所有者）启动的任务，取消先 terminate，3 秒未退出再 kill。\n"
        "- 测速成功后自动读取 result.json，诊断信息单独写入 run.log；本机无模型/运行包时仅验证参数预览、预检与错误提示。"
    )