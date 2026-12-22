"""参数推荐页：真实共享接口 optimizer.api.recommend 与显式模拟预览。"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from services import optimizer_adapter as adapter
from views.common import (
    MISSING_BADGE,
    SIM_BADGE,
    go_to,
    page_header,
    require_root,
)

_OBJECTIVE_OPTIONS = {
    "decode": "decode · 最大化 tg64（逐词生成）",
    "prompt": "prompt · 最大化 pp256（输入处理）",
    "balanced": "balanced · 两项相对九档最大值的归一化均值",
}


_OBJECTIVE_LABELS = {
    "prompt": "prompt（最大化 pp256 输入处理吞吐）",
    "decode": "decode（最大化 tg64 逐词生成吞吐）",
    "balanced": "balanced（两项相对各自九档最大值的归一化均值）",
}


def _render_real_result(envelope: dict, request: dict) -> None:
    objective_text = _OBJECTIVE_LABELS.get(request.get("objective"), str(request.get("objective")))
    st.caption(f"本次请求：目标 {objective_text}　｜　预算 {request.get('budget_mib')} MiB")
    if not envelope["ok"]:
        error = envelope.get("error") or {}
        st.error(f"真实推荐失败：{error.get('code', 'UNKNOWN_ERROR')} — {error.get('message', '')}")
        st.info(f"修复建议：{envelope.get('suggestion') or adapter.suggestion_for(error.get('code'))}")
        return
    result = envelope["result"]
    config = result.get("config", {})
    metrics = result.get("metrics", {})
    st.success("真实推荐成功（数据来源：实验四归档实测，由 optimizer.api.recommend 计算）")
    cols = st.columns(4)
    cols[0].metric("推荐层数 ngl", config.get("ngl"))
    cols[1].metric("pp256（token/s）", f"{metrics.get('pp256', float('nan')):.3f}")
    cols[2].metric("tg64（token/s）", f"{metrics.get('tg64', float('nan')):.3f}")
    cols[3].metric("观测显存增量（MiB）", metrics.get("gpu_delta_mib"))
    st.markdown(
        f"**推荐配置：** 模型 {config.get('model')} · 权重 {config.get('weight')} · 后端 {config.get('backend')} · "
        f"线程 {config.get('threads')} · 卸载层数 {config.get('ngl')}"
    )
    st.markdown(f"**原因：** {result.get('reason', '')}")
    st.markdown(f"**数据来源：** `{result.get('source', '')}`（相对数据源根目录）")
    st.caption(
        "口径：按 ngl 分组，pp256/tg64 取两轮算术均值，显存取两轮 delta_MiB 最大值；0 层为 CPU 备选；"
        "先用 ≤ 预算过滤，再按目标降序（平局优先更小显存、再选较少层）。预算是离线筛选条件，不是驱动硬限额。"
    )

    model_key = f"{config.get('model', '')} {config.get('weight', '')}".strip()
    backend = str(config.get("backend", ""))
    if model_key in adapter_model_keys() and backend in ("cpu", "cuda"):
        if st.button("带此配置前往受控测速（需在运行页再次显式点击启动）", key="recommend_to_runner"):
            st.session_state["runner_pending_spec"] = {
                "backend": backend,
                "model": model_key,
                "threads": int(config.get("threads", 8)),
                "ngl": int(config.get("ngl", 0)),
            }
            go_to("runner")
    else:
        st.caption("该配置的模型/后端不在受控测速登记表中，未提供跳转按钮。")


def adapter_model_keys() -> list[str]:
    from services.runner import ALLOWED_MODELS
    return list(ALLOWED_MODELS.keys())


def render(data_root: Path | None) -> None:
    page_header(
        "参数推荐 · 实验四显存预算（共享接口 v1）",
        "数据性质：🟦 真实接口（进程内调用 optimizer.api.recommend）　/　🟨 模拟预览（共享样例，非实测）",
    )
    root = require_root(data_root)
    if root is None:
        return

    avail = adapter.availability()
    if avail["available"]:
        mode_options = ["真实接口", "模拟预览（共享样例）"]
        st.caption(f"接口状态：✅ {avail['message']}")
    else:
        # 未安装 optimizer 时默认停留在不可用说明，不自动展示共享样例；
        # 只有用户显式切到“模拟预览（共享样例）”才会展示模拟样例。
        mode_options = ["真实接口（不可用）", "模拟预览（共享样例）"]
        st.warning(f"{avail['message']}。真实推荐当前不可用；不会静默改用模拟数据。")

    mode = st.radio(
        "选择模式",
        mode_options,
        horizontal=True,
        key="recommend_mode",
    )

    if mode == "真实接口（不可用）":
        st.error(f"真实接口不可用：{avail['message']}")
        st.info(f"修复建议：{adapter.suggestion_for('OPTIMIZER_UNAVAILABLE')}")
        st.button(
            "启动推理（真实接口不可用已禁用）",
            disabled=True,
            key="recommend_unavailable_start_disabled",
        )
        st.caption("如需联调界面，可在上方显式切换到“模拟预览（共享样例）”；模拟预览不会调用接口或启动推理。")
    elif mode == "真实接口":
        st.markdown(
            "第一轮联调只做实验四显存预算推荐：请求 `{\"version\": 1, \"objective\": ..., \"budget_mib\": ...}`，"
            "预算表示本次推理可用于显存的增量预算（MiB），调用方自行先扣安全余量，接口不重复扣除。"
        )
        form_cols = st.columns([2, 1, 1])
        with form_cols[0]:
            objective = st.selectbox(
                "优化目标 objective",
                options=list(_OBJECTIVE_OPTIONS.keys()),
                format_func=lambda key: _OBJECTIVE_OPTIONS[key],
                key="recommend_objective",
            )
        with form_cols[1]:
            budget = st.number_input(
                "显存预算 budget_mib（MiB）",
                min_value=0,
                max_value=1_000_000,
                value=1400,
                step=1,
                key="recommend_budget",
            )
        with form_cols[2]:
            st.write("")
            st.write("")
            clicked = st.button("获取真实推荐", type="primary", key="recommend_run")

        current_request = {"version": 1, "objective": objective, "budget_mib": int(budget)}
        if clicked:
            envelope = adapter.call_recommend(current_request, root)
            st.session_state["recommend_last"] = {"request": current_request, "envelope": envelope}

        last = st.session_state.get("recommend_last")
        if last is not None:
            if last["request"] != current_request:
                st.info("输入已变更，请重新点击“获取真实推荐”；界面不会显示与当前输入不一致的旧结果。")
            else:
                _render_real_result(last["envelope"], last["request"])
    else:
        st.warning(
            "模拟预览（共享样例）：以下为任务书给出的共享样例，仅用于联调界面，不是实时推荐，也不代表当前数据或真实测量。"
        )
        payload = adapter.simulation_payload()
        col_req, col_res = st.columns(2)
        with col_req:
            st.markdown("**模拟请求样例**")
            st.json(payload["request"])
        with col_res:
            st.markdown("**模拟响应样例（标注：模拟）**")
            st.json(payload["result"])
        st.caption(
            "样例验收点：decode / 1400 MiB → CUDA 24 层，pp256 2097.550 token/s、tg64 60.246 token/s、"
            "gpu_delta_mib 1381；数值允许 ±0.01 仅针对真实接口舍入比较，模拟样例不冒充真实调用结果。"
        )
        st.button(
            "启动推理（模拟预览已禁用）",
            disabled=True,
            key="recommend_sim_start_disabled",
            help="模拟预览仅用于联调界面，不启动任何推理或测速进程。",
        )
        st.caption("已禁用启动：未安装或未选择真实接口时，模拟预览不会启动推理进程。")

    with st.expander("共享接口契约与错误码"):
        st.markdown(
            "- 函数签名：`recommend(request: dict, *, data_root: Path) -> dict`（进程内 Python 调用，不需要网络、GPU 或 SQLite；函数不运行命令、不写文件，原始数据只读）。\n"
            "- `version`：整数 1；`objective`：prompt / decode / balanced；`budget_mib`：非负整数，允许 0，拒绝负数、布尔、浮点、字符串、缺字段、未知字段。\n"
            "- 成功返回：`version, ok, config, metrics, source, reason`；失败返回同一结构的错误对象。\n"
            "- 错误码：INVALID_REQUEST（请求非法）、DATA_MISSING（文件缺失）、DATA_INVALID（缺轮/重复/非法数值）。\n"
            "- `reason` 与 `message` 只作中文展示，不依赖其措辞解析结果；真实接口失败后不回退模拟数据，也不显示上一次成功结果。"
        )