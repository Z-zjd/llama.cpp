# Qwen3 推理优化实验管理与可视化平台（组员二交付）

课程项目《基于 llama.cpp 的 Qwen3 大语言模型量化与异构推理性能优化研究》的离线优先实验平台。平台读取资料仓库 `data/` 下六组归档数据，提供真实实验图表、本地 SQLite 索引与 CSV 导出、组员一共享推荐接口适配、本机资源监控和受控单次测速入口。

- 仅绑定本机 `127.0.0.1`，远端访问不在本模块范围内。
- 原始归档只读；索引库、测速日志与输出只写用户本地缓存目录。
- 不要求 CUDA、模型权重或组员一代码即可启动归档、索引和监控页面；未安装权重时执行页只做参数预览与预检，不启动进程。
- 不修改 `optimizer/`、上游推理源码与原始数据；不在界面重写推荐算法。

## 目录结构

```text
course-qwen/dashboard/
├── app.py                  # Streamlit 入口、侧边栏导航与数据源切换
├── requirements.txt        # 实测依赖版本
├── README.md
├── .streamlit/config.toml  # 默认 127.0.0.1、关闭使用统计
├── services/               # 只读解析、索引、接口适配、监控、执行器
│   ├── paths.py            # 六组目录发现与预实验单列
│   ├── errors.py           # 缺失/损坏错误与恢复提示
│   ├── io_utils.py         # UTF-8 / CSV / JSON 严格读取
│   ├── stats.py            # 均值、样本标准差、中位数
│   ├── quant.py threads.py backends.py offload.py kv.py scale.py
│   ├── preexperiment.py    # 20261216-195346 单列
│   ├── index.py            # SQLite 本地索引、去重、筛选、CSV 导出
│   ├── optimizer_adapter.py# optimizer.api.recommend 调用与模拟样例隔离
│   ├── monitor.py          # psutil + nvidia-smi，异常明确降级
│   └── runner.py           # 登记脚本/模型/枚举、预检、任务管理
├── views/                  # 页面：首页、六组实验、归档、推荐、监控、执行、预实验
└── tests/                  # 71 项 unittest（含 Streamlit AppTest 页面测试）
```

## 安装与启动

要求 Python 3.12、UTF-8。以下命令在同时包含核心仓库与资料仓库的父目录运行（PowerShell）：

```powershell
$code = "llama.cpp"
$docs = "Qwen3-Inference-Optimization-Docs"
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r "$code/course-qwen/dashboard/requirements.txt"
$env:QWEN_DATA_ROOT = (Resolve-Path "$docs/data").Path
& $py -m streamlit run "$code/course-qwen/dashboard/app.py" --server.address 127.0.0.1
```

若全新环境首次启动出现 `Email:` 提示（Streamlit 自身的可选统计询问），直接回车即可跳过；也可在命令末尾追加 `--server.headless true` 跳过该提示。若从 `course-qwen/dashboard/` 目录启动（先 `cd` 到该目录），项目内 `.streamlit/config.toml` 已设置 `headless = true` 与关闭统计上报。

浏览器打开终端提示的本机地址（默认 `http://127.0.0.1:8501`）。侧边栏“数据源”可手动输入其他本地 `data/` 目录并点击“应用数据目录”；点击“恢复默认”回到环境变量或自动发现结果。

## 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `QWEN_DATA_ROOT` | 资料仓库 `data/` 根目录（不是其父目录） | 自动在工作目录附近查找 `Qwen3-Inference-Optimization-Docs/data` 或 `data` |
| `QWEN_DASHBOARD_CACHE_DIR` | 本地索引库与测速输出根目录 | Windows `%LOCALAPPDATA%/qwen3-dashboard`；其他系统 `~/.cache/qwen3-dashboard` |
| `QWEN_WORKSPACE_ROOT` | 执行页预检的可执行文件与模型权重父目录 | 核心仓库 `llama.cpp` 的父目录（即 `runtime/llama-bench.exe`、`cuda124/llama-bench.exe`、`gguf17/Q4_K_M.gguf` 等相对路径的基准） |

## 页面清单

| 页面 | 数据性质 | 内容 |
|---|---|---|
| 首页 | 归档 + 本机 | 项目说明、数据源、六组入口与发现状态、预实验单列、功能入口、本机 CPU/内存/GPU 探测 |
| 实验一 · 量化精度 | 归档实测 | 五档精度 × CPU/Vulkan 两阶段吞吐、相对 F16 加速、文件体积、16 题小测单独展示与逐题明细 |
| 实验二 · CPU 多线程 | 归档实测 | 六档线程（排除 `run=13`）两轮均值 ± 样本标准差、输入/生成最快线程、独立验证 A/B 分阶段耗时与 stdout 哈希一致性 |
| 实验三 · 三后端对比 | 归档实测 | CPU/Vulkan/CUDA 三轮均值、显存中位数（CPU 不显示为 0）、峰值温度与原始 9 行 |
| 实验四 · CUDA 卸载层数 | 归档实测 | 九档两轮均值、显存增量、预算口径、逐层 `mapped_repeating + output = ngl` 与 placement 日志核对 |
| 实验五 · 上下文与 KV 缓存 | 归档实测 | 7 档长度 × 3 种 KV 的 TTFT/pp/tg 曲线，`capacity.csv` 容量验证单独成图 |
| 实验六 · 模型规模 | 归档实测 | 0.6B/1.7B/4B 字符串标签、解码吞吐、显存按 size+round 只计一次、原提示与 no-example 小测分开 |
| 归档索引与导出 | 归档实测 | SQLite 增量同步、按实验/模型/后端/关键词筛选、最多 4 条对照、单条原始 JSON、UTF-8（BOM）CSV 导出 |
| 参数推荐（实验四） | 真实接口 / 模拟预览 | 进程内调用 `optimizer.api.recommend`；失败显示错误码、message 与修复建议；模拟预览显式标注且禁用启动 |
| 本机监控 | 实时测量 | psutil CPU/内存；`nvidia-smi` 利用率/显存/温度；超时与刷新间隔；无驱动显示“GPU 监控不可用” |
| 执行任务（受控测速） | 执行页 | 参数预览、文件预检、显式点击启动、单任务限制、取消本人任务、隔离输出与日志 |
| 预实验（单列） | 归档实测 | 目录 `20261216-195346` 的 CPU/Vulkan 预实验数据，不进入六组导航与索引 |

界面以徽标和提示文字区分四类数据性质：归档实测、实时测量、模拟预览、缺失值。缺失或损坏时不显示 0，而是给出错误原因、文件位置和恢复方法。

## 数据口径

所有图表由 `services/` 从归档文件动态解析生成，未硬编码验收数值；原始 JSON/CSV 中的逐轮与原始行在各页可展开追溯。统一单位：吞吐 token/s、耗时 ms、显存 MiB、温度 °C、文件体积 MiB（同时保留原始字节）。

| 实验 | 计算口径 |
|---|---|
| quant | `manifest.json` 字节；五档 `*-cpu.json` / `*-gpu.json` 按 `n_prompt`/`n_gen` 区分阶段取 `avg_ts`；GPU 实测后端为 Vulkan；小测 `correct` 按档位单独统计 |
| threads | `runs.csv` 13 行，`run=13` 为末次漂移复测，排除后各档 2 轮；`validation/timings.csv` 6 行按 A(8/8)、B(tb=16,t=4) 聚合，总耗时下降由未舍入值计算 |
| backends | 三后端各 3 轮，吞吐取均值 ± 样本标准差，显存取中位数；CPU 显存中位数显示“—” |
| offload | 九档 × 两轮：pp/tg 取均值，预算显存取 `delta_MiB` 两轮最大值；0 层按 CPU 备选，预算口径 0 MiB，原始整卡波动保留 |
| kv | `summary.csv` 21 行、`capacity.csv` 21 行；8448 槽位 F16 基准计算节省百分比 |
| scale | 3 规模 × 3 轮 × 2 长度共 18 行；同一 `size+round` 的 256 与 1024 两条显存必须一致，显存按会话只计一次再取中位数 |
| 预实验 | 仅 CPU/Vulkan 两行吞吐，单列展示 |

## 共享接口 `optimizer.api.recommend`

- 调用签名：`recommend(request: dict, *, data_root: Path) -> dict`，模块 `services/optimizer_adapter.py` 只做进程内调用；不联网、不运行命令、不写文件。
- 若当前 `PYTHONPATH` 未包含 `course-qwen`，适配层会尝试把 dashboard 同级的 `course-qwen` 加入 `sys.path` 后重试导入。
- 请求字段：`version=1`；`objective ∈ {prompt, decode, balanced}`；`budget_mib` 非负整数（拒绝负数、布尔、浮点、字符串、缺字段、未知字段）。
- 真实调用失败时展示错误码（`INVALID_REQUEST` / `DATA_MISSING` / `DATA_INVALID` / `OPTIMIZER_UNAVAILABLE` / `OPTIMIZER_ERROR`）、原始 message 与修复建议；不回退模拟数据，也不在输入变更或失败后继续显示上一次成功结果。
- `optimizer` 未安装时默认显示不可用说明；只有用户显式切换到“模拟预览（共享样例）”才展示任务书共享样例，标注“模拟预览（非实时推荐）”并禁用启动按钮。
- 成功结果可一键带入执行页参数选择，仍需在执行页再次显式点击“启动测速”。

## 本地索引与导出

- 索引文件：`<QWEN_DASHBOARD_CACHE_DIR>/index.sqlite3`；写入用户本地缓存目录，不写资料仓库。
- `runs` 表字段：`id, unique_key, experiment, model, backend, config_json, metrics_json, source, round, record_no, file_hash, relative_path, imported_at`。
- 唯一键：`sha256(相对路径 | 文件哈希 | 记录编号)`。源文件哈希与记录数未变则跳过；文件变化时先删除该来源旧记录再写入；源文件删除后对应陈旧记录移除；数据根目录变化时清空重建。
- 仅索引六组正式实验的性能文件共 120 条（quant 20、threads 13、backends 9、offload 18、kv 42、scale 18），预实验不进入索引。
- CSV 导出为 `utf-8-sig`（含 BOM），列：`unique_key, experiment, model, backend, round, source, record_no, config_json, metrics_json`。

## 受控测速

- 仅登记 `cpu`（`runtime/llama-bench.exe`，`-dev none`）与 `cuda`（`cuda124/llama-bench.exe`，`-dev CUDA0`）两个脚本；模型仅 `Qwen3-1.7B Q4_K_M`（`gguf17/Q4_K_M.gguf`）与 `Qwen3-0.6B Q8_0`（`Qwen3-0.6B-Q8_0.gguf`）；线程枚举 1/2/4/8/12/16，CUDA 卸载层数 4/8/12/16/20/24/28/29。
- 参数只能通过页面控件选择，没有任意命令输入框；使用参数列表与 `shell=False`；固定 `-p 256 -n 64 -r 3 -o json`。
- 启动前预检可执行文件与模型文件；缺失时列出具体路径与准备方法并禁用启动按钮。课程仓库不提交权重与运行包。
- 只有显式点击“启动测速”才创建子进程；单任务锁与任务历史保存在 `<cache>/runs/`（`.state.lock` + 各任务 `job.json`），跨浏览器会话、新标签页与 Streamlit 重启后仍阻止重复启动并恢复任务列表；页面使用 `<cache>/runner_owner` 中的随机本机标识识别“本人”（不含个人信息），仅允许取消本人启动的运行中任务；取消先 `terminate`，3 秒未退出再 `kill`；输出目录为 `<cache>/runs/job-<时间戳>-<8位随机>/`，包含 `result.json`、`run.log` 与 `job.json`，不写归档。
- 任务状态通过 PID 与进程创建时间核验；平台重启后若任务进程已经退出但未捕获到退出码，会标记为失败并显示状态说明，不会伪造成已完成。启动失败会清理本次创建的任务目录，不遗留空任务。
- 成功任务将标准输出保存为 `result.json`，诊断写入 `run.log`。每个阶段显示三轮吞吐及报告均值。旧任务只有日志时保留查看入口。

## 测试与验收

```powershell
$env:QWEN_DATA_ROOT = (Resolve-Path "$docs/data").Path
& $py -m unittest discover -s "$code/course-qwen/dashboard/tests" -v
```

测试覆盖：

- 六组解析与任务书验收数值、预实验单列；
- 空目录、缺单组、损坏 JSON/CSV、缺行、重复轮次等缺失与错误路径；
- 索引首次导入、重复导入幂等、源文件更新替换、删除源文件清理、CSV UTF-8 导出；
- 共享接口边界（0/1024/1380/1381/1400/1536 MiB、非法请求、缺失/损坏数据、模块不可用）与模拟样例隔离；
- 监控的 GPU 成功解析、`N/A` 温度、命令缺失/超时/非零退出/空输出降级；
- 受控测速的参数校验、预检、显式启动、完成、阻止重复启动、取消本人任务、拒绝他人取消，以及跨会话/跨进程单任务锁、任务历史恢复、并发启动竞争、孤儿任务回收、启动失败清理；
- 13 个页面的 Streamlit AppTest 渲染、推荐真实/模拟流程与缺失数据页面提示。

## 已知局限

- 只做实验四显存预算推荐的第一轮联调；其他实验的推荐算法不在本模块范围。
- 执行页只支持单次 CPU 或 CUDA 测速；模型聊天与复杂实时曲线未实现。
- 本机监控依赖 `nvidia-smi`；无 NVIDIA 驱动时 GPU 区域明确显示不可用，不填 0。
- 平台所有缓存和导出只落本机用户缓存目录；不提供账号、多用户隔离或远程部署能力。本机“本人”标识是缓存目录内的随机值，用于跨会话恢复与取消本人任务，不是登录账号；删除缓存目录会同时清除本地索引、任务历史与本人标识。

## AI 辅助与核验说明

开发与验收使用 AI 辅助。组长实机验证见资料仓库 `report/dashboard/04_integration.md`。

## 实测分析与集成测试

首页及侧栏的 Roofline 入口读取资料仓库 data 同级的 analysis/optimizer/roofline。需保留 bandwidth_raw.json 和 roofline_model.json。缺失时可继续使用其余页面。切换目录会清除旧推荐与待传入的参数。

默认测试跳过一项硬件测试。工作目录为两仓库的共同父目录，使用已安装本模块依赖的 Python，准备好上述运行包与权重后执行以下命令。测试会实际启动 CPU 和 CUDA 各一次，使用临时目录，结束时清除临时任务。

```powershell
$env:QWEN_RUN_BENCH = "1"
try {
    python -m unittest discover -s llama.cpp/course-qwen/dashboard/tests -v
} finally {
    Remove-Item Env:QWEN_RUN_BENCH
}
```
