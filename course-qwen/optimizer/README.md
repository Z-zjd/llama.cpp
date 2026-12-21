# optimizer · 参数寻优、质量复评与 Roofline 分析

本目录只使用 Python 标准库（Python 3.12+），导入模块不会启动推理、不访问网络、不修改 `data/`。所有脚本从资料仓库 `data/` 只读原始文件，并把新增结果写到资料仓库 `analysis/optimizer/` 或 `report/optimizer/`。

## 环境

```powershell
$env:PYTHONPATH = (Resolve-Path "llama.cpp/course-qwen").Path
$env:QWEN_DATA_ROOT = (Resolve-Path "Qwen3-Inference-Optimization-Docs/data").Path
```

`data_root` 指向资料仓库的 `data/` 目录，不是其父目录。

## 模块

|模块|作用|
|---|---|
|`optimizer.api`|三人共享接口 `recommend(request, *, data_root)`（v1，实验四显存预算推荐）|
|`optimizer.dataset`|读取并校验 `offload-20261220-200939/runs.csv`，18 行聚合为 9 档|
|`optimizer.search`|预算过滤、`prompt`/`decode`/`balanced` 排序、确定性平局与原因生成|
|`optimizer.cli`|命令行推荐入口；stdout 纯 JSON，`--table` 时把候选表/排除原因/命令预览写到 stderr|
|`optimizer.commands`|`build_bench_command(ngl)` 返回参数列表，不执行外部程序|
|`optimizer.threads`|实验二 CPU 分阶段线程建议（排除 `run=13`，提示 16 线程、生成 4 线程）|
|`optimizer.crossval`|第一轮选择、第二轮检验的跨轮外部验证与预算超限检测（与 v1 全量查表分开）|
|`optimizer.quality`|数字问答复评规则（禁用 `eval`）、批量复评与人工复核清单|
|`optimizer.bandwidth`|CPU 主存带宽测量（ctypes 调用 C 运行库 memcpy/memset/memcmp）|
|`optimizer.gpu_bandwidth.cu`|RTX 4060 显存与 PCIe 带宽测量 CUDA 源程序（备选 nvcc 路径）|
|`optimizer.roofline`|实验三 Qwen3-1.7B Q4_K_M 的运算量/访存量建模、边界表与 SVG 图|

## 共享接口 v1

```python
from pathlib import Path
from optimizer.api import recommend

result = recommend(
    {"version": 1, "objective": "decode", "budget_mib": 1400},
    data_root=Path("Qwen3-Inference-Optimization-Docs/data"),
)
print(result["config"])  # Qwen3-1.7B / Q4_K_M / cuda / 8 / 24
```

返回成功对象包含 `version/ok/config/metrics/source/reason`；接口失败返回 `{"version":1,"ok":false,"error":{"code":...,"message":...}}`，错误码为 `INVALID_REQUEST`、`DATA_MISSING`、`DATA_INVALID`。函数不执行命令、不写文件，`reason`/`message` 只是供人阅读的中文，不要解析其措辞。

验收输入（数据来自 `offload-20261220-200939/runs.csv`，两轮算术均值、显存取两轮最大 `delta_MiB`，0 层预算口径记 0 MiB）：

|输入|输出|
|---|---|
|`decode`，0 MiB|CPU，0 层|
|`decode`，1024 MiB|CUDA，8 层|
|`decode`，1380 MiB / 1381 MiB|CUDA，20 层 / 24 层|
|`decode`，1400 MiB|CUDA，24 层，`pp256=2097.55`、`tg64=60.246`、`gpu_delta_mib=1381`|
|`prompt`，1536 MiB|CUDA，29 层|
|`budget_mib=-1` 或 `true`|`INVALID_REQUEST`|
|缺文件 / 缺一轮或重复轮次|`DATA_MISSING` / `DATA_INVALID`|

### CLI

```powershell
# 标准输出为纯推荐 JSON，可由组员二直接解析
python -m optimizer.cli --data-root "$env:QWEN_DATA_ROOT" --objective decode --budget-mib 1400
# 额外在 stderr 输出候选排名、被排除原因与命令预览，不污染 stdout
python -m optimizer.cli --data-root "$env:QWEN_DATA_ROOT" --objective decode --budget-mib 1400 --table
```

失败时仍输出同一结构的错误 JSON，并把退出码设为 1。模块导入、推荐函数与命令预览均不会启动 `llama-bench` 或执行外部字符串。

### 命令预览

```python
from optimizer.commands import build_bench_command
build_bench_command(24)
# ["cuda124/llama-bench.exe", "-m", "gguf17/Q4_K_M.gguf", "-dev", "CUDA0",
#  "-ngl", "24", "-t", "8", "-p", "256", "-n", "64", "-r", "3", "-o", "json"]
```

0 层返回 `-dev none -ngl 0`。

## CPU 分阶段线程建议（实验二，独立于实验四）

```powershell
python -m optimizer.threads --data-root "$env:QWEN_DATA_ROOT"
```

读取 `threads-20261220-195526/runs.csv`，排除 `run=13` 的末次 8 线程复测，按线程对其余两轮取平均，输出 JSON（含各线程均值与说明）。预期建议：提示处理 16 线程、生成 4 线程。该建议属于纯 CPU 扫描（`-dev none -ngl 0`）；实验四固定 8 线程，两者不可混用，单项最优也不能直接拼成已验证组合。

## 跨轮验证与预算超限

```powershell
python -m optimizer.crossval --data-root "$env:QWEN_DATA_ROOT" `
  --out "$env:QWEN_DATA_ROOT/../analysis/optimizer/validation" --code-commit <SHORT_SHA>
```

* 只用第一轮（`round=1`）的吞吐与显存增量选配置；第二轮（`round=2`）读取同配置实测指标。
* `round2_oracle` 是第二轮事后可行最优上界，只用于比较，不参与选择。
* 记录 `over_budget`（第二轮同配置显存增量是否超过预算）、`gap_abs`、`gap_pct`、选择/检验阶段与代码提交号。
* 保留案例：第一轮 20 层 1279 MiB，第二轮 1284 MiB，在 1280 MiB 预算下超限；说明需保留安全余量。该验证与 v1 的全量两轮查表分开，不改变共享接口返回结构。

## 质量复评

```powershell
python -m optimizer.quality --data-root "$env:QWEN_DATA_ROOT" `
  --out "$env:QWEN_DATA_ROOT/../analysis/optimizer/quality" --code-commit <SHORT_SHA>
```

读取实验一五份 `*-quiz.json`（80 条）与实验六根目录/`no-example/` 六份 `*-quiz.json`（96 条），原字段保留，追加 `source、模型、精度、提示版本、题号、严格判定、复评判定、判定依据、待复核原因`，输出 `quality_review.json/.csv`、`manual_review.csv`（人工复核结论/复核人留空，状态“未复核”）、`summary.md` 与 `metadata.json`。

规则要点：

* 禁止 `eval`，使用受限递归下降解析器，只接受数字、`+ - * / ^`、括号、一元正负号及有限 LaTeX 形式，指数绝对值不超过 20。
* 允许明确单位、末尾标点与白名单等价式（如 `1024`、`1024 字节`、`2^10`、`2e9` 按 1 亿=10^8 换算、`65536 B` 与 `64 KiB`）；必须定位明确最终答案，不能因文本出现期望数字就判对。
* 多个冲突数字、解释截断、没有明确最终答案 → “待复核”，不并入复评通过数；未复核项在 `summary.md` 单列。
* `summary.md` 分别汇总两组数据，并比较 0.6B 含示例时 16/16 题连续输出 `3` 的情况（其中仅原期望为 3 的两题恰好“通过”）。

## 带宽测量

正式采集使用 Windows x64、Python 3.12、RTX 4060 Laptop 和 NVIDIA 驱动。驱动直接编译 PTX，无需 nvcc。先配置上述 PYTHONPATH 与 QWEN_DATA_ROOT，再从双仓库的父目录运行。原始文件以独占方式创建，复测请使用新文件名。

```powershell
python -m optimizer.measure_machine bandwidth_new.json
python -m optimizer.roofline --measurements bandwidth_new.json --data-root "$env:QWEN_DATA_ROOT" --out roofline_new --code-commit (git -C llama.cpp rev-parse --short=9 HEAD)
```

每项预热 10 次、采样 31 次。CPU 采用单线程 C 运行库。GPU 每个线程遍历 128 个 16 字节向量，读测试额外写出每线程 4 字节校验和，计时后校验读、写、复制和页锁定传输。GPU 使用 CUDA 事件计时。模型采用 CPU 和 GPU 的读取中位带宽，PCIe 单列。只将 measure_machine 的完整原始 JSON 传给 --measurements。

### CPU 主存

```powershell
python -m optimizer.bandwidth --working-set-mib 256 --repeats 5 --warmup 1
```

默认每块缓冲区 256 MiB（两块共 512 MiB，大于常见 32 MiB L3），测量 copy（2N 字节）、write（N 字节）、read（比对两块缓冲区 2N 字节），先预热再多轮重复，JSON 保留字节计数、单位、每个样本耗时与环境。结果为应用层可复现估计，不是硬件标称峰值。

### GPU 显存与 PCIe（备选 nvcc 路径）

在包含 `llama.cpp` 的父目录，使用 CUDA 12.4 工具链：

```powershell
nvcc -O3 -arch=sm_89 course-qwen/optimizer/gpu_bandwidth.cu -o gpu_bandwidth.exe
.\gpu_bandwidth.exe --working-set-mb 256 --repeats 5 --pcie-mb 64 --pcie-repeats 10
```

输出 JSON 包含显存 `hbm_read/hbm_copy/hbm_write` 与 PCIe 页锁定 `pcie_h2d_pinned/pcie_d2h_pinned` 的字节数、中位耗时、GB/s 与设备/驱动版本。256 MiB 工作集大于 32 MiB L2；先预热再重复。PCIe 数值是页锁定主机内存的实测传输率，不等于协议理论峰值。没有 CUDA 工具链时可按资料仓库README说明运行 `bandwidthTest.exe`，同样保留字节计数、环境与原始输出。

## Roofline 建模与图表

```powershell
python -m optimizer.roofline --data-root "$env:QWEN_DATA_ROOT" `
  --measurements "$env:QWEN_DATA_ROOT/../analysis/optimizer/roofline/bandwidth_raw.json" --out roofline_replay --code-commit (git -C llama.cpp rev-parse --short=9 HEAD)
```

默认使用标称值（GPU 14.56 TFLOP/s FP32、256 GB/s；CPU 仅带宽假设 83.2 GB/s，算力峰值标注缺口）；可用 `--gpu-flops-tflops`、`--gpu-bw-gbps`、`--cpu-bw-gbps`、`--cpu-flops-tflops` 进行假设分析。输出：

* `model_inputs.csv`：模型结构、权重字节、实验 token 数与 KV/激活假设；
* `peak_inputs.csv`：峰值/带宽数值、单位、状态（实测/标称/假设/缺口）与来源；
* `phase_model.csv`：pp256 与 tg64 的线性/注意力 FLOPs、权重读取、KV 写读、激活粗估、总字节与算术强度；
* `roofline_results.csv`：各后端观测吞吐、上界 `P=min(P_peak, B×I)`、有效 FLOP/s、有效 GB/s、占上界比例与状态；
* `roofline_gpu.svg`、`bandwidth_boundary.svg`：可重画 SVG；
* `summary.md`、`roofline_model.json`、`metadata.json`：假设、公式、结果、局限与复算信息。

## 测试

```powershell
python -m unittest discover -s course-qwen/optimizer/tests -v
```

测试覆盖：18 行→9 档聚合、缺轮/重复/NaN/表头/阈值错误、共享样例与全部验收输入、平局规则、CLI 纯 JSON、命令预览、线程建议（排除 run=13）、跨轮超限案例、质量规则正反例/安全表达式/截断冲突、CPU 带宽契约、Roofline 数值与 SVG XML 合法性。如果存在资料仓库 `data/`（`QWEN_DATA_ROOT` 或同级目录），会同时跑真实数据集成测试；否则自动跳过并仍执行全部合成数据测试。

## 已知限制

* 共享接口只覆盖实验四九档固定配置（Qwen3-1.7B、Q4_K_M、8 线程），九档之外的层数不外推。
* 显存筛选是离线观测峰值，不是驱动硬限额；部署应保留安全余量（1280 MiB 案例）。
* 质量复评的 9 条“待复核”未经人工确认，不得当作人工核验；扩展题库需要标注来源、答案与复核人。
* 正式报告使用实测读取带宽和标称 GPU FP32 峰值。模型受限区域不能直接证明硬件瓶颈。
