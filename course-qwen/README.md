# Qwen3 量化与 CPU/GPU 异构推理性能优化

课程代码集中在本目录。配套[资料仓库](https://github.com/Z-zjd/Qwen3-Inference-Optimization-Docs)保存只读原始数据、实测带宽与人工复核表。项目不依赖提交者的私有路径。以下命令在 Windows x64 PowerShell 执行，使用 Git 和 Python 3.12 x64。

## 首次复现

在空的共同父目录执行。已有仓库可跳过对应 clone。启动器按自身位置查找并列的资料库，可在命令末尾传 `--docs 路径`。

```powershell
git clone --depth 1 https://github.com/Z-zjd/llama.cpp.git
git clone --depth 1 https://github.com/Z-zjd/Qwen3-Inference-Optimization-Docs.git
python -X utf8 .\llama.cpp\course-qwen\reproduce.py replay
```

|入口（可双击）|Python 参数|工作与依赖|
|---|---|---|
|replay.cmd|replay|标准库离线核验六组归档、共享接口、质量统计、跨轮验证与 Roofline。无需安装模型或 CUDA。|
|setup.cmd|setup|首次联网在共同父目录创建 .venv-qwen，安装平台依赖并执行 pip check。|
|test.cmd|test|在上一步环境运行两个模块的测试，默认不启动模型。|
|dashboard.cmd|dashboard|本机浏览器访问 http://127.0.0.1:8501，可用 --port 8766 改端口。Ctrl+C 停止。|
|仅命令行|hardware|具备本地权重和两个运行包后显式启动 CPU 与 CUDA 实机验收，详见 [平台说明](dashboard/README.md)。|

```powershell
$entry = ".\llama.cpp\course-qwen\reproduce.py"
python $entry setup
python $entry test
python $entry dashboard
```

每次 replay 都在共同父目录新建 qwen-replay-*，不改资料库。查看 replay.json 中的版本、推荐与计数。验收包括 1400 MiB 推荐 24 层、45 项跨轮检验中 6 项超限、人工复核后 72/176 通过及 GPU 拐点 60.301 FLOP/B。选参耗时随环境变化。无模型时执行页禁用启动，仍可查看归档。若 pip 安装失败先检查 Python 版本和包源网络。

## 重新采集实验

以下步骤需要另行下载模型与运行包，容量和硬件要求高于离线复算。按实验一至六顺序执行后文命令，每组独立输出。请勿将自动生成结果覆盖课程原始归档。带宽测量和复算另见 [optimizer](optimizer/README.md)。

使用 Python 3.12。将 runtime 与 Qwen3-0.6B-Q8_0.gguf 放在 llama.cpp 同级目录。运行 python check_qwen.py 校验并测速，双击 start.cmd 启动本地聊天。详见[环境说明](https://github.com/Z-zjd/Qwen3-Inference-Optimization-Docs/blob/main/sources/environment.md)。

## 1.7B 量化复现

Windows x64、Python 3.12、NVIDIA 驱动和 nvidia-smi。以下命令在包含 llama.cpp 的父目录中执行。将 [b13369 Vulkan x64](https://github.com/ggml-org/llama.cpp/releases/tag/b13369) 解压到同级 runtime，确认 llama-bench.exe、llama-server.exe、llama-quantize.exe 直接位于该目录。预留 20 GiB 以上空间。关掉其他推理服务，确认 Vulkan0 和 nvidia-smi 设备 0 都为 RTX 4060。

~~~powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$src = ".\llama.cpp\course-qwen"
& $py -m pip install -r "$src\requirements-win.txt"
& $py "$src\prepare.py"
& $py "$src\bench.py"
# 将下行替换为 bench.py 实际打印的本轮目录
$run = "results\quant-YYYYMMDD-HHMMSS"
& $py "$src\quality.py" $run
& $py "$src\summarize.py" $run
~~~

prepare.py 依据 source.json 校验固定版本的权重和配置，缺失时下载到 q17verified。中断文件需移出后重试。转换器使用仓库自带 gguf-py，从 BF16 转为 F16 GGUF，再从 F16 分别量化。生成文件与校验清单位于 gguf17。

bench.py 在每个精度下先测 CPU 再测 GPU。quality.py 临时使用 127.0.0.1:18179，每种精度独立启动，完成后停止。summarize.py 仅需 Python 标准库和同目录 prepare.py，可针对[资料仓库](https://github.com/Z-zjd/Qwen3-Inference-Optimization-Docs)归档结果离线重建表格与图。

使用 AI 辅助编写脚本和整理文档。用 SHA-256、后端标识、逐次计时及逐题输出核验。课程扩展与上游主程序分开存放。

## 实验二 · CPU 多线程

在与上节相同的工作目录运行，使用已生成的 gguf17/Q4_K_M.gguf。只需 Python 3.12 标准库和 b13369 运行包。启动前关闭其他推理服务。

~~~powershell
.\.venv\Scripts\python.exe .\llama.cpp\course-qwen\cpu_threads.py
# 将下行最后一个参数替换为本轮实际输出目录
.\.venv\Scripts\python.exe .\llama.cpp\course-qwen\cpu_summary.py results\threads-YYYYMMDD-HHMMSS
~~~

每档运行两次，每次由 llama-bench 默认预热后测 3 次。第二轮逆序，最后额外复测 8 线程，不并入六样本均值。程序校验模型、构建版本、线程数和 CPU 卸载设置。分析脚本从 samples_ns 重新计算各次速度，核对 JSON 均值与标准差，生成 runs.csv、summary.md 与 speedup.svg。也可对资料仓库内的同结构目录离线运行。

离线汇总后，在同一父目录执行以下命令，以一段独立英文输入验证两阶段线程选择。仅对新测量目录执行，脚本拒绝覆盖已有 validation 目录。

~~~powershell
.\.venv\Scripts\python.exe .\llama.cpp\course-qwen\validate_threads.py results\threads-YYYYMMDD-HHMMSS
~~~

脚本从 runs.csv 排除末次 8 线程复测，分别选出提示处理和生成均值最大的线程数，交错对比固定 8 线程。输出 timings.csv 和逐轮计时摘录。耗时为两段内部计算之和，不包含加载与采样。stdout_sha256 用于核对六次输出是否一致。

## 实验三 · CPU、Vulkan、CUDA

固定使用[官方 b13369 Windows x64 发布包](https://github.com/ggml-org/llama.cpp/releases/tag/b13369)，权重沿用实验一。把 Vulkan 包解压至 runtime，把下列两个 CUDA 包解压至同一 cuda124 目录。两个目录均与 llama.cpp 同级，不覆盖系统 DLL 或修改全局 PATH。使用 Get-FileHash 核对 SHA-256。

|文件|SHA-256|
|---|---|
|llama-b13369-bin-win-vulkan-x64.zip|50d710aa1286c886586e8548b64f9c7d251babab5c20200aefb9ac81a057b471|
|llama-b13369-bin-win-cuda-12.4-x64.zip|5cea8f6a0bd84b521732a3552a1d9292e7e0abc7ce98a71e9c7fa72dec6af2f1|
|cudart-llama-bin-win-cuda-12.4-x64.zip|8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6|

在父目录执行。先确认 Vulkan0、CUDA0 和 nvidia-smi 设备 0 都指向同一块 RTX 4060 Laptop。停止其他推理服务。

~~~powershell
.\runtime\llama-bench.exe --list-devices
.\cuda124\llama-bench.exe --list-devices
nvidia-smi -L
.\.venv\Scripts\python.exe .\llama.cpp\course-qwen\backends.py
# 最后一个参数填入本轮输出目录
.\.venv\Scripts\python.exe .\llama.cpp\course-qwen\backend_summary.py results\backends-YYYYMMDD-HHMMSS
~~~

分析只依赖 Python 标准库和本目录下的脚本，可以对资料仓库中的原始数据目录运行。设备、模型或构建不匹配时脚本会退出。各轮 JSON 是 llama-bench 原始输出，TXT 摘录卸载日志，CSV 依次记录本地时间、整卡已用显存 MiB、温度 °C 和利用率百分比。分组按实际设备和卸载层数识别，CPU 使用 Vulkan 发行包的 CPU 路径。

## 实验四 · CUDA 卸载层数

沿用实验三的 cuda124 与实验一的 Q4_K_M。固定 8 线程，使用同一可执行文件，0 层显式指定 none。先校验模型 SHA-256，再按 0、16、28、8、24、4、20、12、29 和逆序各跑一轮。每档独立预热，pp256 和 tg64 分别重复三次。完成两轮后另行运行设备映射核验，避免核验负载干扰计时。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$src = ".\llama.cpp\course-qwen"
& $py "$src\offload.py"
# 替换为本轮输出目录
$r = "results\offload-YYYYMMDD-HHMMSS"
& $py "$src\offload_map.py" $r
& $py "$src\offload_summary.py" $r
~~~

已有完整归档可仅执行最后一步。脚本读取日志、计时 JSON 和整卡 CSV，分别保留日志概述和逐层分配，重算每组计时均值和标准差，生成 runs.csv、summary.md 和 throughput.svg。显存预算选择以两轮中较高的观测峰值增量为参考，不直接更改本机启动配置。

## 实验五 · 输入长度和 KV Cache

沿用实验三的 cuda124 目录和实验一的 gguf17/Q4_K_M.gguf。确保 CUDA0 与 nvidia-smi 设备 0 均为目标独显，关闭其他推理服务，保持 127.0.0.1:18259 空闲。Windows、Python 3.12 标准库。以下从包含 llama.cpp 的父目录执行。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$src = ".\llama.cpp\course-qwen"
& $py "$src\kv_context.py"
# 将下行替换为实际输出的本轮目录
$r = "results\kv-YYYYMMDD-HHMMSS"
& $py "$src\kv_capacity.py" $r
& $py "$src\kv_summary.py" $r
~~~

首步轮换启动 9 个本机临时服务，逐个停止，保留 JSONL 测量、启动摘录和 CSV 显卡采样。每次先以 256 tokens 预热，固定 8448 窗口和 64 个输出。脚本以随机种子 42 生成同源输入，单轮内各格式使用相同长度顺序。第二步独立调整窗口容量，使用 llama-completion 读取实际 KV 分配，不参与测速。最后一步只需原始归档，验证 63 次无前缀复用请求、21 个容量点和计时换算，再输出 summary.csv、summary.md、context.svg。

输入是合成 token ID，不能据输出推断回答质量。不要将整卡峰值增量视为 KV 缓存本身。每次正式实验使用独立时间戳目录，复现实验时不要在已有归档上重跑容量采集。

## 实验六 · 三种模型规模

在包含 llama.cpp 的工作目录中操作。复用实验三的 b13369 cuda124 和 Python 3.12。需要 nvidia-smi、curl.exe，保证 CUDA0 与显卡 0 对应同一 RTX 4060，127.0.0.1:18259 空闲。三份模型共约 4 GB，均为 Unsloth 发布的 Qwen3 非 Base 版 Q4_K_M。源版本、名称、字节数和 SHA-256 见 scale_models.json。

~~~powershell
$py = ".\.venv\Scripts\python.exe"
$src = ".\llama.cpp\course-qwen"
& $py "$src\scale.py" --download
# 将下行路径替换为本次输出目录
& $py "$src\scale_summary.py" results\scale-YYYYMMDD-HHMMSS
~~~

--download 从固定 Hugging Face 版本下载缺失文件。也可手动放入 scale6 目录后省略此选项。已存在但校验不符的文件不会自动覆盖。本次使用 ModelScope 同名仓库镜像，经哈希核验。不要混入前几组的本地转换版。推理时依次启动本机服务，完成每个会话后退出。每轮三种规模循环换位，第一轮测速后附加固定小测。

归档复核只需 Python 标准库，将 scale_summary.py 的目录参数换成资料仓库内对应目录即可。输入生成、流式计时沿用 kv_context.py，题目冻结于 scale_questions.py。runs.csv 同一会话两条记录共享一个显存增量，不应作为两次独立显存观测。

可选的提示敏感性补测在主实验之后、汇总之前执行。将 $r 设置为本轮 results 目录，运行以下命令。

~~~powershell
& $py "$src\scale.py" --control $r
& $py "$src\scale_summary.py" $r
~~~

补测只移除数字示例，沿用其余问答设置。no-example 目录保存各模型的独立会话，目录已存在时拒绝覆盖。补测会话的预热和测速不计入主实验，汇总脚本仅使用其设备记录和逐题结果。
