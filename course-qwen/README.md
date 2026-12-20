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
