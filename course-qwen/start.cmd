@echo off
cd /d "%~dp0..\.."
echo Open http://127.0.0.1:18080 after loading. Press Ctrl+C to stop.
runtime\llama-server.exe -m Qwen3-0.6B-Q8_0.gguf -dev Vulkan0 -ngl 99 -c 8192 -np 1 --reasoning off --host 127.0.0.1 --port 18080 --webui
if errorlevel 1 pause

