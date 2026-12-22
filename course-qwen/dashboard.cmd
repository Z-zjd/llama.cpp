@echo off
python -X utf8 "%~dp0reproduce.py" dashboard %*
set "rc=%errorlevel%"
if not defined QWEN_NO_PAUSE pause
exit /b %rc%
