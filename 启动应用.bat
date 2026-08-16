@echo off
chcp 65001 >nul

rem Bypass proxy for localhost (FLClash)
set no_proxy=localhost,127.0.0.1
set NO_PROXY=localhost,127.0.0.1

set PYTHON_PATH=%~dp0py311\python.exe
"%PYTHON_PATH%" "%~dp0app.py"
pause