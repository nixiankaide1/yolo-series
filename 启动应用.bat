@echo off
%SystemRoot%\System32\chcp.com 65001 >nul 2>&1
title YOLO26 1.0 - WebUI

:: ── 修复当前进程的 PATH（补回 System32）────────────────────────
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0\;%PATH%"

cd /d "E:\YOLO26 1.0"

:: ── 查找 Python ─────────────────────────────────────────────────
set "PY="

if exist "C:\Users\polaris\AppData\Local\Programs\Python\Python310\python.exe" (
    set "PY=C:\Users\polaris\AppData\Local\Programs\Python\Python310\python.exe"
    goto :py_found
)
if exist "C:\Users\polaris\AppData\Local\Programs\Python\Python312\python.exe" (
    set "PY=C:\Users\polaris\AppData\Local\Programs\Python\Python312\python.exe"
    goto :py_found
)
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set "PY=python"
    goto :py_found
)

echo [ERROR] Python not found. Run [Install_Dependencies.bat] first.
pause
exit /b 1

:py_found
echo ============================================================
echo   YOLO26 1.0  WebUI Starting...
echo   Python: %PY%
echo   URL:    http://127.0.0.1:7861
echo   Stop:   Ctrl+C
echo ============================================================
echo.

:: ── 启动应用 ─────────────────────────────────────────────────────
"%PY%" app.py
set "EXIT_CODE=%errorlevel%"

:: ── 异常退出时保持窗口 ───────────────────────────────────────────
if %EXIT_CODE% neq 0 (
    echo.
    echo ============================================================
    echo   [ERROR] app.py exited with code %EXIT_CODE%
    echo   Please check the error messages above.
    echo ============================================================
)
echo.
pause
