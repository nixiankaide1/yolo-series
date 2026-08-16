@echo off
%SystemRoot%\System32\chcp.com 65001 >nul 2>&1
title YOLO26 1.0 - CUDA Check

:: ── 修复当前进程的 PATH（补回 System32）────────────────────────
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0\;%PATH%"

cd /d "E:\YOLO26 1.0"

echo ============================================================
echo   YOLO26 1.0  CUDA / GPU Diagnostics
echo ============================================================
echo.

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
echo [1] Python version:
"%PY%" --version
echo.

:: ── 调用独立诊断脚本（避免 bat 内多行 Python 换行问题）──────────
"%PY%" "E:\YOLO26 1.0\cuda_check.py"
echo.

:: ── YOLO26model 模型文件 ─────────────────────────────────────────
echo [6] YOLO26 model files in E:\YOLO26model\models\:
if exist "E:\YOLO26model\models" (
    dir /b /s "E:\YOLO26model\models\*.pt" 2>nul
    if %errorlevel% neq 0 echo   (no .pt files found)
) else (
    echo   [WARN] E:\YOLO26model\models\ not found
)
echo.

echo ============================================================
echo   Diagnostics complete.
echo ============================================================
echo.
pause
