@echo off
%SystemRoot%\System32\chcp.com 65001 >nul 2>&1
title YOLO26 1.0 - Install Dependencies

%SystemRoot%\System32\cmd.exe /c ""

echo ============================================================
echo   YOLO26 1.0  Dependency Installer
echo ============================================================
echo.

:: ── 修复当前进程的 PATH（补回 System32）────────────────────────
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%SystemRoot%\System32\WindowsPowerShell\v1.0\;%PATH%"

cd /d "E:\YOLO26 1.0"

:: ── 查找 Python（优先 3.10，其次 3.12，最后 PATH）──────────────
set "PY="

if exist "C:\Users\polaris\AppData\Local\Programs\Python\Python310\python.exe" (
    set "PY=C:\Users\polaris\AppData\Local\Programs\Python\Python310\python.exe"
    goto :py_found
)
if exist "C:\Users\polaris\AppData\Local\Programs\Python\Python312\python.exe" (
    set "PY=C:\Users\polaris\AppData\Local\Programs\Python\Python312\python.exe"
    goto :py_found
)
:: 尝试 PATH 里的 python
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set "PY=python"
    goto :py_found
)

echo [ERROR] Python not found at known locations. Please install Python 3.10+
echo   Expected: C:\Users\polaris\AppData\Local\Programs\Python\Python310\
pause
exit /b 1

:py_found
echo [INFO] Using Python: %PY%
"%PY%" --version
echo.

:: ── 升级 pip ────────────────────────────────────────────────────
echo [Step 0/3] Upgrading pip...
"%PY%" -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo [WARN] pip upgrade failed, continuing anyway...
)
echo.

:: ── 基础依赖 ────────────────────────────────────────────────────
echo [Step 1/3] Installing base dependencies...
"%PY%" -m pip install "gradio>=5.0.0,<6.0.0" "opencv-python" "numpy>=1.23.0,<2.0.0" "scikit-learn" "openpyxl" "pyyaml"
if %errorlevel% neq 0 (
    echo [ERROR] Base dependency install failed!
    pause
    exit /b 1
)
echo [OK] Base dependencies installed.
echo.

:: ── ultralytics (YOLO26) ────────────────────────────────────────
echo [Step 2/3] Installing ultralytics (YOLO26)...
if exist "E:\YOLO26model\setup.py" (
    "%PY%" -m pip install "E:\YOLO26model" --no-deps
) else (
    echo [WARN] E:\YOLO26model not found, skipping local install
)
"%PY%" -m pip install ultralytics-thop psutil py-cpuinfo pandas seaborn scipy tqdm matplotlib pillow requests
if %errorlevel% neq 0 (
    echo [ERROR] ultralytics dependencies install failed!
    pause
    exit /b 1
)
echo [OK] ultralytics installed.
echo.

:: ── PyTorch CUDA 12.4 ───────────────────────────────────────────
echo [Step 3/3] Installing PyTorch with CUDA 12.4 (RTX 4060)...
echo [INFO] This may take several minutes...
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if %errorlevel% neq 0 (
    echo [ERROR] PyTorch install failed!
    pause
    exit /b 1
)
echo [OK] PyTorch installed.
echo.

echo ============================================================
echo   All dependencies installed successfully!
echo   Run [Launch_App.bat] to start the application.
echo ============================================================
echo.
pause
