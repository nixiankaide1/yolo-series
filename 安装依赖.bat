@echo off
chcp 65001 >nul

set PYTHON_PATH=%~dp0py311\python.exe

if not exist "%PYTHON_PATH%" (
    echo Python not found: %PYTHON_PATH%
    pause
    exit /b 1
)

echo Installing dependencies...
"%PYTHON_PATH%" -m pip install --upgrade pip -q
"%PYTHON_PATH%" -m pip install -r requirements.txt -q
"%PYTHON_PATH%" -m pip install dill -q

echo Installing PyTorch with CUDA...
"%PYTHON_PATH%" -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118 -q

echo Done!
pause
