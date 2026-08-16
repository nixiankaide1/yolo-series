@echo off
chcp 65001 >nul

set PYTHON_PATH=%~dp0py311\python.exe

if not exist "%PYTHON_PATH%" (
    echo Python not found: %PYTHON_PATH%
    pause
    exit /b 1
)

echo Testing CUDA...
"%PYTHON_PATH%" -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('GPU count:', torch.cuda.device_count() if torch.cuda.is_available() else 0); print('GPU name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

pause
