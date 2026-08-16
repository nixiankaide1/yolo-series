@echo off
chcp 65001 >nul
echo Starting YOLOv11 Real-time Detection (Pixi)...
cd /d %~dp0
pixi run python app.py
if %errorlevel% neq 0 (
    echo.
    echo Startup failed. Ensure:
    echo   1. Run 'pixi install' first
    echo   2. pixi.toml exists in current directory
    echo.
    pause
)
