@echo off
chcp 65001 >nul
echo 正在启动 YOLOv11 实时识别系统（Pixi 环境）...
cd /d %~dp0
pixi run python app.py
if %errorlevel% neq 0 (
    echo.
    echo 启动失败！请确保：
    echo   1. 已运行 pixi install 安装环境
    echo   2. 当前目录包含 pixi.toml 文件
    echo.
    pause
)
