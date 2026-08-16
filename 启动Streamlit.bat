@echo off
chcp 65001 >nul 2>&1
title YOLOv11 WebUI - Streamlit

echo.
echo ==============================================
echo      YOLOv11 WebUI - Streamlit Edition v2.0
echo ==============================================
echo.
echo  URL: http://localhost:8501
echo.
echo  Features:
echo  - Image/Video preview
echo  - Auto-save results to exports folder
echo  - Professional Excel export
echo.
echo  Press Ctrl+C to stop
echo.

cd /d "%~dp0"

:: Create exports folder if not exists
if not exist "exports" mkdir exports

python -m streamlit run streamlit_app.py --server.headless true --server.port 8501

pause
