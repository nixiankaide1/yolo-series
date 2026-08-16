@echo off
%SystemRoot%\System32\chcp.com 65001 >nul 2>&1
title Fix System PATH

:: 此脚本需要管理员权限运行
:: 功能：将 System32 等关键路径永久添加回用户 PATH 环境变量

echo ============================================================
echo   Fix Windows PATH - Add missing System32 entries
echo   Run as Administrator for best results
echo ============================================================
echo.

:: 当前 PATH 诊断
echo [INFO] Current PATH (first 5 entries):
echo %PATH:~0,300%...
echo.

:: 使用 PowerShell 修复用户级 PATH
%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe -NoProfile -Command ^
"$sys32 = @('%SystemRoot%\System32','%SystemRoot%','%SystemRoot%\System32\Wbem','%SystemRoot%\System32\WindowsPowerShell\v1.0'); $cur = [Environment]::GetEnvironmentVariable('PATH','User'); $parts = $cur -split ';' | Where-Object {$_}; $missing = $sys32 | Where-Object {$_ -notin $parts}; if ($missing.Count -gt 0) {$new = ($missing + $parts) -join ';'; [Environment]::SetEnvironmentVariable('PATH',$new,'User'); Write-Host '[OK] Added to user PATH:'; $missing | ForEach-Object {Write-Host '  ' $_}} else {Write-Host '[INFO] System32 paths already in PATH, no changes needed'}"

echo.
echo [INFO] PATH fix applied. Please RESTART all cmd/bat windows for changes to take effect.
echo.
pause
