@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=D:\isaac\sim62\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)
title M5 - Isaac scan and live Open3D
"%PY%" -u scripts\demo_m5.py scan %*
set "RC=%ERRORLEVEL%"
if "%~1"=="--check" exit /b %RC%
echo.
pause
exit /b %RC%
