@echo off
setlocal
cd /d "%~dp0"
set "PY=D:\isaac\sim62\Scripts\python.exe"
if not exist "%PY%" (
  echo Python not found: %PY%
  pause
  exit /b 1
)
echo Starting Open3D viewer...
start "Open3D Live Cloud" "%PY%" "%~dp0scripts\live_cloud_viewer.py" --dir "%~dp0runs\live_cloud" --poll-interval 0.1
timeout /t 2 /nobreak >nul
echo.
echo Publishing demo frames (RGB / Depth / Normal) at 1.5 s per frame.
echo In the Open3D window: 1 = RGB, 2 = Depth, 3 = Normal, R = reset view, Q = quit.
echo Press Ctrl+C in this window to stop publishing.
echo.
"%PY%" "%~dp0scripts\publish_live_cloud.py" --ply "%~dp0runs\m1b1_canonical_20261113_145240\fused\fused_pointcloud.ply" --out-dir "%~dp0runs\live_cloud" --interval 1.5 --loop
endlocal
