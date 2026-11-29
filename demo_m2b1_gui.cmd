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
start "M2-B.1 Live Cloud" "%PY%" "%~dp0scripts\live_cloud_viewer.py" --dir "%~dp0runs\live_cloud" --poll-interval 0.1
timeout /t 2 /nobreak >nul
echo.
echo Starting Isaac Sim M2-B.1 live scan (5 decisions).
echo The Isaac window shows the robot/workcell; the Open3D window shows the live cloud.
echo Close both windows when the demo is finished.
echo.
set "OMNI_KIT_ACCEPT_EULA=YES"
"%PY%" "%~dp0scripts\run_m2b1_scan.py" --gui --max-iterations 5 --hold-seconds 45 --live-cloud-dir "%~dp0runs\live_cloud" --label m2b1_demo
echo.
echo Scan finished. Press any key to close this launcher.
pause >nul
endlocal
