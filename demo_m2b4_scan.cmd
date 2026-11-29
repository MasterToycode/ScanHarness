@echo off
setlocal
cd /d "%~dp0"
set "PY=D:\isaac\sim62\Scripts\python.exe"
if not exist "%PY%" (
  echo [ERROR] Python not found: %PY%
  pause
  exit /b 1
)

echo.
echo  M2-B.4 stable-base scan demo
echo  1 = Live scan (Isaac + Open3D)
echo  2 = Open an existing PLY only (no Isaac scan)
set /p MODE=Choose [1/2, default 1]: 
if "%MODE%"=="2" goto load_ply

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "LIVE=%CD%\runs\m2b4_live_cloud"
set "EPI=%CD%\runs\m2b4_episodes"
set "TRACE=%CD%\runs\m2b4_demo_traces\%STAMP%"
if not exist "%LIVE%" mkdir "%LIVE%"
if not exist "%EPI%" mkdir "%EPI%"
if not exist "%TRACE%" mkdir "%TRACE%"
set "OMNI_KIT_ACCEPT_EULA=YES"

if exist "%LIVE%\latest_cloud.npz" del /q "%LIVE%\latest_cloud.npz"

echo.
echo [1/2] Opening Open3D live cloud window (empty until first capture)...
start "Open3D Live Cloud" /D "%CD%" "%PY%" scripts\live_cloud_viewer.py --dir "%LIVE%" --no-preload --follow-mode --poll-interval 0.1
timeout /t 2 /nobreak >nul

echo [2/2] Starting Isaac Sim scan (local_greedy, 6 steps, M2-B4 controller + quality gate)...
echo [NOTE] Keep the Isaac window open until the scan finishes. Closing it stops the scan.
echo.
"%PY%" scripts\run_m2b3_episode.py --gui --fast-motion --policy local_greedy --max-steps 6 --label m2b4_demo --episode-root "%EPI%" --live-cloud-dir "%LIVE%" --quality-gate --motion-trace-dir "%TRACE%" --hold-seconds 30
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
  echo.
  echo [ERROR] Scan exited with code %RC%.
  echo Close stale Isaac/Open3D windows, then run this demo again.
  pause
  exit /b %RC%
)
if not exist "%LIVE%\latest_cloud.npz" (
  echo.
  echo [WARN] No live cloud was produced. Check the console output above.
)

echo.
echo ============================================================
echo Done. Results are saved here:
echo   Episode : %EPI%
echo   Point cloud stream: %LIVE%\latest_cloud.npz
echo   Motion trace: %TRACE%
echo   RGB-D / maps: inside the newest episode folder
echo.
echo Open3D: 1=RGB 2=Depth 3=Normals  R=reset view  Q/Esc=quit
echo ============================================================
goto end

:load_ply
set "PLY=%CD%\runs\m1b1_canonical_20261113_145240\fused\fused_pointcloud.ply"
echo.
echo Default PLY: %PLY%
set /p PLY=PLY path [press Enter for default]: 
if not exist "%PLY%" (
  echo [ERROR] PLY not found: %PLY%
  pause
  exit /b 1
)
echo.
echo Opening %PLY%
"%PY%" scripts\live_cloud_viewer.py --ply "%PLY%"
goto end

:end
pause
