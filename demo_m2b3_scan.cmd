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
echo  M2-B.3 scan / point cloud demo
echo  1 = Live scan (Isaac + Open3D)
echo  2 = Open an existing PLY only (no Isaac scan)
set /p MODE=Choose [1/2, default 1]: 
if "%MODE%"=="2" goto load_ply

set "POLICY=local_greedy"
set "STEPS=6"
echo.
echo  Policy:
echo  1 = LocalGreedy NBV
echo  2 = MockVLM (scripted, not a real VLM)
echo  3 = FixedView
set /p CHOICE=Choose [1/2/3, default 1]: 
if "%CHOICE%"=="2" set "POLICY=mock_vlm"
if "%CHOICE%"=="3" set "POLICY=fixed"
if "%CHOICE%"=="3" set "STEPS=4"
if "%CHOICE%"=="2" set "STEPS=3"

set "LIVE=%CD%\runs\m2b3_live_cloud"
set "EPI=%CD%\runs\m2b3_episodes"
if not exist "%LIVE%" mkdir "%LIVE%"
if not exist "%EPI%" mkdir "%EPI%"
set "OMNI_KIT_ACCEPT_EULA=YES"

if exist "%LIVE%\latest_cloud.npz" del /q "%LIVE%\latest_cloud.npz"

echo.
echo [1/2] Opening Open3D live cloud window (empty until first capture)...
start "Open3D Live Cloud" /D "%CD%" "%PY%" scripts\live_cloud_viewer.py --dir "%LIVE%" --no-preload --follow-mode --poll-interval 0.1
timeout /t 2 /nobreak >nul

echo [2/2] Starting Isaac Sim scan (%POLICY%, %STEPS% steps)...
echo.
"%PY%" scripts\run_m2b3_episode.py --gui --fast-motion --policy %POLICY% --max-steps %STEPS% --label m2b3_demo --episode-root "%EPI%" --live-cloud-dir "%LIVE%" --hold-seconds 30

echo.
echo ============================================================
echo Done. Results are saved here:
echo   Episode : %EPI%
echo   Point cloud stream: %LIVE%\latest_cloud.npz
echo   Screenshots / RGB-D / maps: inside the newest episode folder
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
