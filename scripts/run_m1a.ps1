# M1-A reproducible entry point (Windows PowerShell).
#
#   .\scripts\run_m1a.ps1
#   .\scripts\run_m1a.ps1 --gui
#   .\scripts\run_m1a.ps1 --label m1a_retry
#
# The Python process writes runs/m1a_<timestamp>/run.log; this wrapper only
# fixes the EULA variable and forwards every argument to scripts/run_m1a.py.
$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"

$python = "D:\isaac\sim62\Scripts\python.exe"
$script = Join-Path (Split-Path -Parent $PSScriptRoot) "scripts\run_m1a.py"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Isaac Sim Python interpreter not found: $python"
}
if (-not (Test-Path -LiteralPath $script)) {
    throw "M1-A driver not found: $script"
}

& $python $script @args
exit $LASTEXITCODE
