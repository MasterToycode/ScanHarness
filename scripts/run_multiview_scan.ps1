$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
& "D:\isaac\sim62\Scripts\python.exe" "D:\isaac\embodied_ai\scripts\run_multiview_scan.py" @args
exit $LASTEXITCODE
