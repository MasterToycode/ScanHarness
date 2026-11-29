$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
& "D:\isaac\sim62\Scripts\python.exe" "D:\isaac\embodied_ai\scripts\fuse_pointclouds.py" @args
exit $LASTEXITCODE
