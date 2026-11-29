param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"

$python = "D:\isaac\sim62\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "run_m1b0.py"

& $python $script @ScriptArgs
exit $LASTEXITCODE
