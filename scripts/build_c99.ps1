$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$MsysBin = "C:\msys64\ucrt64\bin"
if (Test-Path $MsysBin) {
    $env:PATH = "$MsysBin;$env:PATH"
}
$C99Dir = Join-Path $RepoRoot "runtime\c99"
$OutExe = Join-Path $C99Dir "principia_cli.exe"
gcc -std=c99 -O2 -Wall -Wextra -Werror (Join-Path $C99Dir "principia_rt.c") (Join-Path $C99Dir "principia_cli.c") -lm -o $OutExe
Write-Host "Built $OutExe"
Get-Item $OutExe | Select-Object Name, Length
