$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_c99.ps1")
python -m pytest -q
python -m principia.cli smoke
python -m principia.cli evidence
