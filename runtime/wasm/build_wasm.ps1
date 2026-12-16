# Optional WebAssembly build script for PRINCIPIA C99 runtime (requires clang + wasm-ld / wasi-sysroot)
$ErrorActionPreference = "Stop"
$Clang = "C:\Program Files\LLVM\bin\clang.exe"
if (-not (Test-Path $Clang)) {
    Write-Host "LLVM clang not found at $Clang"
    exit 1
}
Write-Host "Checking clang wasm32 target..."
& $Clang --version
Write-Host "To build with wasi-sdk sysroot installed:"
Write-Host "  clang --target=wasm32-wasi -O2 -Wl,--no-entry -Wl,--export-all ../c99/principia_rt.c -o principia_rt.wasm"
