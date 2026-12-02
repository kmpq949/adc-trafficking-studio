# ADC Trafficking Studio — Windows Setup Script for Optional Local Python Computational Engine
# Usage: .\scripts\setup-local-engine.ps1 [-WithCellpose] [-WithGpu]
param(
    [switch]$WithCellpose,
    [switch]$WithGpu
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvDir = Join-Path $RepoRoot "local-engine\.venv"

Write-Host "=== ADC Trafficking Studio: Local Computational Engine Setup ===" -ForegroundColor Cyan
if (-not (Test-Path $VenvDir)) {
    Write-Host "Creating Python virtual environment at $VenvDir ..."
    python -m venv $VenvDir
}

$Pip = Join-Path $VenvDir "Scripts\pip.exe"
& $Pip install --upgrade pip
& $Pip install -r (Join-Path $RepoRoot "local-engine\requirements.txt")

if ($WithCellpose) {
    if ($WithGpu) {
        Write-Host "Installing PyTorch (CUDA 12.1) + pinned Cellpose 3.1.0 ..." -ForegroundColor Yellow
        & $Pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    } else {
        Write-Host "Installing PyTorch (CPU) + pinned Cellpose 3.1.0 ..." -ForegroundColor Yellow
        & $Pip install torch==2.5.1
    }
    & $Pip install cellpose==3.1.0
}

Write-Host "Setup complete. Launch locally with .\scripts\start-local-engine.ps1" -ForegroundColor Green
