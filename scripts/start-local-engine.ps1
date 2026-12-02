# ADC Trafficking Studio — Windows Launch Script (Local Engine + Same-Origin Static UI)
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Python = Join-Path $RepoRoot "local-engine\.venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Error "Local engine environment not found. Run .\scripts\setup-local-engine.ps1 first."
    exit 1
}

$env:ADC_ENGINE_HOST = "127.0.0.1"
$env:ADC_ENGINE_PORT = "8765"

Write-Host "Starting ADC Trafficking Studio Local Computational Engine on http://127.0.0.1:8765" -ForegroundColor Cyan
Write-Host "Security: Bound strictly to 127.0.0.1 (localhost only). Press Ctrl+C to stop." -ForegroundColor Gray
& $Python (Join-Path $RepoRoot "local-engine\api\main.py")
