# PowerShell script to launch the ParaDetect AI+ FastAPI backend server
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting ParaDetect AI+ FastAPI Backend Server (Port 8000)" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

if (-Not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[!] Virtual environment not found in .venv. Please create it first." -ForegroundColor Red
    exit 1
}

$env:PYTHONPATH = "backend"
& ".venv\Scripts\python.exe" -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
