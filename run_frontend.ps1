# PowerShell script to launch the ParaDetect AI+ Vite React frontend
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Starting ParaDetect AI+ React Dashboard (Port 5173)" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

Set-Location frontend
npm run dev
