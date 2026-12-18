@echo off
chcp 65001 >nul
powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match '^python(\.exe)?$' -and $_.CommandLine -match 'server\.py' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
timeout /t 1 /nobreak >nul
start "Ex01 - Local AI Voice & Web Dashboard (8186)" cmd /k "chcp 65001 >nul && cd /d %~dp0ai_voice && python server.py"
timeout /t 2 /nobreak >nul
start "" "http://localhost:8186"
