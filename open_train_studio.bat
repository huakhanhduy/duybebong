@echo off
chcp 65001 >nul
title Dy be bong - Studio Thu Giong & Train AI Local
cd /d "%~dp0"

echo Dang kiem tra server AI local (cong 8186)...
powershell -NoLogo -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://localhost:8186/api/health | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo Khoi dong server AI Local...
    start "Ex01 - Local AI Voice & Web (8186)" cmd /k "chcp 65001 >nul && cd /d %~dp0ai_voice && python server.py"
    timeout /t 3 /nobreak >nul
)

start "" "http://localhost:8186/train.html"
