@echo off
chcp 65001 >nul
title Ex01 - Tao The Ma QR In San (BLE Wi-Fi + Web Dieu Khien)
cd /d "%~dp0"
python make_printable_qr.py %*
if exist "QR_IN_SAN_EX01.png" start "" "QR_IN_SAN_EX01.png"
pause
