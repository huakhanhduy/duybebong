@echo off
chcp 65001 >nul
title Ex01 - Export ONNX & Deploy Firebase Hosting
cd /d "%~dp0"

echo ========================================================================
echo   EX01 - EXPORT MODEL ONNX ^& DEPLOY LEN FIREBASE HOSTING (HTTPS)
echo ========================================================================
echo.

echo [1/2] Dang export model voice_cmd_cnn.pt sang ONNX cho trinh duyet...
python ai_voice\export_onnx.py
if errorlevel 1 (
    echo [LOI] Export ONNX that bai!
    pause
    exit /b 1
)

echo.
echo [2/2] Dang deploy len Firebase Hosting (https://huakhanhduy-ex01-voice.web.app)...
call firebase deploy --only hosting:ex01-voice --project fullterlab102
if errorlevel 1 (
    echo [LOI] Deploy Firebase that bai!
    pause
    exit /b 1
)

echo.
echo ========================================================================
echo   [OK] DA DEPLOY THANH CONG!
echo   Mo tren dien thoai (HTTPS - Ghi am Micro + AI On-Device):
echo     https://huakhanhduy-ex01-voice.web.app
echo ========================================================================
echo.
pause
