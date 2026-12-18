@echo off
chcp 65001 >nul
powershell -ExecutionPolicy Bypass -Command "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; . 'c:\HuaKhanhDuy\IoT\idf_env.ps1'; idf-flash '%~1'"
