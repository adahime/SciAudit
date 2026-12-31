@echo off
chcp 65001 >nul
set PYTHONUTF8=1
title SciAudit Verification Console v1.2.0
color 0A
cd /d "%~dp0"
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    python -m sciaudit shell %*
) else (
    py -3 -m sciaudit shell %*
)
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [Error] Python 3.10+ with NumPy was not found in PATH.
    pause
)
