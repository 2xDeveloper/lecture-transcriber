@echo off
title Lecture Transcriber
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  The Python environment is missing.
    echo  Please run setup.bat first ^(double-click it^), then try again.
    echo.
    pause
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo.
    echo  Warning: FFmpeg was not found on PATH.
    echo  Run setup.bat, or install it manually with:
    echo      winget install Gyan.FFmpeg
    echo.
)

echo.
echo  Starting Lecture Transcriber...
echo  The browser will open at http://127.0.0.1:8000
echo  Keep this window open while you transcribe. Press Ctrl+C to stop.
echo.

".venv\Scripts\python.exe" app.py
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo  The server stopped with exit code %EXIT_CODE%.
    echo  Scroll up to see what went wrong.
    echo.
    pause
)
