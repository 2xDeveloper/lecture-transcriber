@echo off
setlocal enabledelayedexpansion
title Lecture Transcriber - Setup
cd /d "%~dp0"

echo.
echo  ==================================================
echo   Lecture Transcriber - one time setup
echo  ==================================================
echo.

REM ---------------------------------------------------------------- Python
set "PY_CMD="
py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
if not defined PY_CMD (
    py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
)
if not defined PY_CMD (
    python --version >nul 2>&1 && set "PY_CMD=python"
)
if not defined PY_CMD (
    echo  [X] Python was not found.
    echo      Install Python 3.11 from https://www.python.org/downloads/release/python-3119/
    echo      and be sure to tick "Add python.exe to PATH".
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%v in ('%PY_CMD% --version 2^>^&1') do set "PY_VER=%%v"
echo  [1/4] Using !PY_VER!

REM ------------------------------------------------------------ FFmpeg
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo  [2/4] FFmpeg not found - installing with winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    where ffmpeg >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  [!] FFmpeg was installed but is not on PATH in this window yet.
        echo      Close this window, open a new one, and run setup.bat again
        echo      to verify. If winget failed, download FFmpeg from
        echo      https://www.gyan.dev/ffmpeg/builds/ and add its bin folder to PATH.
        echo.
    )
) else (
    echo  [2/4] FFmpeg found.
)

REM ---------------------------------------------------- Virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo  [3/4] Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo  [X] Could not create the virtual environment.
        pause
        exit /b 1
    )
) else (
    echo  [3/4] Virtual environment already exists.
)

REM ------------------------------------------------------------ Dependencies
echo  [4/4] Installing Python packages ^(this downloads ~1.4 GB of CUDA libraries^)...
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo  [X] Installing dependencies failed. Scroll up for the error.
    pause
    exit /b 1
)

echo.
echo  ------------------------------------------------
echo   Checking your setup
echo  ------------------------------------------------
".venv\Scripts\python.exe" check_setup.py

echo.
echo  Setup finished. Double-click start.bat to launch the app.
echo.
pause
