@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Create .venv and install requirements first. See README.md.
    pause
    exit /b 1
)
setlocal
set "PATH=%CD%\.venv\Scripts;%PATH%"
".venv\Scripts\python.exe" -m jupyterlab
if errorlevel 1 pause
