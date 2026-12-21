@echo off
setlocal
cd /d "%~dp0"
if exist "runtime\pythonw.exe" (
    start "" "runtime\pythonw.exe" -B "start_studio.py"
    exit /b
)
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv
if errorlevel 1 python -m venv .venv
if errorlevel 1 goto fail
:install
".venv\Scripts\python.exe" -m pip install -r requirements-studio.txt
if errorlevel 1 goto fail
start "" ".venv\Scripts\pythonw.exe" -B "start_studio.py"
exit /b
:fail
echo Studio needs Python 3.12 x64 or the complete portable ZIP.
pause
exit /b 1
