@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -m venv .venv || python -m venv .venv || goto fail
:install
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-lab.txt imageio-ffmpeg || goto fail
"%PY%" windows_run.py || goto fail
exit /b 0
:fail
echo Startup failed. Check the messages above and install Python 3.12 x64 if missing.
pause
exit /b 1
