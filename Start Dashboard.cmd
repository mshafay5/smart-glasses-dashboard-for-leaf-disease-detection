@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Install the local Python and YOLO dependencies first. See DASHBOARD.md.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -B launch_dashboard.py
