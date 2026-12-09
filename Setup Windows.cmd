@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 goto use_python
py -3.12 setup_windows.py %*
goto finish
:use_python
python setup_windows.py %*
:finish
set "SETUP_RESULT=%errorlevel%"
if not "%SETUP_RESULT%"=="0" echo Setup did not complete. See the error above and docs/WINDOWS_SETUP.md.
pause
exit /b %SETUP_RESULT%
