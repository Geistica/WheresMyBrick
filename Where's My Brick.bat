@echo off
rem Starts Where's My Brick?. You can also drag one or more PDFs onto this file.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo First run: setting up...
  python -m venv .venv || goto :err
  ".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || goto :err
)
start "" ".venv\Scripts\pythonw.exe" app.py %*
exit /b
:err
echo Setup failed. Is Python 3.10+ installed and on PATH?
pause
