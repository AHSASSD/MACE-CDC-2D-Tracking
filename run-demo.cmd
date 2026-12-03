@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 exit /b 1
)
if not exist ".venv\mace-deps-installed" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 exit /b 1
  type nul > ".venv\mace-deps-installed"
)
".venv\Scripts\python.exe" -m mace_tracking %*
