@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 goto try_launcher
python -X utf8 run_demo.py --reuse-environment
set "run_status=%ERRORLEVEL%"
if "%run_status%"=="9009" goto try_launcher
if not "%run_status%"=="3" goto done
:try_launcher
where py >nul 2>nul
if errorlevel 1 goto setup
py -3 -X utf8 run_demo.py --reuse-environment
set "run_status=%ERRORLEVEL%"
if "%run_status%"=="0" goto done
if "%run_status%"=="1" goto done
:setup
echo No compatible Python environment found. Installing dependencies in .venv.
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if errorlevel 1 (python -m venv .venv) else (py -3.11 -m venv .venv || py -3.10 -m venv .venv || py -3.12 -m venv .venv)
    if errorlevel 1 goto failed
)
if not exist ".venv\ai6-deps-installed" (
    ".venv\Scripts\python.exe" -m pip install "torch>=2.5,<3" --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    type nul > ".venv\ai6-deps-installed"
)
".venv\Scripts\python.exe" -X utf8 run_demo.py
set "run_status=%ERRORLEVEL%"
:done
if not defined MACE_NO_PAUSE pause
exit /b %run_status%
:failed
echo Setup failed. Check that Python 3.10-3.12 is installed and the package indexes are reachable.
if not defined MACE_NO_PAUSE pause
exit /b 1
