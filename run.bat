@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000"
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
:fail
pause
