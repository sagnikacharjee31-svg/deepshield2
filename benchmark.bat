@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run run.bat once first to create the environment. & pause & exit /b 1)
echo Report only (nothing is changed). To apply the result, run:  benchmark.bat --save
.venv\Scripts\python -m tools.benchmark dataset --videos dataset_videos %*
pause
