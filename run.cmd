@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B -u main.py
) else (
    python -B -u main.py
)
if errorlevel 1 echo Run failed. Check the environment setup in README.md.
pause
