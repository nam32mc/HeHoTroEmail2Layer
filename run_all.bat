@echo off
cd /d "%~dp0"

echo Dang khoi dong 09_App.py...
start "App" cmd /k ".venv\Scripts\python -m streamlit run 09_App.py"

echo Dang khoi dong 10_Worker.py...
start "Worker" cmd /k ".venv\Scripts\python 10_Worker.py"
