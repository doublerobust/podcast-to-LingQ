@echo on

:: 1. Change directory to your exact project folder
cd /d "%~dp0"

:: 2. Run the script using the Python executable INSIDE your virtual environment
".venv\Scripts\python.exe" main.py

