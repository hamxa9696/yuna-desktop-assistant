@echo off
rem Atlas: your private assistant (built on Qwen). Starts the app window; engines start in the background.
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m atlas.ui
