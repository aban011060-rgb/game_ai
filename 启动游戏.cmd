@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
set "PYTHON=%~d0\conda_envs\game_ai\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" "%~dp0main.py" %*
if errorlevel 1 pause
