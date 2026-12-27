@echo off
setlocal
cd /d "%~dp0"
python main.py --vision-editor
if errorlevel 1 pause
