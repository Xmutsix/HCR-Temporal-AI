@echo off
rem Entry point you run after opening HCR2 on the phone.
rem Starts the agent and listens for hotkeys (F5/F6/F9/F8/F10). See README.md.
cd /d "%~dp0"
call START_HCR.bat
