@echo off
REM Launch the Meeting Transcriber
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py %*
