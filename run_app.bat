@echo off
REM double-click to open the Keystone trading bot app
cd /d "%~dp0"
venv\Scripts\python.exe trading_bot_app.py
if errorlevel 1 pause
