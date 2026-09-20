@echo off
cd /d "%~dp0"
py -3 scripts\validate_fly.py
if errorlevel 1 pause
