@echo off
cd /d "%~dp0\.."
start "" uv run --no-sync python -m desktop.app %*
