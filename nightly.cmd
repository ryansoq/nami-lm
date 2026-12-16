@echo off
rem Entry point for Windows Task Scheduler: one nightly nami-lm experiment.
rem Extra args pass through, e.g.  nightly.cmd --budget-min 120 --label hyp93
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
rem runs/best (exp8, 2026-12-15) was trained with the daily/ocean *.txt sentences
if not defined NAMI_DAILY set NAMI_DAILY=1
if not exist logs mkdir logs
"%~dp0.venv\Scripts\python.exe" -u nightly.py %* >> logs\nightly-summary.txt 2>&1
set RC=%ERRORLEVEL%
powershell -NoProfile -Command "Get-Content -Tail 1 -Encoding utf8 logs\nightly-summary.txt"
rem Final step: regenerate the training dashboard (dashboard.py); never changes RC
"%~dp0.venv\Scripts\python.exe" dashboard.py > logs\dashboard.log 2>&1
exit /b %RC%
