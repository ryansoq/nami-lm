@echo off
rem Entry point for Windows Task Scheduler: one nightly nami-lm experiment.
rem Extra args pass through, e.g.  nightly.cmd --budget-min 120 --label hyp93
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
rem runs/best (exp8, 2026-12-15) was trained with the daily/ocean *.txt sentences
if not defined NAMI_DAILY set NAMI_DAILY=1
rem 2026-12-16 teacher A/B (3 seeds): teacher-qa-2026-12-16.jsonl lifts exam v2 +14.7
rem (unknown +13, everyday/reason +4) and fluency +14 with v1/held-out/stable/strict flat
if not defined NAMI_TEACHER set NAMI_TEACHER=1
rem 2026-12-17 (E7, Ryan OK): fine-tune every night from the fixed kids stage-1
rem checkpoint (E7 two-stage: exam v2 +20, fluency +10 over from-scratch, 3 seeds).
rem nightly.py: --stage1 none trains from scratch again.
if not defined NAMI_STAGE1 set NAMI_STAGE1=runs\stage1
rem 2026-12-19 (Ryan OK): train with the numpy-grad-compiler GPU step from the
rem pinned checkout D:\ngc-train (compiler main 6157dd2, numpy-grad 03debed in
rem .deps); falls back to train.py on failure. NAMI_TRAINER=numpy = old path.
if not defined NAMI_TRAINER set NAMI_TRAINER=compiler
if not defined NAMI_NGC set NAMI_NGC=D:\ngc-train
if not exist logs mkdir logs
"%~dp0.venv\Scripts\python.exe" -u nightly.py %* >> logs\nightly-summary.txt 2>&1
set RC=%ERRORLEVEL%
powershell -NoProfile -Command "Get-Content -Tail 1 -Encoding utf8 logs\nightly-summary.txt"
rem Final step: regenerate the training dashboard (dashboard.py); never changes RC
"%~dp0.venv\Scripts\python.exe" dashboard.py > logs\dashboard.log 2>&1
exit /b %RC%
