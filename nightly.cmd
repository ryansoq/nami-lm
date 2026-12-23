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
rem 2026-12-17 (E7, Ryan OK): fine-tune every night from a fixed kids stage-1
rem checkpoint (E7 two-stage: exam v2 +20, fluency +10 over from-scratch, 3 seeds).
rem nightly.py: --stage1 none trains from scratch again.
rem 2026-12-19 (Ryan OK): train with the numpy-grad-compiler GPU step from a
rem pinned checkout; falls back to train.py on failure. NAMI_TRAINER=numpy = old path.
if not defined NAMI_TRAINER set NAMI_TRAINER=compiler
rem 2026-12-23 (item 38, Ryan OK): the 5.5 M "big brain" (d320/ff640/L4), QA 30 ep /
rem cosine 15, from D:\nami-lm-5p5m\stage1 with the patched checkout D:\nami-lm-5p5m\ngc.
rem NAMI_SIZE picks stage-1 + checkout + epochs + cosine together (nightly.py SIZES);
rem do not set NAMI_STAGE1 / NAMI_NGC / NAMI_TRAIN_EPOCHS here, they override it.
rem Back to the 1.3 M recipe (runs\stage1, D:\ngc-train, QA 65 / cosine 30):
rem set NAMI_SIZE=1p3m before calling this, or pass --size 1p3m.
if not defined NAMI_SIZE set NAMI_SIZE=5p5m
if not exist logs mkdir logs
"%~dp0.venv\Scripts\python.exe" -u nightly.py %* >> logs\nightly-summary.txt 2>&1
set RC=%ERRORLEVEL%
powershell -NoProfile -Command "Get-Content -Tail 1 -Encoding utf8 logs\nightly-summary.txt"
rem Final step: regenerate the training dashboard (dashboard.py); never changes RC
"%~dp0.venv\Scripts\python.exe" dashboard.py > logs\dashboard.log 2>&1
exit /b %RC%
