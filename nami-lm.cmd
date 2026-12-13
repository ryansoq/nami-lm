@echo off
rem nami-lm terminal agent: REPL with no args, one-shot with -p "<text>".
setlocal
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
"%~dp0.venv\Scripts\python.exe" -u "%~dp0chat.py" %*
exit /b %ERRORLEVEL%
