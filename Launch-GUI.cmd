@echo off
setlocal
cd /d "%~dp0"
title IntelliIntent - Banking77
set "INTENT_URL=http://127.0.0.1:8777"
powershell -NoProfile -Command "try { $h = Invoke-RestMethod ($env:INTENT_URL + '/health') -TimeoutSec 2; if ($h.status -eq 'ok' -and $h.models) { exit 0 } } catch {} ; exit 1"
if not errorlevel 1 (
    start "" "%INTENT_URL%/"
    exit /b 0
)

set "INTENT_PYTHON=.venv\Scripts\python.exe"
if exist "%INTENT_PYTHON%" goto CheckDependencies
set "INTENT_PYTHON=python"
where python >nul 2>&1
if errorlevel 1 goto MissingPython
python -c "import api.app" >nul 2>&1
if not errorlevel 1 goto StartServer
echo Setting up IntelliIntent. The first run downloads Python dependencies.
python -m venv .venv
if errorlevel 1 goto Failed
set "INTENT_PYTHON=.venv\Scripts\python.exe"

:CheckDependencies
"%INTENT_PYTHON%" -c "import api.app" >nul 2>&1
if not errorlevel 1 goto StartServer
"%INTENT_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto Failed

:StartServer
echo Starting IntelliIntent at %INTENT_URL%/
echo Keep this window open while using the demo.
start "" /b powershell -NoProfile -Command "for ($i = 0; $i -lt 90; $i++) { try { $h = Invoke-RestMethod ($env:INTENT_URL + '/health') -TimeoutSec 2; if ($h.status -eq 'ok' -and $h.models) { Start-Process ($env:INTENT_URL + '/'); break } } catch {} ; Start-Sleep -Seconds 1 }"
"%INTENT_PYTHON%" -m uvicorn api.app:app --host 127.0.0.1 --port 8777
if errorlevel 1 goto Failed
exit /b 0

:MissingPython
echo Python was not found. Install 64-bit Python 3.12 and add it to PATH.
goto Failed

:Failed
echo IntelliIntent could not start. Review the message above.
pause
exit /b 1
