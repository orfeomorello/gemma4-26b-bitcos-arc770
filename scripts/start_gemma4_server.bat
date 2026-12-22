@echo off
rem SPDX-License-Identifier: Apache-2.0
rem Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
rem
rem Simple launcher for the OpenAI-compatible server (default port 1234).
rem Runtime data folder: %GEMMA4_DATA_DIR% if set, otherwise <repo>\runtime.
rem Python: %GEMMA4_PYTHON% if set, otherwise <data>\venv\Scripts\python.exe.
setlocal
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
if not defined GEMMA4_DATA_DIR set "GEMMA4_DATA_DIR=%REPO_ROOT%\runtime"
set "DATA_DIR=%GEMMA4_DATA_DIR%"
for %%I in ("%DATA_DIR%") do set "DATA_DIR=%%~fI"

if defined GEMMA4_PYTHON (
  set "PY=%GEMMA4_PYTHON%"
) else if exist "%DATA_DIR%\venv\Scripts\python.exe" (
  set "PY=%DATA_DIR%\venv\Scripts\python.exe"
) else (
  set "PY=python"
)
set ZE_COMMAND_QUEUE_SYNCHRONIZATION_TYPE=POLLING
set NEOReadDebugKeys=1
set OverrideGpuAddressSpace=48
set PYTHONNOUSERSITE=1
set PYTHONIOENCODING=utf-8

set "SERVER=%REPO_ROOT%\server\gemma4_server.py"
set "MODEL=%DATA_DIR%\model\gemma4_26b_mixed_ternary.xml"
set "TOK=%DATA_DIR%\tokenizer.json"
set "OPS=%DATA_DIR%\ops"
set "CACHE=%DATA_DIR%\cache"

if not exist "%SERVER%" (
  echo Server script not found: %SERVER%
  exit /b 1
)
if not exist "%MODEL%" (
  echo Model not found: %MODEL%
  echo Run scripts\gemma4.ps1 -Action setup first.
  exit /b 1
)

set "THINK=on"
set "THINK_CHOICE="
set /p "THINK_CHOICE=Enable thinking? [Y/n] (Enter = yes): "
if /i "%THINK_CHOICE%"=="n" set "THINK=off"
if /i "%THINK_CHOICE%"=="no" set "THINK=off"
if /i "%THINK_CHOICE%"=="off" set "THINK=off"
if /i "%THINK_CHOICE%"=="false" set "THINK=off"
if /i "%THINK_CHOICE%"=="0" set "THINK=off"

echo Starting Gemma 4 26B-A4B BITCOS Mixed-Ternary + v1.1 Vision + Hybrid PLD/MTP on http://127.0.0.1:1234 ...
pushd "%DATA_DIR%"
"%PY%" -u "%SERVER%" ^
  --model "%MODEL%" ^
  --tokenizer "%TOK%" ^
  --ops "%OPS%" ^
  --cache "%CACHE%" ^
  --device GPU.0 ^
  --vision-device GPU.1 ^
  --vision-tokens 280 ^
  --video-tokens 70 ^
  --port 1234 ^
  --ctx 0 ^
  --prefill-chunk 128 ^
  --mtp auto ^
  --mtp-k 3 ^
  --pld auto ^
  --pld-k 5 ^
  --pld-ngram 5 ^
  --pld-min-ngram 5 ^
  --think %THINK% ^
  --log %*
set "RC=%ERRORLEVEL%"
popd
if "%RC%"=="0" goto :done
if "%RC%"=="-1073741510" goto :done
if "%RC%"=="3221225786" goto :done
if "%RC%"=="3225786" goto :done
echo.
echo Server exited with error (code %RC%). See the output above and the logs in "%DATA_DIR%\logs".
pause
:done
endlocal & exit /b %RC%
