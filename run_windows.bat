@echo off
cd /d "%~dp0"
echo Looking for Python...
set PY=
py -3 --version >nul 2>&1 && set PY=py -3
if "%PY%"=="" (python --version >nul 2>&1 && set PY=python)
if "%PY%"=="" (
  echo.
  echo ERROR: Python was not found. Reinstall from python.org and tick "Add Python to PATH".
  pause
  exit /b 1
)
echo Using: %PY%
%PY% --version
echo.
echo Installing libraries (first time takes a few minutes)...
%PY% -m pip install --upgrade pip
%PY% -m pip install streamlit plotly pandas numpy requests
if errorlevel 1 (
  echo.
  echo ERROR: library install failed. Copy the red text above and send it to Claude.
  pause
  exit /b 1
)
echo.
echo Starting dashboard. Your browser should open. Leave this window open.
%PY% -m streamlit run dashboard.py --theme.base dark --theme.backgroundColor "#000000" --theme.secondaryBackgroundColor "#0b0b0b" --theme.primaryColor "#00d4aa" --theme.textColor "#e6e6e6"
echo.
echo Dashboard stopped or failed. Copy any error text above and send it to Claude.
pause
