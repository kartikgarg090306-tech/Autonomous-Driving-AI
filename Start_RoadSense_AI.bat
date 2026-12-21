@echo off
setlocal
cd /d "%~dp0"
title RoadSense AI - Setup and Launch
 echo.
 echo =============================================
 echo          RoadSense AI - Unified Website
 echo =============================================
 echo.
python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 and tick "Add Python to PATH".
  pause
  exit /b 1
)
echo Checking and installing required packages...
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package installation failed. Check your internet connection and Python installation.
  pause
  exit /b 1
)
echo.
echo Starting RoadSense AI in your browser...
echo Keep this window open while using the website.
python -m streamlit run dashboard\portal_app.py
if errorlevel 1 (
  echo.
  echo The website stopped because of an error. Copy the error above for support.
  pause
)
endlocal
