@echo off
setlocal
rem One-time setup. Nothing needs to be installed first, and no administrator rights are needed.
rem   1. Downloads Python 3.12 (the official "embeddable" package from python.org, about 11 MB) into the "runtime"
rem      folder next to this file, and checks it against python.org's published checksum.
rem   2. Adds pip, then downloads the packages listed in requirements.txt (GPU libraries, ffmpeg, the RTL-SDR driver
rem      library) into the same folder.
rem   3. Makes "Start ATSC 1.0 TV RTL-SDR.bat" next to this file and checks every part.
rem Nothing is installed outside this folder; delete the folder to remove everything. Safe to run again.
cd /d "%~dp0"
title ATSC 1.0 TV RTL-SDR - setup
set "RT=%~dp0runtime"
set "DL=%~dp0runtime\_download"
set "PY=%RT%\python.exe"
set "PYURL=https://www.python.org/ftp/python/3.12.10/python-3.12.10-embeddable-amd64.zip"
set "PYSHA=156c7eea90d58cd7e91a23f28a0056616b13e9f4cf4901b7b99b837b7848c6da"
set "PIPURL=https://bootstrap.pypa.io/get-pip.py"
if not exist "%DL%" mkdir "%DL%"

if exist "%PY%" goto have_python
echo [1/4] Downloading Python 3.12 from python.org ...
call :download "%PYURL%" "%DL%\python.zip"
if errorlevel 1 goto failed
powershell -NoProfile -ExecutionPolicy Bypass -Command "if ((Get-FileHash -Algorithm SHA256 -LiteralPath '%DL%\python.zip').Hash -ne '%PYSHA%') { exit 1 }"
if errorlevel 1 (
  echo The Python download does not match python.org's checksum. It was not used.
  del "%DL%\python.zip" >nul 2>&1
  goto failed
)
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%DL%\python.zip' -DestinationPath '%RT%' -Force"
if errorlevel 1 goto failed
rem Let this Python find its packages (site-packages) and the app's own modules (..\app).
(
  echo python312.zip
  echo .
  echo Lib\site-packages
  echo ..\app
  echo import site
) > "%RT%\python312._pth"
if not exist "%PY%" goto failed
:have_python

"%PY%" -m pip --version >nul 2>&1
if not errorlevel 1 goto have_pip
echo [2/4] Adding pip ...
call :download "%PIPURL%" "%DL%\get-pip.py"
if errorlevel 1 goto failed
"%PY%" "%DL%\get-pip.py" --no-warn-script-location
if errorlevel 1 goto failed
:have_pip

echo [3/4] Downloading the packages (several hundred MB: GPU libraries, ffmpeg, the RTL-SDR driver library) ...
"%PY%" -m pip install --no-warn-script-location -r "%~dp0requirements.txt"
if errorlevel 1 goto failed
"%PY%" "%~dp0app\make_launcher.py"
if errorlevel 1 goto failed
rmdir /s /q "%DL%" >nul 2>&1
echo.
echo [4/4] Checking every part (press Enter when it has finished) ...
call "%~dp0Supplemental\Check setup.bat"
echo.
echo Setup is done. Double-click "Start ATSC 1.0 TV RTL-SDR.bat".
echo (The dongle also needs its WinUSB driver, installed once with Zadig - the usual RTL-SDR setup.)
echo.
pause
exit /b 0

:download
rem %1 = address, %2 = file. Windows' own curl first, PowerShell if that is missing or fails.
curl.exe -L -f -s -S --retry 3 -o "%~2" "%~1"
if not errorlevel 1 exit /b 0
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol='Tls12'; Invoke-WebRequest -UseBasicParsing -Uri '%~1' -OutFile '%~2'"
exit /b %errorlevel%

:failed
echo.
echo Setup did not finish. The lines above say why (most often: no internet connection).
echo It is safe to run Setup.bat again.
echo.
pause
exit /b 1
