@echo off
setlocal
rem Finds the tuner IF gain step with the best signal for the channel watched last.
rem Writes gain_results.txt in the main folder. Close the ATSC 1.0 TV RTL-SDR app first: the dongle can only be used by one program at a time.
rem Lives in the Supplemental folder: everything it uses is one level up, in the main folder.
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"
set "RT=%ROOT%\runtime"
set "PY=%RT%\Scripts\python.exe"
if exist "%RT%\python.exe" set "PY=%RT%\python.exe"
if exist "%PY%" goto run
echo The "runtime" folder is missing. Run Setup.bat in the main folder first.
pause
exit /b 1
:run
set "PATH=%RT%;%RT%\Library\bin;%RT%\Scripts;%RT%\Lib\site-packages\nvidia\cu13\bin\x86_64;%RT%\Lib\site-packages\nvidia\cu13\bin;%PATH%"
set CUDA_PATH=
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1
title ATSC 1.0 TV RTL-SDR - IF gain steps
"%PY%" "%ROOT%\app\tune_gain.py" %*
echo.
pause
