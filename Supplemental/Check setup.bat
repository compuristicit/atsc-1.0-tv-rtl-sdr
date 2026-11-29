@echo off
setlocal
rem Tests every part and, on the GPU, decodes one stored field of real signal and measures the decoder speed.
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
title ATSC 1.0 TV RTL-SDR - setup check
"%PY%" "%ROOT%\app\selfcheck.py"
