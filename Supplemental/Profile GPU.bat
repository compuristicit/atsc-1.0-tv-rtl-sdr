@echo off
rem Measures the decoder's GPU kernels with NVIDIA Nsight Compute and writes profile_results.zip in the main folder.
rem Each measured launch is kept short (the profiler slows it down a lot; Windows resets the display after ~2 s).
rem Lives in the Supplemental folder: everything it uses is one level up, in the main folder.
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
cd /d "%ROOT%"
net session >nul 2>&1
if errorlevel 1 (
  echo This needs administrator rights ^(GPU performance counters^).
  echo Right-click "Profile GPU.bat" and choose "Run as administrator".
  pause
  exit /b 1
)
set "NCU="
for /d %%D in ("%ProgramFiles%\NVIDIA Corporation\Nsight Compute*") do (
  if exist "%%D\ncu.bat" set "NCU=%%D\ncu.bat"
  if exist "%%D\ncu.exe" set "NCU=%%D\ncu.exe"
)
if not defined NCU (
  echo Nsight Compute was not found under "%ProgramFiles%\NVIDIA Corporation\".
  pause
  exit /b 1
)
echo Using "%NCU%"
set "PY=%ROOT%\runtime\Scripts\python.exe"
if exist "%ROOT%\runtime\python.exe" set "PY=%ROOT%\runtime\python.exe"
set "OUT=%ROOT%\profile_results"
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"

echo.
echo [1/2] Search kernel: two short launches with the field pool full...
set ATSC_LAUNCH_MS=8
set ATSC_MAX_LAUNCHES=44
set ATSC_SUB=4
set ATSC_CH_B=8192
call "%NCU%" --target-processes all -k regex:k_beamU64 --launch-skip 40 --launch-count 2 --set full --import-source yes -f -o "%OUT%\search" "%PY%" "%ROOT%\app\profile_gpu.py"
call :export search

echo.
echo [2/2] Factorization kernel: one short launch...
set ATSC_LAUNCH_MS=8
set ATSC_MAX_LAUNCHES=1
set ATSC_SUB=1
set ATSC_CH_B=1024
call "%NCU%" --target-processes all -k regex:k_chol --launch-skip 6 --launch-count 1 --set full --import-source yes -f -o "%OUT%\factor" "%PY%" "%ROOT%\app\profile_gpu.py"
call :export factor

echo.
powershell -NoProfile -Command "Compress-Archive -Force -Path '%OUT%\*.txt','%OUT%\*.csv' -DestinationPath '%ROOT%\profile_results.zip'"
echo Done. The results are in profile_results.zip, in the main folder.
pause
exit /b 0

:export
set "REP=%OUT%\%1.ncu-repz"
if not exist "%REP%" set "REP=%OUT%\%1.ncu-rep"
if not exist "%REP%" (
  echo No report for %1 > "%OUT%\%1_details.txt"
  exit /b 0
)
call "%NCU%" --import "%REP%" --page details --print-details all > "%OUT%\%1_details.txt" 2>&1
call "%NCU%" --import "%REP%" --page source --print-source sass --csv > "%OUT%\%1_source.csv" 2>&1
call "%NCU%" --import "%REP%" --page raw --csv > "%OUT%\%1_raw.csv" 2>&1
exit /b 0
