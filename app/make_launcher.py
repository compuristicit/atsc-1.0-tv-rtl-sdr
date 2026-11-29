"""Writes "Start ATSC 1.0 TV RTL-SDR.bat" in the main folder. Setup.bat runs this once the packages are installed."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "Start ATSC 1.0 TV RTL-SDR.bat"

LINES = [
    "@echo off",
    "setlocal",
    "rem Starts ATSC 1.0 TV RTL-SDR. The browser opens http://127.0.0.1:8765 . Close this window to quit.",
    "rem Made by Setup.bat. If it goes missing, run Setup.bat again.",
    'cd /d "%~dp0"',
    'set "RT=%~dp0runtime"',
    'set "PY=%RT%\\Scripts\\python.exe"',
    'if exist "%RT%\\python.exe" set "PY=%RT%\\python.exe"',
    'if exist "%PY%" goto run',
    'echo The "runtime" folder is missing. Double-click Setup.bat first.',
    "pause",
    "exit /b 1",
    ":run",
    'set "PATH=%RT%;%RT%\\Library\\bin;%RT%\\Scripts;%RT%\\Lib\\site-packages\\nvidia\\cu13\\bin\\x86_64;%RT%\\Lib\\site-packages\\nvidia\\cu13\\bin;%PATH%"',
    "set CUDA_PATH=",
    "set PYTHONHOME=",
    "set PYTHONPATH=",
    "set PYTHONNOUSERSITE=1",
    "set CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1",
    "title ATSC 1.0 TV RTL-SDR - close this window to quit",
    '"%PY%" "%~dp0app\\atsc_tv_app.py" %*',
    "if errorlevel 1 pause",
]


def main():
    path = os.path.join(ROOT, NAME)
    with open(path, "w", newline="\r\n", encoding="ascii") as f:
        f.write("\n".join(LINES) + "\n")
    print(f'Made "{NAME}" in {ROOT}')


if __name__ == "__main__":
    main()
