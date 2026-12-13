@echo off
rem Unattended launcher for a scheduled Quicken price import.
rem
rem Distinct from quicken_prices.bat on purpose: that one is the interactive
rem launcher and pauses on any error so a human sees it. A scheduled task that
rem pauses does not fail, it HANGS - measured 2026-12-10T18:07Z: the task ran,
rem the import errored, "Press Enter to exit" sat on stdin in session 0, the
rem 30-minute execution limit had to stop it (0x41303), and two python.exe
rem processes survived the stop because the batch was still waiting on them.
rem Every failure is written to the log and returned as an exit code instead.
rem
rem --refuse-if-running: never drive a Quicken window the user has open.
rem --no-elevate: no UAC prompt, because nobody is there to answer it.
rem --no-pause: never call input(). `<NUL` alone does not do it: NUL is a
rem character device, so Python's stdin.isatty() still says True and the app
rem printed "Press Enter to exit..." into the log on every unattended run
rem (measured). That only survived because NUL reads as end-of-file; a console
rem with nobody typing would have hung the task, which is the outage above.
rem
rem DelayedExpansion is load-bearing, not style: a `start /wait /b` whose stdout
rem is redirected into the log leaves %ERRORLEVEL% unset at parse time, so the
rem log line read "exited with code" with nothing after it. Measured with a
rem stand-in command: %ERRORLEVEL% expanded blank, !ERRORLEVEL! expanded to the
rem real code. Any future edit that drops it brings the blank back.

setlocal EnableDelayedExpansion

set "PROJECT_DIR=%~dp0"
set "VENV_PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"
set "LOG=%PROJECT_DIR%run-unattended.log"

if not exist "%VENV_PYTHON%" (
    echo [%DATE% %TIME%] ERROR: venv python missing: %VENV_PYTHON%>>"%LOG%"
    exit /b 1
)

pushd "%PROJECT_DIR%" || (
    echo [%DATE% %TIME%] ERROR: cannot enter %PROJECT_DIR%>>"%LOG%"
    exit /b 1
)

start "" /wait /b "%VENV_PYTHON%" "quicken_prices.py" --refuse-if-running --no-elevate --no-pause <NUL >>"%LOG%" 2>&1
set "EXIT_CODE=!ERRORLEVEL!"

popd

echo [%DATE% %TIME%] QuickenPrices unattended run exited with code !EXIT_CODE!>>"%LOG%"
exit /b !EXIT_CODE!
