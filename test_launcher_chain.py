"""The launcher chain that starts this application from the Start menu.

The two launchers are tracked files, so their checks run on every box. The
Start-menu shortcut and the wrapper it calls live outside the checkout and are
set up per box, so those checks run only where that registration exists, and the
wrapper is compared against text rendered from *this* checkout: each box's
wrapper names its own checkout path, and a pasted path from another box would be
silently wrong here instead of failing.
"""

import os
import subprocess
import unittest
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent
LEGACY_LAUNCHER = CHECKOUT / "quickenprice.bat"
CURRENT_LAUNCHER = CHECKOUT / "quicken_prices.bat"

# The all-users Start menu, from the environment rather than a literal: the
# shortcut is this box's registration, not repository state.
START_MENU = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / (
    "Microsoft/Windows/Start Menu/Programs"
)
SHORTCUT = START_MENU / "Update Prices.lnk"

WRAPPER_TEMPLATE = """\
@echo off
call "{launcher}"
exit /b %ERRORLEVEL%"""

LAUNCHER_CONTENT = """\
@echo off
setlocal

set "PROJECT_DIR=%~dp0"
set "VENV_PYTHON=%PROJECT_DIR%.venv\\Scripts\\python.exe"

if not exist "%PROJECT_DIR%quicken_prices.py" (
    echo [ERROR] Could not find quicken_prices.py at:
    echo         %PROJECT_DIR%
    pause
    exit /b 1
)

if not exist "%VENV_PYTHON%" (
    echo [ERROR] Project virtual environment is missing:
    echo         %VENV_PYTHON%
    echo Create it with: py -3.14 -m venv .venv
    pause
    exit /b 1
)

pushd "%PROJECT_DIR%" || (
    echo [ERROR] Failed to switch to project directory:
    echo         %PROJECT_DIR%
    pause
    exit /b 1
)

"%VENV_PYTHON%" "quicken_prices.py"
set "EXIT_CODE=%ERRORLEVEL%"

popd

if not "%EXIT_CODE%"=="0" (
    echo [ERROR] QuickenPrices exited with code %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%"""


def normalise(text: str) -> str:
    """Compare content rather than line endings, since Windows writes CRLF."""
    return text.replace("\r\n", "\n").strip()


def read_script(path: Path) -> str:
    return normalise(path.read_text(encoding="utf-8"))


def expected_wrapper(checkout: Path) -> str:
    """The wrapper text this checkout's own launcher requires."""
    return normalise(
        WRAPPER_TEMPLATE.format(launcher=checkout / LEGACY_LAUNCHER.name)
    )


def shortcut_target(path: Path) -> str:
    """Ask the shell for the target Explorer would actually use."""
    completed = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            (
                "$shell = New-Object -ComObject WScript.Shell; "
                f"$shell.CreateShortcut('{path}').TargetPath"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


class LauncherScriptTests(unittest.TestCase):
    """The tracked launchers, which are the same on every box."""

    def test_the_legacy_launcher_runs_the_project_interpreter(self):
        # The wrapper outside the checkout still calls this name, so the file
        # the audit renamed has to keep existing under it.
        self.assertTrue(LEGACY_LAUNCHER.is_file(), f"launcher missing: {LEGACY_LAUNCHER}")
        self.assertEqual(read_script(LEGACY_LAUNCHER), normalise(LAUNCHER_CONTENT))

    def test_both_launcher_names_hold_the_same_script(self):
        self.assertEqual(read_script(LEGACY_LAUNCHER), read_script(CURRENT_LAUNCHER))


@unittest.skipUnless(
    SHORTCUT.is_file(),
    f"no Start-menu shortcut on this box: {SHORTCUT}",
)
class LauncherChainTests(unittest.TestCase):
    """This box's Start-menu registration, skipped where none is set up."""

    def test_the_start_menu_shortcut_points_at_an_existing_wrapper(self):
        target = Path(shortcut_target(SHORTCUT))
        # The wrapper's own name and directory are chosen per box, so it is
        # discovered from the shortcut rather than pinned to one box's layout.
        self.assertTrue(target.is_file(), f"shortcut target missing: {target}")

    def test_the_wrapper_calls_this_checkout_s_launcher(self):
        wrapper = Path(shortcut_target(SHORTCUT))
        self.assertEqual(read_script(wrapper), expected_wrapper(CHECKOUT))
