"""Windows-only Quicken discovery and GUI automation."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
import sys
import time
import traceback
import winreg
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyautogui
import pygetwindow as gw

from common import format_path
from settings import AppSettings

QUICKEN_SESSION_STARTED = False
QUICKEN_MAIN_WINDOW_TITLE = "Quicken XG 2004"
QUICKEN_PRODUCT_NAME = QUICKEN_MAIN_WINDOW_TITLE
QUICKEN_PORTFOLIO_VIEW = "Investing Centre"
QUICKEN_IMPORT_DIALOG_TITLE = "Import Price Data"
# Menu command ids, read from the live menu with GetMenuItemID (not guessed).
# 7011 is File > Import > QIF File in the menu, but with the Investing Centre view
# active the same id dispatches to Import Prices instead. See open_import_dialog.
QUICKEN_IMPORT_PRICES_COMMAND_ID = 7011
# Investing > Portfolio, whose accelerator is Ctrl+U (menu text "&Portfolio\tCtrl+U").
QUICKEN_PORTFOLIO_COMMAND_ID = 7256
WM_COMMAND = 0x0111
WM_SETTEXT = 0x000C
WM_GETTEXT = 0x000D
WM_GETTEXTLENGTH = 0x000E
EM_SETSEL = 0x00B1
DIALOG_PATH_FIELD_ID = 103
DIALOG_OK_BUTTON_ID = 32767
# A message box's OK is IDOK (1), not the dialog template's custom button id.
IDOK_COMMAND_ID = 1
DIALOG_MESSAGE_FIELD_ID = 100
QUICKEN_IMPORT_SUCCESS_TEXT = "Successfully imported"

# The count in "Successfully imported 1080 price(s)." is a canary: it is stable
# across healthy runs, so a sudden drop means a ticker or FX pair stopped
# resolving. Kept at module scope because the import reports it from inside a
# window poll, one frame below the caller that records it.
_IMPORT_COUNT_PATTERN = re.compile(r"imported\s+(\d+)\s+price", re.IGNORECASE)
_last_import_count: int | None = None


def last_import_count() -> int | None:
    """Return the price count Quicken reported in the most recent import."""
    return _last_import_count


@dataclass
class QuickenSession:
    """Own only a Quicken process started by this application."""

    process: subprocess.Popen | None = None

    def close(self) -> bool:
        if self.process is None:
            logging.info("Leaving existing Quicken session open.")
            return True

        process = self.process
        self.process = None
        if process.poll() is not None:
            logging.info("Quicken process already exited.")
            return True

        try:
            logging.info("Closing Quicken process started by this application...")
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logging.warning("Quicken did not close; terminating its process.")
                process.kill()
                process.wait()
            logging.info("Quicken closed successfully.")
            return True
        except OSError:
            logging.exception("Failed to close Quicken process.")
            raise


def validate_quicken_path() -> str | None:
    """
    Validate and locate the Quicken executable.
    """

    return find_quicken_via_registry() or locate_quicken_in_standard_paths()

def find_quicken_via_registry() -> str | None:
    """
    Locate Quicken executable path via Windows Registry.
    """
    registry_keys = [
        r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\qw.exe",
        r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\{366CC735-543D-42CB-9C03-D7512314DE52}",
    ]
    for key_path in registry_keys:
        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, key_path, 0, winreg.KEY_READ
            ) as key:
                if "App Paths" in key_path:
                    # Explicitly handle `None` as a valid argument
                    quicken_path, _ = winreg.QueryValueEx(
                        key, ""
                    )  # Use empty string for the default value
                else:
                    install_location, _ = winreg.QueryValueEx(key, "InstallLocation")
                    quicken_path = os.path.join(install_location, "qw.exe")
                if os.path.isfile(quicken_path):
                    return quicken_path
        except (FileNotFoundError, OSError, winreg.error):
            continue
    return None

def locate_quicken_in_standard_paths() -> str | None:
    """
    Locate Quicken executable in standard installation directories.
    """

    standard_paths = [
        r"C:\Program Files\Quicken\qw.exe",
        r"C:\Program Files (x86)\Quicken\qw.exe",
        r"C:\Quicken\qw.exe",
    ]
    for path in standard_paths:
        if os.path.isfile(path):
            logging.info(f"Quicken executable found at: {path}")
            return path
    return None

def project_python() -> Path:
    """Return the only supported application interpreter for this checkout."""
    return Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"

def ensure_project_python() -> None:
    interpreter = project_python()
    if not interpreter.is_file():
        raise FileNotFoundError(
            f"Project virtual environment not found: {interpreter}. "
            "Create it with 'py -3.14 -m venv .venv'."
        )
    if Path(sys.executable).resolve() != interpreter.resolve():
        raise RuntimeError(
            f"Run QuickenPrices with the project interpreter: {interpreter}"
        )

def run_as_admin() -> bool:
    """
    Re-runs the script with administrative privileges if not already elevated.

    Returns:
        bool: True when a new elevated process was launched and the current
        process should stop after notifying the user.
    """
    elevated = is_elevated()
    logging.info(
        f"Current elevation status: {'Elevated' if elevated else 'Not elevated'}"
    )

    if not elevated:
        # Re-run the script as admin
        try:
            script_path = str(Path(sys.argv[0]).resolve())
            interpreter = project_python()
            if not interpreter.is_file():
                raise FileNotFoundError(
                    f"Project virtual environment not found: {interpreter}"
                )
            logging.info("Attempting to re-run with administrative privileges...")
            # Forward this process's own arguments. Re-launching with only the
            # script path dropped --refuse-if-running, so the elevated copy ran
            # without the guard and could drive a Quicken window the caller had
            # asked it to leave alone.
            arguments = subprocess.list2cmdline(sys.argv[1:])
            parameters = f'"{script_path}"' + (f" {arguments}" if arguments else "")
            return_code = ctypes.windll.shell32.ShellExecuteW(
                None,
                "runas",
                str(interpreter),
                parameters,
                str(Path(script_path).parent),
                1,
            )
            if return_code > 32:
                logging.info("Successfully launched elevated process in a new window.")
                return True
            else:
                # See ShellExecuteW documentation for error codes
                logging.error(
                    f"Failed to elevate privileges. ShellExecuteW returned code: {return_code}"
                )
                logging.error(
                    "Script will continue without elevation, but Quicken automation may fail."
                )
                # Do not exit here, allow the script to continue without elevation
        except Exception as e:
            logging.error(f"An error occurred while trying to elevate privileges: {e}")
    else:
        logging.info("Script is running with administrative privileges.")

    return False

def is_elevated():
    """
    Checks if the script is running with administrative privileges.
    """

    return bool(ctypes.windll.shell32.IsUserAnAdmin())

def read_control_text(parent_hwnd: int, control_id: int) -> str:
    """Read a child control's text from another process.

    Uses ``WM_GETTEXT``, not ``GetWindowTextW``: the latter returns an empty
    string for a control owned by a different process (measured: 0 chars where
    ``WM_GETTEXT`` read the full text).
    """
    try:
        u32 = ctypes.windll.user32
        child = u32.GetDlgItem(parent_hwnd, control_id)
        if not child:
            return ""
        length = u32.SendMessageW(child, WM_GETTEXTLENGTH, 0, 0)
        buf = ctypes.create_unicode_buffer(max(length + 1, 2))
        u32.SendMessageW(child, WM_GETTEXT, length + 1, buf)
        return buf.value
    except Exception as e:
        logging.debug(f"Could not read control {control_id}: {e}")
        return ""

def set_dialog_path(dialog_hwnd: int, filename: str) -> bool:
    """Set the import dialog's path field and verify the value took.

    ``SetDlgItemTextW`` sets the control's text but not the edit control's
    internal selection, so ``WM_SETTEXT`` plus a select-all is sent to the edit
    control itself (measured to work on this build). The read-back is the point:
    it reports whether the dialog now holds the path, instead of assuming that a
    successful PostMessage means the field was filled.

    The read-back must use ``WM_GETTEXT``, not ``GetWindowTextW``. Quicken's edit
    control lives in another process, and ``GetWindowTextW`` cannot read a
    foreign process's control text: measured here it returned **0 characters**
    for a field that ``WM_GETTEXT`` read back in full (49 chars, exact match).
    Verifying with the wrong call reported a failed fill that had in fact
    succeeded, and silently sent the import down the typing fallback.
    """
    try:
        u32 = ctypes.windll.user32
        field_hwnd = u32.GetDlgItem(dialog_hwnd, DIALOG_PATH_FIELD_ID)
        if not field_hwnd:
            logging.debug("Dialog %s has no control %s.", dialog_hwnd, DIALOG_PATH_FIELD_ID)
            return False
        u32.SendMessageW(field_hwnd, WM_SETTEXT, 0, ctypes.c_wchar_p(filename))
        u32.SendMessageW(field_hwnd, EM_SETSEL, 0, -1)
        length = u32.SendMessageW(field_hwnd, WM_GETTEXTLENGTH, 0, 0)
        readback = ctypes.create_unicode_buffer(max(length + 1, 2))
        u32.SendMessageW(field_hwnd, WM_GETTEXT, length + 1, readback)
        if readback.value != filename:
            logging.debug("Path read-back %r != %r", readback.value, filename)
            return False
        return True
    except Exception as e:
        logging.debug(f"Could not set the dialog path: {e}")
        return False

def import_data_file(config: AppSettings) -> bool:

    try:
        output_file_name = config.paths.data_file
        base_path = config.paths.base
        filename = str(Path(base_path) / output_file_name)

        if not activate_window_by_title(QUICKEN_IMPORT_DIALOG_TITLE, timeout=5):
            logging.error("Import Price Data dialog is not available for file entry.")
            return False

        # Fill the path field directly, then read it back.
        dialog_windows = gw.getWindowsWithTitle(QUICKEN_IMPORT_DIALOG_TITLE)
        if not dialog_windows:
            logging.error("Import Price Data dialog vanished before the path could be set.")
            return False
        dialog_hwnd = window_handle(dialog_windows[0])

        if not set_dialog_path(dialog_hwnd, filename):
            logging.warning(
                "Could not set the path field directly; typing it instead."
            )
            pyautogui.typewrite(filename, interval=0.01)
            time.sleep(0.5)

        # Submit with the dialog's own OK id rather than a bare Enter keystroke,
        # falling back to the key if the post is refused.
        if not ctypes.windll.user32.PostMessageW(
            dialog_hwnd, WM_COMMAND, DIALOG_OK_BUTTON_ID, 0
        ):
            logging.warning("Could not post the dialog's OK command; pressing Enter.")
            pyautogui.press("enter")

        # Wait to get to the price import success dialogue. Its own OK button is
        # dismissed by command id like the import dialog, so the sequence does
        # not depend on which window happens to hold focus; Enter is only the
        # fallback when no dialog is present to receive the command.
        start_time = time.time()
        while time.time() - start_time < 120:
            # The result box is titled "Quicken 2004", which is also the title of
            # the "This field may not be left blank." error box, so the title
            # alone proves nothing. Read the message and require the success
            # wording (measured: "Successfully imported 1080 price(s).").
            for candidate in gw.getWindowsWithTitle("Quicken 2004"):
                message = read_control_text(
                    window_handle(candidate), DIALOG_MESSAGE_FIELD_ID
                )
                if not message:
                    continue
                if QUICKEN_IMPORT_SUCCESS_TEXT not in message:
                    logging.error(f"Quicken reported an unexpected result: {message!r}")
                    return False
                logging.info(f"Quicken reported: {message}")
                global _last_import_count
                match = _IMPORT_COUNT_PATTERN.search(message)
                if match:
                    _last_import_count = int(match.group(1))
                time.sleep(0.5)
                if not ctypes.windll.user32.PostMessageW(
                    window_handle(candidate), WM_COMMAND, IDOK_COMMAND_ID, 0
                ):
                    pyautogui.press("enter")
                logging.info(
                    f"Successfully imported {format_path(filename)} at "
                    f"{pd.Timestamp.now().strftime('%d/%m/%Y %H:%M')}"
                )
                time.sleep(0.5)
                return True
            time.sleep(0.5)

        logging.error("Timed out waiting for the Quicken import confirmation window.")
        return False

    except Exception as e:
        logging.error(f"Failed to import data file: {e} ({type(e).__name__})")
        raise

def open_import_dialog(config: AppSettings):
    """Open File > Import > Import Prices on the running Quicken.

    Driving the menu with ``alt+f, i, i`` keystrokes did not open the dialog on
    this build. Posting ``WM_COMMAND`` with command id 7011 opens "Import Price
    Data" directly, with no focus dependency.

    Measured trap: the menu is byte-identical in both views - File > Import is
    ``[(7011, 'QIF File'), (7034, 'Web Connect File')]`` from Home *and* from
    Investing Centre - yet 7011 opens **QIF Import** from Home and **Import
    Price Data** from Investing Centre. So the id is not a fixed synonym for the
    dialog; the active view decides the dispatch. The caller must therefore
    reach Investing Centre first, and this function only checks that some
    dialog appeared, never that it is the right one.
    """
    try:
        if not activate_window_by_title(QUICKEN_MAIN_WINDOW_TITLE, timeout=5):
            logging.error("Quicken main window is not available for opening import dialog.")
            return False

        main_window = gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE)[0]
        ctypes.windll.user32.PostMessageW(
            window_handle(main_window), WM_COMMAND, QUICKEN_IMPORT_PRICES_COMMAND_ID, 0
        )

        # Wait to get to the price import dialogue box
        start_time = time.time()
        while time.time() - start_time < 10:
            if gw.getWindowsWithTitle(QUICKEN_IMPORT_DIALOG_TITLE):
                time.sleep(0.5)
                return True
            time.sleep(0.5)

        logging.error("Timed out waiting for the Import Price Data dialog.")
        return False
    except Exception as e:
        logging.error(f"Failed to open price import dialogue box: {e}")
        logging.debug("Full traceback:\n%s", traceback.format_exc())
        return False

def navigate_to_portfolio(config: AppSettings):

    try:
        if not activate_window_by_title(QUICKEN_MAIN_WINDOW_TITLE, timeout=5):
            logging.error("Quicken window is not active for portfolio navigation.")
            return False

        # Post the Portfolio command (menu id 7256, Ctrl+U's own accelerator)
        # rather than synthesising the keypress: a keystroke lands wherever
        # focus happens to be, which is the failure this replaces. Measured on
        # this build: no keystrokes needed to reach [Investing Centre].
        main_window = gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE)[0]
        ctypes.windll.user32.PostMessageW(
            window_handle(main_window), WM_COMMAND, QUICKEN_PORTFOLIO_COMMAND_ID, 0
        )

        # Wait to get to the investing portfolio page
        portfolio_title = portfolio_window_title(config)
        start_time = time.time()
        while time.time() - start_time < 30:
            if activate_window_by_title(portfolio_title, timeout=0.5):
                time.sleep(0.5)
                return True
            time.sleep(0.5)

        logging.error("Could not get to portfolio page within the expected time.")
        return False

    except Exception as e:
        logging.error(f"Failed to navigate to portfolio: {e}")
        logging.debug("Full traceback:\n%s", traceback.format_exc())
        return False

def open_quicken(config: AppSettings, session: QuickenSession) -> bool:
    """Open the configured data file and record ownership of a launched process.

    Quicken remembers the data file it opened last, so the configured file is
    passed on the command line. A Quicken that is already running is reused only
    when its window title names the same file: importing into whichever file
    happens to be open would write prices into a different portfolio.
    """
    quicken_path = config.paths.quicken
    data_file = config.paths.quicken_data_file
    try:
        if not quicken_path or not Path(quicken_path).is_file():
            logging.error(f"Quicken executable not found: {quicken_path}")
            return False

        if not data_file or not Path(data_file).is_file():
            logging.error(
                "Quicken data file is not configured or was not found: "
                f"{data_file or '<unset>'}. Set paths.quicken_data_file in "
                "configuration.yaml; refusing to import into an unknown file."
            )
            return False

        running = quicken_windows_for_data_file(data_file)
        if running:
            activate_window(running[0])
            logging.info(f"Quicken is already open with {format_path(data_file)}.")
            return True

        other_windows = gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE)
        if other_windows:
            logging.error(
                "Quicken is already open with a different data file: "
                f"{getattr(other_windows[0], 'title', '')!r}. Close it and run "
                f"again so {format_path(data_file)} can be opened."
            )
            return False

        logging.info(f"Launching Quicken with {format_path(data_file)}...")
        session.process = subprocess.Popen([quicken_path, data_file], shell=False)
        if session.process.poll() is not None:
            logging.error("Failed to start Quicken process.")
            session.process = None
            return False

        start_time = time.time()
        while time.time() - start_time < 30:
            windows = quicken_windows_for_data_file(data_file)
            if windows:
                activate_window(windows[0])
                logging.info("Quicken window found.")
                return True
            time.sleep(0.5)

        if gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE):
            logging.error(
                "Quicken opened a different data file than the configured one. "
                f"Expected a window naming {Path(data_file).name}."
            )
        else:
            logging.error("Quicken window did not appear within the expected time.")
        return False
    except Exception as e:
        logging.error(f"An unexpected error occurred while opening Quicken: {e}")
        logging.debug("Full traceback:\n%s", traceback.format_exc())
        return False

def close_quicken(session: QuickenSession) -> bool:
    """Close only the Quicken process owned by the supplied session."""
    return session.close()

def portfolio_window_title(config: AppSettings) -> str:
    """Return Quicken's portfolio title, which names the open data file.

    Quicken titles that view ``Quicken XG 2004 - <data file name> - [Investing
    Centre]``, so binding the title to the configured file keeps every later
    step inside the intended data file.
    """
    data_file_name = Path(config.paths.quicken_data_file).stem
    return (
        f"{QUICKEN_PRODUCT_NAME} - {data_file_name} - [{QUICKEN_PORTFOLIO_VIEW}]"
    )

def quicken_windows_for_data_file(data_file: str) -> list:
    """Return Quicken windows whose title names the supplied data file."""
    data_file_name = Path(data_file).stem.casefold()
    return [
        window
        for window in gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE)
        if data_file_name in (getattr(window, "title", "") or "").casefold()
    ]

def any_quicken_window() -> list:
    """Return every Quicken top-level window, whatever file it has open.

    Used by the unattended guard: a scheduled run must not drive a Quicken the
    user is working in, and the title prefix is the same for every data file.
    """
    return list(gw.getWindowsWithTitle(QUICKEN_MAIN_WINDOW_TITLE))

def window_handle(window) -> int:
    """Return a pygetwindow window's HWND, or 0 when it exposes none.

    ``pygetwindow`` keeps the handle on the private ``_hWnd`` attribute, so every
    caller that posts a window message has to read that name. Reading it here
    through ``getattr`` keeps the one private name in one place and gives the
    callers a single type: an int, or 0 for an object with no handle (a stub in
    tests).
    """
    hwnd = getattr(window, "_hWnd", 0)
    return hwnd if isinstance(hwnd, int) else 0

def activate_window(window) -> bool:
    """Bring one window handle to the foreground.

    ``pygetwindow``'s ``activate()`` raises ``PyGetWindowException`` even when
    Windows reports success, with the message "Error code from Windows: 0 - The
    operation completed successfully" (measured on Quicken XG 2004, Windows
    10.0.28000). Treating that exception as failure made every import abort at
    the first navigation step even though the window was usable.

    The window is therefore forced to the foreground with a minimise/restore
    pair before ``SetForegroundWindow``, and the result is read back from
    ``GetForegroundWindow``. A raised ``activate()`` is logged, never fatal.
    """
    title = getattr(window, "title", "")
    try:
        if getattr(window, "isMinimized", False):
            window.restore()
            time.sleep(0.2)
    except Exception as e:
        logging.debug(f"Could not restore '{title}': {e}")

    try:
        window.activate()
    except Exception as e:
        logging.debug(f"activate() raised for '{title}': {e}")
    time.sleep(0.2)

    hwnd = window_handle(window)
    if hwnd:
        try:
            user32 = ctypes.windll.user32
            # Windows' foreground lock refuses SetForegroundWindow to a
            # background process (returned 0 while the window stayed behind
            # the terminal, so every keystroke went to the wrong window).
            # Minimising and restoring first makes this process the one that
            # last restored the window, which lifts the lock: measured
            # fg==hwnd True after this pair and False without it.
            user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
            time.sleep(0.4)
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
            time.sleep(0.5)
            user32.SetForegroundWindow(hwnd)
            time.sleep(0.2)
            if user32.GetForegroundWindow() == hwnd:
                return True
            logging.warning(
                f"Could not give the foreground to '{title}'; keystrokes may "
                "not reach it."
            )
        except Exception as e:
            logging.debug(f"SetForegroundWindow failed for '{title}': {e}")

    # No verifiable handle (e.g. a stub in tests): the window object exists,
    # so let the caller proceed.
    return True

def activate_window_by_title(window_title: str, timeout: float = 5.0) -> bool:
    """
    Bring a window matching the supplied title to the foreground.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        windows = gw.getWindowsWithTitle(window_title)
        if windows and activate_window(windows[0]):
            return True
        time.sleep(0.2)
    return False

def execute_import_sequence(config: AppSettings, session: QuickenSession) -> bool:
    """
    Execute the sequence of steps for importing data.

    Returns:
        bool: True if all steps completed successfully
    """

    steps: list[tuple[str, Callable[[], bool]]] = [
        ("Opening Quicken", lambda: open_quicken(config, session)),
        ("Navigating to Portfolio view", lambda: navigate_to_portfolio(config)),
        ("Opening import dialog", lambda: open_import_dialog(config)),
        ("Importing data file", lambda: import_data_file(config)),
    ]

    for message, step in steps:
        logging.info(f"Starting step: {message}")
        try:
            result = step()
        except Exception as error:
            raise RuntimeError(f"Quicken import failed during: {message}.") from error
        if not result:
            raise RuntimeError(f"Quicken import failed during: {message}.")
        logging.info(f"Step '{message}' completed successfully.")

    logging.info("All steps completed successfully.")
    return True

def setup_pyautogui():
    """
    Configures pyautogui for automation.
    """

    pyautogui.FAILSAFE = True  # Fail-safe: slam the mouse into a corner to abort.
    pyautogui.PAUSE = 0.3  # Delay between actions

def quicken_import(config: AppSettings, *, require_elevation: bool = True) -> bool:
    """
    Automates the process of importing data into Quicken.

    Args:
        config: Configuration dictionary.
        require_elevation: When False, run the import without administrative
            rights. Every keystroke is a window message rather than a synthetic
            key press, so the process only has to share Quicken's integrity
            level - which it does when it launched Quicken itself. That is what
            lets a scheduled task run without a UAC prompt it cannot answer.

    Returns:
        bool: True if the import process completes successfully.
    """

    logging.info("\nImport to Quicken 2004")

    if require_elevation and not is_elevated():
        file_path = Path(config.paths.base) / config.paths.data_file
        short_csv_path = format_path(file_path)
        target = (
            f" into {format_path(config.paths.quicken_data_file)}"
            if config.paths.quicken_data_file
            else ""
        )
        logging.warning("Quicken GUI automation requires elevation; CSV export is ready.")
        logging.info("To import manually:")
        logging.info("1. Close this window.")
        logging.info("2. Click the Quicken 'Update Prices' shortcut.")
        logging.info(f"3. If needed, import {short_csv_path}{target} manually.")
        return False

    session = QuickenSession()
    try:
        setup_pyautogui()
        return execute_import_sequence(config, session)
    finally:
        close_quicken(session)
