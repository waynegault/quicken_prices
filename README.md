# QuickenPrices

QuickenPrices downloads daily market prices from Yahoo Finance, converts
non-home-currency prices using historical exchange rates, writes a Quicken
import CSV, and can automate importing it into Quicken 2004 on Windows.

## Run

Windows and a project-local virtual environment are required. The supported
interpreter is Python 3.14 — the release the repository `.venv` is built with and
the one CI installs, taken from `.python-version`:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe quicken_prices.py
```

Name the release explicitly when creating the venv. A bare `py -3` takes the
launcher's own default, which is 3.12 on this machine, and the application checks
the venv's *interpreter path* rather than its version — so a venv built from
another release runs instead of warning.

`requirements.txt` remains the only declaration of the dependency constraints.
`requirements.lock.txt` is a **record**, not an enforced lock: it is the
`pip freeze` of the reference `.venv`, kept so the two machines this runs on
(the ProArt and the XPS) can be compared rather than hoped to match. Install
from `requirements.txt`; diff against the lock file when the two behave
differently.

### Launch it through the venv

`quicken_prices.bat` uses only `.venv\Scripts\python.exe`, and that is the way to
start the script. VS Code is configured for the same interpreter.

Double-clicking `quicken_prices.py`, or pointing a shortcut at the `.py` instead
of at the launcher, runs it with the base Python that Windows associates with
`.py`. That is `py.exe` here, and it never picks the repository venv: a script run
from this directory selects `python314`, while the launcher's own default is 3.12.
Whichever it selects lacks the project's packages, so the run ends at its first
import and never reaches `prices.log`:

```
'pydantic' is not installed for this interpreter:
  C:\Programs\Python\python314\python.exe

Run the script through the repository environment instead:
  quicken_prices.bat
  .\.venv\Scripts\python.exe quicken_prices.py
```

Point shortcuts at `quicken_prices.bat`, not at the `.py`. The application also
refuses to start under a different Python once it gets far enough to check.

The script reads the tracked `configuration.yaml`; it does not generate or
rewrite a missing configuration. Configuration is validated strictly with
Pydantic: unknown keys and wrong value types are errors. Defaults are applied
only for fields defined by the settings models.

`paths.quicken` is optional. If omitted, Quicken is discovered from the Windows
registry or standard install locations. An explicitly configured but invalid
path is an error; it is not silently replaced by auto-detection. Without
elevation, the script still writes the CSV and prints manual import steps.
Failures during an attempted GUI import are reported as failures.

`paths.quicken_data_file` names the portfolio the prices are imported into. It
is passed to Quicken on the command line, because Quicken otherwise reopens
whichever data file it used last. The path is expanded (`%VARS%` and `~`), may be
relative to `paths.base`, must name an existing `.qdf` file, and is an error if it
does not. A configured file inside a OneDrive-synced folder is accepted but
logged as a warning: Quicken and OneDrive both write the data file, so a sync
conflict can corrupt it. When the setting is omitted the CSV is still written,
but GUI import is skipped rather than importing into an unknown file.

A Quicken that is already running is reused only when its window title names the
configured data file. If it has a different file open, the run stops with
"Quicken is already open with a different data file" instead of writing prices
into the wrong portfolio. The portfolio view title is derived from the configured
file, so every GUI step is scoped to it.

### Unattended runs

Two flags make the run safe from a scheduled task. A task has nobody at the
keyboard, so it cannot answer a UAC prompt and must not drive a Quicken window
in use.

| Flag | Effect |
| --- | --- |
| `--refuse-if-running` | If any Quicken window is open, log the titles and exit `3` before fetching anything |
| `--no-elevate` | Skip the UAC re-launch and run the import at the current integrity level |
| `--no-pause` | Never wait for a keypress before exiting |

```powershell
.\.venv\Scripts\python.exe quicken_prices.py --refuse-if-running --no-elevate --no-pause
```

`--no-elevate` is sound because every GUI step is a window message, not a
synthetic keystroke, so the script only has to share Quicken's integrity level —
which it does when it launches Quicken itself. That is exactly what
`--refuse-if-running` guarantees: an unattended run always owns the Quicken it
drives. The interactive elevation path is unchanged, and a run started without
the flag still asks for UAC as before.

`quicken_prices_unattended.bat` passes all three flags and appends everything to
`run-unattended.log` instead of pausing on failure. **Use it, not
`quicken_prices.bat`, for a scheduled task:** the interactive launcher's
`pause` on error waits for a keypress that never comes, so the task neither
finishes nor fails and its next run cannot start.

`--no-pause` is what guarantees that, and it is not redundant with the
launcher's `<NUL` redirection. A task's `stdin` is usually `NUL`, and `NUL` is
a character device, so `stdin.isatty()` still reports `True` on Windows and the
in-process check alone printed `Press Enter to exit...` into
`run-unattended.log` on every unattended run. It only returned because `NUL`
reads as end-of-file; a console nobody types into would have blocked the task
forever. An explicit flag says what the run is instead of inferring it from a
`stdin` that cannot be trusted to report itself honestly.

### Run history

A successful import appends one line per run to `run_history.csv` (ignored by
git):

```csv
timestamp,prices_imported,csv_rows
2026-12-10T17:46:29,1080,1080
2026-12-10T18:06:13,1080,1139
```

`csv_rows` exceeds `prices_imported` because `data.csv` carries both the equity
prices and the FX rates the import converts, while Quicken's own count covers
the prices it stored.

`prices_imported` is the count Quicken itself reports. It is stable across
healthy runs, so a drop is visible as a change in the series — a ticker or an FX
pair that stopped resolving — weeks before it shows as a flat line on a chart.

## Configuration

Edit `configuration.yaml` to set ticker symbols, home currency, collection
period, retries, logging, paths, and cache expiry. Example:

```yaml
tickers:
  - AAPL
  - MSFT.L
home_currency: GBP
collection_period_years: 1
paths:
  data_file: data.csv
  log_file: prices.log
  cache: cache
  quicken_data_file: 'C:\Users\you\Documents\Quicken\Home.QDF'
```

The checked-in configuration contains actual ticker symbols. Tickers are sent
to Yahoo Finance for validation and price retrieval, so treat the configuration
as potentially sensitive when sharing the repository.

## Data and failure behavior

- Per-ticker cache entries are schema-checked CSV files in `cache/`; writes
  replace atomically. Expiry cleanup only removes CSV caches. Legacy pickle
  caches are intentionally not read.
- A daily bar is stored under its exchange's local trading date. The provider
  stamps bars at local midnight, so each timestamp is reduced to a calendar date
  in the provider's own timezone before it is labelled UTC. Converting to UTC
  first put every exchange east of UTC — London, Tel Aviv, and the FX pairs —
  one day early. `cache/.format-version` records the rule; a cache written under
  the old one is discarded and refetched instead of being merged with corrected
  rows.
- Cache results are limited to the requested date range. FX data retains one
  prior rate as conversion context, and is forward-filled across every calendar
  day up to the newest rate it holds — including today's quote, which is what
  keeps a weekend or a provider holiday from showing up as a hole in the series
  that `data.csv` carries.
- FX conversion looks the rate up as `<CURRENCY><HOME>=X` — home-currency units
  per unit of the foreign currency — matched to the price date or the closest
  earlier rate. A same-day rate is preferred and a future rate is never used. A
  currency with no series at all is named in a warning and fails the run, so a
  missing series is never mistaken for a flat price. Duplicate rates for one day
  keep the first and are logged. A rate more than `MAX_FX_RATE_AGE_DAYS` (7) days
  old is still applied but logged as a warning: a long market closure is not a
  data error, a stale series usually is.
- `data.csv` is written without a header using Quicken's `DD/MM/YYYY` date
  format. A failed fetch, conversion, validation, or write is not reported as
  success.
- Malformed rows discarded during provider, cache, or conversion
  normalization are logged as warnings.
- Transient validation and historical-download network errors use the
  configured retry policy; malformed data and other non-transient errors are
  not retried.
- `prices.log` is configured with rotation in `configuration.yaml`.
- When Quicken is launched by this script, only that owned process is closed.
  An already-running user-owned Quicken process is left open.

## Project layout

| Module | Responsibility |
| --- | --- |
| `quicken_prices.py` | Strict configuration loading and application orchestration |
| `settings.py`, `market_models.py` | Pydantic settings and ticker metadata |
| `market_data.py` | Yahoo Finance validation, retry, cache planning, and fetching |
| `price_processing.py` | Historical FX conversion and Quicken output formatting |
| `storage.py` | Cache normalization, atomic CSV persistence, and expiry cleanup |
| `quicken_automation.py` | Windows elevation, Quicken process ownership, and GUI workflow |
| `common.py` | Small shared formatting and currency helpers |

## Tests

The suite is split by responsibility and run with the repository environment, so
imports use the project's installed dependencies. The test runners and the linter
are pinned in `requirements-dev.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Both runners are supported, and CI runs both, because they can disagree: pytest
resolves `sys.path` from the arguments it is given, so an IDE passing the
workspace URI (`file:///c%3A/...`) runs the suite with a lowercase drive. A test
comparing Windows paths as strings passes under one runner and fails under the
other, which is exactly what happened once.

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe -m pytest -q
```

| Module | Covers |
| --- | --- |
| `test_quicken_prices.py` | Configuration loading, startup checks and `main()` |
| `test_market_data.py` | Ticker validation, retries, downloads and cache planning |
| `test_conversion.py` | FX conversion policy and Quicken output formatting |
| `test_storage.py` | Cache round-trips, corruption, and atomic CSV writes |
| `test_quicken_automation.py` | Quicken process ownership, elevation and GUI steps |
| `test_launcher_chain.py` | The tracked launchers, and this box's Start-menu chain where registered |

Every test that writes a file uses a temporary directory, and provider and GUI
calls are mocked, so the suite needs no network, no Quicken installation, and no
access to your cached prices.

## Manual smoke test (Windows + Quicken 2004)

The GUI path cannot be covered by the unit suite, since provider and GUI calls
are mocked there. Run this by hand after changing `quicken_automation.py`,
elevation handling, or the CSV output format.

**Before starting:** Quicken installed with its portfolio already set up; the
repository `.venv` present; `configuration.yaml` holding your own tickers and a
`paths.quicken_data_file` naming that portfolio; and nothing else touching the
mouse or keyboard while an import runs.

| # | Do this | Expect |
| --- | --- | --- |
| 1 | Close Quicken, run `quicken_prices.bat`, accept the UAC prompt | "Successfully launched elevated process in a new window", then Quicken opens, the portfolio view is reached, and the run logs "Successfully imported ..." |
| 2 | Watch the run | The import dialog title is `Import Price Data`, and the confirmation appears in the portfolio window |
| 3 | Leave Quicken open, run the script again | "Quicken is already open with ..." — and afterwards Quicken is **still open**: only a process this script launched gets closed |
| 4 | Run again and decline the UAC prompt | The run continues without elevation, logs "Quicken GUI automation requires elevation; CSV export is ready.", prints the manual import steps, and leaves `data.csv` ready |
| 5 | Point `paths.quicken` at a path that does not exist, then run | "Quicken executable not found" and a non-zero exit — the script must not imply it imported anything |
| 6 | Quit Quicken mid-import, then run again | "Quicken window did not appear within the expected time" and a non-zero exit |
| 7 | Open a *different* `.qdf` in Quicken, then run | "Quicken is already open with a different data file" and a non-zero exit; that portfolio is untouched |
| 8 | Point `paths.quicken_data_file` at a path that does not exist, then run | "Configured Quicken data file was not found" and a non-zero exit |
| 9 | Point `paths.quicken_data_file` at a `.csv`, then run | "Configured Quicken data file must be a .qdf file" and a non-zero exit |

**Cleanup:** an interrupted run can leave Quicken open with a modal import
dialog. Close Quicken by hand — the script terminates only the process it
started — then read `prices.log`, and delete a partial `data.csv` if the run
failed before writing it.

**Record:** keep the `prices.log` from a passing run. No representative runtime
log is tracked in this repository, so that file is the only evidence of what the
GUI path actually does.
