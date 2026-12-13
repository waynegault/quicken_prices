# Architecture audit findings

This is the tracked, evidence-based record of the QuickenPrices audit. A
resolved item names the commit that implemented it. This is not a claim that
all technical debt has been eliminated.

## Resolved

### Correctness, validation, and data safety

- **Unsafe cache serialization** — replaced executable pickle with
  schema-checked, atomic CSV persistence; old `.pkl` files are not read.
  (`e852ce5`)
- **Cache corruption and interrupted writes were unpinned** — a cache truncated
  mid-row is now proven to read as nothing usable, so the caller refetches
  rather than trusting a fragment; an unreadable file fails; a grown schema is
  ignored; and a failed write leaves the previous cache byte-identical with no
  temporary file behind. (`8d2561f`)
- **Future FX rates used for past prices** — conversion is a backward as-of
  join and errors when a non-native price has no same-day-or-prior rate.
  (`bac1546`, `69f10b3`)
- **Unspecified FX policy for duplicates, stale rates, and missing series** —
  conversion now states and tests its rules: duplicate rates for one day keep
  the first and are logged, a rate older than `MAX_FX_RATE_AGE_DAYS` (7) is
  applied but warned about, a currency with no series at all is named in a
  warning before the run fails, and the pair is built from the configured home
  currency rather than a hardcoded `GBP`. (`bcf0c31`)
- **Silent fetch, conversion, and output failures** — provider, cache, parsing,
  conversion, and CSV-write failures are surfaced; the CLI logs and re-raises
  unexpected errors. (`9cb2690`, `69f10b3`)
- **Unvalidated settings and ticker metadata** — strict Pydantic v2 models
  reject unknown/coerced settings and duplicate symbols; validated settings
  objects are passed through runtime boundaries. Ticker metadata is modeled
  explicitly. (`cb64064`, `e350cbf`, `0125729`)
- **Explicit Quicken path silently falling back** — an invalid configured
  executable now fails instead of being replaced by auto-detection.
  (`0125729`)
- **GUI import targeted whichever data file Quicken opened last** — Quicken
  reopens its last-used data file, so the import could write prices into a
  different portfolio. `paths.quicken_data_file` names the file, is expanded,
  resolved against `paths.base`, rejected unless it is an existing `.qdf`, and
  passed to Quicken on the command line. A running Quicken is reused only when
  its window title names that file; otherwise the run stops instead of
  importing into an unknown file. The portfolio view title is derived from the
  configured file, so navigation, the import dialog, and the confirmation are
  all scoped to it. A file inside a OneDrive-synced folder is accepted with a
  warning, because Quicken and OneDrive both write it. (`e6fb452`)
- **Exchange-local dates were stored a day early east of UTC** — the provider
  stamps a daily bar at local midnight, so converting that instant to UTC before
  taking the day moved every bar east of UTC — London, Tel Aviv, and the FX
  pairs — onto the previous calendar day. A Monday session sat under a Sunday
  date, and the next download, which starts the day after the cached last day,
  returned a bar that shifted back onto it: the visible symptom was one
  "Discarded 1 invalid or duplicate cache rows" per such ticker. Dates are now
  the provider's local calendar date, a DST change keeps each bar on its own
  date, and `cache/.format-version` (2) discards and refetches the misdated
  caches rather than merging them with corrected rows. (`bd9ce0f`)
- **Historical window and FX context errors** — results are constrained to
  the requested window, one prior FX row is retained for conversion, and a
  current quote is not added when the requested end date is in the past.
  (`39e4a7f`)
- **The FX calendar fill stopped short of the quote it had just added** — the
  fill ran before `_append_current_price`, so it spanned only the cache. On a
  run whose last cached bar was a few days old and whose quote supplied today,
  every day in between was dropped: the series carried the prior context row
  and today, and nothing else, leaving a weekend-sized hole in `data.csv`
  exactly when a refresh had just happened. Appending first puts the fill's
  upper bound at today, so the carried rate covers those days, and a regression
  test pins the cache-five-days-back case. (`e1ebd34`)
- **Ticker path and cache cleanup scope** — Pydantic ticker symbols reject path
  separators before cache use; expiry cleanup only removes `.csv` cache files.
  (`ef8095b`, `8ebe1bd`)
- **Non-idempotent output date formatting** — formatted `DD/MM/YYYY` output
  can be processed repeatedly without date reinterpretation. (`ba6147f`)
- **Unvalidated market date boundaries** — ticker metadata dates must be
  timezone-aware and history orchestration normalizes ranges to UTC.
  (`a10a238`)
- **Transient history request failures** — configured retry policy now applies
  to price downloads; the default retry decorator catches only network
  transient exceptions. (`b03723b`, `d800620`)
- **Rate-limited provider responses were not retried** — `YFRateLimitError` was
  missing from the default transient set, so the provider failure a scheduled
  run is most likely to meet aborted the run on its first attempt while the
  retry policy sat unused. The response edges around it are pinned too: empty,
  missing, wholly unusable, reordered columns, the same-day guard, and retry
  exhaustion. (`b54814b`)
- **Malformed-row drops were silent** — download, cache normalization, and
  conversion emit warnings when invalid or duplicate rows are discarded.
  (`466c4e6`)
- **Oversized FX conversion regression setup** — extracted the multi-row
  conversion scenario into named reusable test data, reducing duplication
  within the test and keeping the inverse-rate case explicit. (`4894685`)
- **Startup touching user cache / missing config creation** — startup checks
  use temporary storage and missing configuration is an error.
  (`ba63033`)

### Structure and maintainability

- **Monolithic module and mixed responsibilities** — market data, Windows
  automation, conversion, shared helpers, and storage have separate modules.
  (`fe7e95e`, `2532412`)
- **Repeated cache cleanup** — one immutable, idempotent normalizer is used for
  load, merge, and save. (`e809b90`)
- **Positional ticker metadata** — replaced tuples with a strict
  `TickerMetadata` model. (`e350cbf`)
- **Global runtime configuration** — removed; retry settings are explicit.
  (`2532412`)
- **Hidden GUI ownership and step dispatch** — Quicken lifecycle is owned by an
  explicit session object; workflow steps share a uniform callable contract
  and a failed step raises. (`0125729`)
- **Conversion monster and redundant arithmetic check** — conversion is split
  into focused transformations; invalid required input columns now fail, and
  a tautological floating-point check was removed. (`69f10b3`)
- **History-fetch orchestration** — split cache, download, merge, FX fill,
  latest quote, and requested-window responsibilities into small functions.
  (`39e4a7f`, `a10a238`)
- **Entry-point noise and success-shaped import status** — removed obsolete
  section scaffolding, clarified completion logging, and only configures GUI
  automation when elevated. (`da0dcac`)
- **Inconsistent entry-point names** — renamed the script and launcher to
  snake_case. The audit dropped the aliases deliberately, but a wrapper outside
  the checkout still calls the old launcher name, so that alias came back once the
  outage below proved a caller depended on it. (`5b01723`, `1f75d80`)
- **Interpreter fallback** — batch launcher, VS Code, application startup, and
  UAC relaunch require the repository `.venv`. (`ba63033`)
- **No automated gate** — a Windows CI workflow byte-compiles every module, runs
  the suite and lints on each push and pull request. `ruff.toml` pins the lint
  selection so the gate cannot drift with a Ruff release. (`bf248e1`)
- **Environment-dependent test** — `test_main_propagates_failures` asserted a
  configuration failure while depending on the checkout having a `.venv`, so it
  could not fail on a clean checkout. It neutralizes the interpreter check now,
  and the interpreter contract it depended on has its own test. Caught by the CI
  gate on that gate's first run. (`fa8ea9b`)
- **Quicken automation branches were untested** — elevation granted and refused,
  a missing or immediately-dead executable, a window that never appears, a
  failed step still cleaning up the process it launched, and both import-dialog
  failures now have mocked tests. The GUI-only remainder has a documented manual
  smoke procedure with expected results and cleanup. (`cf9ddaa`)
- **Concentrated test module** — the suite is split by responsibility into
  `test_quicken_prices.py` (configuration and entry point), `test_market_data.py`,
  `test_conversion.py`, `test_storage.py` and `test_quicken_automation.py`, with
  the conversion scenario data travelling with the tests that use it. Coverage is
  unchanged at 78 tests. (`31940c1`)
- **Undeclared supported Python** — `.python-version` declares 3.14 and CI reads
  that declaration rather than repeating the version, so the tested release and
  the documented one cannot drift. The README's bootstrap names 3.14 instead of
  `py -3`, which resolves to the py launcher's own default — 3.12 on this
  machine — while the application checks the venv's interpreter path rather than
  its version. (`9a26ef6`)
- **Declared but unenforced lint standard** — `line-length = 100` was declared
  without gating `E501`, and the pyupgrade families stayed ungated while the
  audit-era modules already used modern annotations. Both are adopted: 45
  annotation and unused-import rewrites from Ruff, and 11 over-long lines wrapped
  by hand. (`acef758`, `48940aa`)
- **The launcher the Start-menu chain calls had been renamed away** — the
  shortcut runs a wrapper outside the checkout that still called
  `quickenprice.bat`, so the chain ended in "The system cannot find the file
  specified" before the application started: no message worth reading, nothing in
  `prices.log`, and the `.pkl` caches untouched. The file is restored, and the
  chain is pinned by tests covering the shortcut's target, the wrapper's text, the
  launcher's text, and the two launcher names staying in step. Those tests read
  files outside the checkout, so they skip rather than fail on any other machine.
  (`1f75d80`)
- **Hardening found while chasing that outage, not its cause** — a non-venv launch
  (double-click, or a shortcut aimed at the `.py`) runs a base Python that lacks
  the packages; the previous script survived that only because its dependencies
  happened to be installed, while this one also needs pydantic. A missing
  dependency now names the package, the interpreter that lacks it, and the ways to
  run it properly, and a console log handler is installed before the interpreter
  and configuration checks so their failures reach the log as well as the console.
  (`9dc2b58`)
- **The suite assumed one test runner** — it passed under `unittest` and failed
  under pytest from VS Code, because two Windows paths were compared as strings.
  pytest puts the test file's directory on `sys.path` exactly as given, and VS Code
  passes the workspace URI (`file:///c%3A/...`), which resolves to a lowercase
  drive, while `load_configuration` resolves its own path to canonical case. Paths
  are compared as `Path` objects now, which Windows treats case-insensitively in
  both places the suite compares them, and CI runs pytest as well as unittest so a
  runner-specific assumption cannot hide behind the runner CI happens to prefer.
  (`34b2c03`)

### Unattended operation

- **Nothing could run this on a schedule.** The elevation re-launch needs a UAC
  prompt, an exit prompt blocked a task forever, a run would drive a Quicken the
  user had open, and no record survived a run. Two flags now carry the contract:
  `--refuse-if-running` logs the open window titles and exits `3` before fetching
  anything, and `--no-elevate` skips both the re-launch and the elevation gate.
  The gate can be skipped safely because every GUI step is a window message
  rather than a synthetic keypress, so the script only has to share Quicken's
  integrity level — which it does when it launches Quicken itself, and
  `--refuse-if-running` is what guarantees it always does. Tests cover the exit
  code, the elevation gate being both kept and skipped, and the argument
  defaults; the interactive paths are unchanged.
- **The exit prompt was not actually skipped for an unattended run.** The guard
  was `stdin.isatty()`, on the assumption that a task's `stdin` is not a
  terminal. It is: a scheduled task's `stdin` is `NUL`, `NUL` is a *character
  device*, and `isatty()` therefore reports `True` — measured here, and visible
  in `run-unattended.log`, where every unattended run printed
  `Press Enter to exit...`. Those runs only continued because `NUL` reads as
  end-of-file; a console nobody types into would have blocked the task, which is
  exactly the outage the unattended launcher exists to prevent. `--no-pause`
  now states it, and `quicken_prices_unattended.bat` passes it; the prompt is
  still offered to an interactive run. (`b308027`)
- **The UAC re-launch dropped the caller's flags.** `run_as_admin` relaunched
  the script as `"<script>"` and nothing else, so an elevated copy ran without
  `--refuse-if-running` and could drive a Quicken window the caller had asked it
  to leave alone — the guard disappeared at exactly the step it was written for.
  The re-launch now forwards `sys.argv[1:]`, quoted with
  `subprocess.list2cmdline`, and two tests pin both the forward and the
  no-argument case. (`b308027`)
- **A run left no record.** `record_run` appends `timestamp, prices_imported,
  csv_rows` to `run_history.csv`, and `prices_imported` is parsed from the
  message Quicken itself prints (`Successfully imported N price(s).`). That
  count is the canary: it is stable across healthy runs, so the series shows a
  ticker or FX pair that stopped resolving long before a flat price chart does.
  A failure to write the file is logged and never fails the run.
- **The dependency versions were unrecorded.** `requirements.lock.txt` is the
  `pip freeze` of the reference `.venv`. It is a record, not an enforced lock:
  installs still come from `requirements.txt`, and the file exists so the ProArt
  and the XPS can be diffed when they disagree instead of guessed at.

## Remaining and deferred

- **Internal cache gaps are not reconciled.** Cache planning fetches only
  leading and trailing ranges from date bounds; it cannot detect missing
  trading dates inside those bounds. Correct detection needs an exchange-aware
  calendar and a policy for holidays, so this remains open rather than adding
  a naive weekday-only heuristic.
- **Cache writes assume a single writer.** Replacement is atomic, so a reader
  sees the old file or the new one and never a half-written one, and the
  corruption cases are covered. Two overlapping runs still share the cache
  directory and the last writer wins. No lock was added because nothing has
  demonstrated the need: an overlap needs a lock, not a stronger atomicity
  guarantee.
- **Calendar assumptions are incomplete.** Date adjustment handles weekends
  and a small set of fixed-date holidays, not full exchange-specific holiday
  calendars or observed holidays.
- **Provider and Windows integration were exercised live on 2026-12-10** — a
  full run fetched 1080 prices and Quicken reported `Successfully imported
  1080 price(s).` in the real portfolio window, so the command ids, the edit-box
  text round trip and the confirmation path are confirmed against the installed
  Quicken 2004, not just against mocks. What remains unverified is the *edges*:
  a provider outage mid-run, and Quicken closing while a dialog is open are still
  covered only by the mocked branches and the manual smoke table.
- **Operational logs are not tracked.** `prices.log` is ignored, and the
  representative runtime log from a passing run lives in `D:\QuickenBackup\`-era
  history rather than in the checkout, so a reader still has to produce one.
- **Some provider/orchestration functions remain moderately large**, notably
  `get_tickers` and `validate_ticker` (63 and 48 lines in the current source).
  No remaining function is over 80 lines. Decompose further only when
  behavioral tests establish a useful boundary.
- **GUI success flows have no unit test.** They stay reachable only through the
  manual smoke procedure in the README, because driving Quicken's real dialogs is
  exactly what the mocked tests avoid.
- **No LLM task or evidence-classification subsystem exists in this
  repository.** LLM benchmark coverage and consolidation of evidence
  classification models are therefore not applicable to the audited code.
- **No generated version-stamping or AI-generated VCS metadata exists.** No
  versioning requirement was evident; adding automatic commits or generated
  version files would introduce behavior without a demonstrated need.
- **Some comments/docstrings and typing can still be improved.** The audit
  found no unused imports in the extracted application modules at the time of
  the last static check, no warning-suppression rules, and no `TODO`, `FIXME`,
  `pass`, or `NotImplemented` stubs in tracked Python code.
- **Tests do not access live user data.** File-writing tests use temporary
  directories; provider and GUI behavior is mocked. All Python validation was
  run with `.venv\Scripts\python.exe`.
- **The lint standard excludes families by decision, not by neglect.** Each stays
  visible with its reason, so none is silently missing: `LOG015` x101 stays (the
  log format already prints filename and line, and the levels are global by
  design, so per-module loggers would be 101 edits with no observable change);
  `PT009`/`PT027` x116 are pytest assertion idioms in a `unittest` suite;
  `TRY003` x36 with `EM101`/`EM102` x38 would require exception classes for a
  single-user script; `TRY004` x2 would change the exception type callers rely
  on; `BLE001` x5 is `quicken_automation.py`'s deliberate degrade-and-log GUI
  contract, where every handler reports its failure; `SIM117` x8,
  `PLR0913`/`PLR0917`/`PLR2004`/`PLW2901` x11, `PERF203` x2, `RUF005`/`RUF046`
  x3, `Q003`, `RET503`/`RET505` x2 and `ARG005` are style preferences this
  project has not chosen.

## Batch history

- Baseline — clean worktree; created `.venv` with Python 3.14.7 and installed
  requirements. `.\.venv\Scripts\python.exe -m unittest -v`: 12 passed.
- Findings recorded — `9db6fd7`.
- Strict configuration — `cb64064`; 15 tests passed.
- Safe atomic CSV cache — `e852ce5`; 17 tests passed.
- Historical FX direction — `bac1546`; 18 tests passed.
- Failure propagation and atomic output — `9cb2690`; 21 tests passed.
- Startup isolation and `.venv` enforcement — `ba63033`; 22 tests passed.
- Strict ticker metadata — `e350cbf`; 25 tests passed.
- Idempotent cache normalization — `e809b90`; 26 tests passed.
- Snake-case entry points — `5b01723`; 26 tests passed.
- Processing/storage module split — `fe7e95e`; 27 tests passed.
- Market/automation module split — `2532412`; 28 tests passed.
- Validated runtime settings and explicit Quicken lifecycle — `0125729`;
  33 tests passed.
- Conversion decomposition and input contracts — `69f10b3`; 37 tests passed.
- Bounded cache results with prior FX context — `39e4a7f`; 40 tests passed.
- Idempotent output date formatting — `ba6147f`; 40 tests passed.
- Restrict expiry cleanup to cache CSVs — `ef8095b`; 40 tests passed.
- UTC market metadata and smaller history orchestration — `a10a238`;
  41 tests passed.
- Entry-point cleanup and explicit GUI skip reporting — `da0dcac`;
  42 tests passed.
- Strict ticker symbols and cache-path validation — `8ebe1bd`;
  43 tests passed.
- Prior-day and pence FX regression coverage — `0f7894d`;
  44 tests passed.
- Configured transient retries for price downloads — `b03723b`;
  45 tests passed.
- Transient-only retry defaults — `d800620`; 46 tests passed.
- Malformed provider/cache/price rows now log discard warnings — `466c4e6`;
  48 tests passed.
- Documentation aligned with the final audit and runtime behavior —
  `d626ea1`.
- Extracted the reusable FX conversion test scenario — `4894685`; 48 tests
  passed, compileall and `git diff --check` passed.
- Windows CI workflow and a pinned lint baseline — `bf248e1`; 48 tests passed,
  Ruff clean, compileall clean.
- Stated and tested FX conversion policy — `bcf0c31`; 53 tests passed, Ruff
  clean, compileall clean.
- Provider response edges and rate-limit retries — `b54814b`; 60 tests passed,
  Ruff clean, compileall clean.
- Hermetic `main()` test and the interpreter contract — `fa8ea9b`; 61 tests
  passed, Ruff clean. The first CI run failed on the test this batch fixed.
- Quicken automation branch coverage and the manual smoke procedure —
  `cf9ddaa`; 73 tests passed, Ruff clean.
- Cache corruption and interrupted-write coverage — `8d2561f`; 78 tests passed,
  Ruff and compileall clean.
- Test suite split by responsibility — `31940c1`; 78 tests passed, Ruff and
  compileall clean.
- Declared supported Python, read by CI — `9a26ef6`; 78 tests passed, Ruff clean.
- Adopted E501 and pyupgrade in the lint gate — `acef758`, plus `48940aa` for
  the file the first commit missed; 78 tests passed, Ruff clean.
- A non-venv launch now explains itself, and logging exists before the checks —
  `9dc2b58`; 79 tests passed, Ruff clean.
- Restored the launcher the Start-menu wrapper calls, with chain tests —
  `1f75d80`; 83 tests passed, Ruff clean.
- Paths compared as paths, and pytest added to the gate — `34b2c03`; 83 tests
  passed under both runners, Ruff clean.
- Test setup declared once and the IDE's invocation emulated in CI — `fbf8d0a`;
  CI green in 1m12s across unittest, pytest, and pytest under a lowercased drive.
- Quicken GUI import pinned to the configured data file — `e6fb452`; 93 tests
  passed under both runners, Ruff and compileall clean. The tracked configuration
  now names `Home.QDF`; the README smoke procedure gained the wrong-file and
  invalid-data-file cases.
- Exchange-local trading dates and a cache format version — `bd9ce0f`; 99 tests
  passed under both runners, Ruff and compileall clean. Reproduced against the
  live provider: the 19/10 ELIX.L bar was stored as 18/10 and now stores as
  19/10, and a second run reads it back with no discard warning. The cache that
  the old rule wrote is discarded on the next run, so that run refetches every
  ticker.
- Quicken driven by command ids and a foreground race removed — `5a7e30d`,
  `3e93ea5`; the menu/command ids were read from the live menu with
  `GetMenuItemID` rather than guessed, the path field is set with `WM_SETTEXT`
  and read back with `WM_GETTEXT` (which a foreign process's control answers,
  unlike `GetWindowTextW`), and the foreground is taken after a
  minimise/restore pair and verified with `GetForegroundWindow`.
- Unattended operation and a launcher that cannot hang — `1a0e46e`,
  `b9b164c`; 105 tests passed under both runners, Ruff and compileall clean.
  `--refuse-if-running` and `--no-elevate` carry the contract, `record_run`
  writes the canary series, and the unattended launcher returns an exit code
  instead of pausing. The delayed-expansion finding in that launcher is real:
  a `start /wait /b` with redirected stdout left `%ERRORLEVEL%` blank, which
  the log from 2026-12-10T18:19Z still shows.
- The exit prompt and the UAC re-launch — `b308027`; 110 tests passed under
  both runners, Ruff and compileall clean. `--no-pause` replaces an `isatty()`
  guard that never fired (NUL is a character device, so it reports as a
  terminal), and the re-launch now carries the caller's flags. This batch was
  an inspection pass with the suite green throughout: the two defects it found
  were both in unattended-mode plumbing that no test had exercised end to end.
- FX calendar days filled after the current quote — `e1ebd34`; 111 tests passed
  under both runners, Ruff and compileall clean. The new test fails against the
  previous ordering with the days between the cache and today missing, which is
  the gap itself.
