# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Solar Challenge is a Python energy flow simulator for domestic PV and battery systems, modeling 100-home fleets in the Bristol community energy project. It simulates solar PV generation (via pvlib/PVGIS), battery storage, and household consumption at 1-minute resolution.

## Commands

```bash
# Install (editable, with dev dependencies)
pip install -e ".[dev]"

# Run all tests: serially, in pytest's own process, since pyproject's addopts
# start no pytest-xdist worker; `-n 4` spreads a run over four workers, while
# `-n auto`, a worker per host core, belongs to the verify alone
pytest

# Run a single test file
pytest tests/unit/test_battery.py -v

# Run a specific test
pytest tests/unit/test_battery.py::TestBatteryConfigDefaults::test_default_5kwh -v

# Type checking
mypy src/solar_challenge

# Lint: ruff with the rules pyproject.toml's [tool.ruff.lint] selects; the
# verify runs it through tests/unit/test_lint.py
uv run --locked --extra dev ruff check src/solar_challenge tests

# Test coverage
pytest --cov=src/solar_challenge

# Interpreter matrix: the orchestrator verify on every admitted Python minor
# except the .python-version pin (one case per minor, ~6-10 min each)
uv run --locked --extra dev pytest -n 0 tests/interpreter_matrix

# Browser e2e suite: what the offline lane's e2e job runs after every merge,
# once it has installed the browser the locked playwright needs; the per-task
# verify never runs it. It runs serially and slows with the host's load, so give
# it at least the e2e suite step's `timeout` in dark-factory-orchestrator.yaml,
# sized per collected test as docs/orchestrator-config.md §8 says. If the tool
# running it caps a command below that, even one run in its background mode,
# start the run outside the tool's supervision, under coreutils `timeout` set to
# the e2e suite step's `timeout`, writing its output to a log file that ends
# with `exit <status>` (a run the `timeout` stops prints no pytest summary, and
# its log ends `exit 124`, or `exit 137` if the run outlives the `-k` grace),
# and read the log once that last line is there,
# e.g. `setsid nohup sh -c 'timeout -k 60 <secs> "$@"; printf "\nexit $?\n"' sh <the command below> > <log> 2>&1 &`;
# or run only the failing node-ids with the reproduce command in the Dark
# Factory section's e2e bullet
uv run --locked --extra dev --extra web --extra e2e pytest -n 0 tests/e2e -m 'not slow' -p no:cacheprovider
# A failed lane test's Playwright trace is the file its `Playwright trace`
# section names, under the main checkout's data/e2e-traces; open it with
# `uv run --locked --extra dev --extra web --extra e2e playwright show-trace <file>`.
# A local run keeps them too given
# `--tracing retain-on-failure --failure-trace-root=<a dir under /tmp>`

# PVGIS contract tests: what the offline lane's pvgis job runs after every merge;
# they check PVGIS's live response, so they need network access, and the per-task
# verify never runs them
uv run --locked --extra dev pytest -n 0 tests/integration/test_pvgis.py -p no:cacheprovider

# Tailwind rebuild: after editing tailwind.config.js, static/src/theme-tokens.json's
# tailwind section, static/src/input.css, a template or a script, rebuild
# static/dist/style.css and commit it; in a sandbox
# that cannot write ~/.npm, give npm ci `--cache /tmp/<dir>`
cd src/solar_challenge/web && npm ci && npm run build:css

# Favicon rebuild: after editing static/src/theme-tokens.json's tailwind
# primary, tailwind.config.js or build-favicon.js, rebuild
# static/dist/favicon.svg, the brand sun drawn in the theme's primary-500, and
# commit it
cd src/solar_challenge/web && npm ci && npm run build:favicon

# Stylesheet build check: what the offline lane's css-build job runs after every
# merge; it rebuilds the stylesheet and the favicon with npm and compares the
# Tailwind license texts beside them with the locked tailwindcss package's, so it
# needs npm and network access, and the per-task verify never runs it
uv run --locked --extra dev pytest -n 0 tests/css_build -p no:cacheprovider

# Newest-releases check: what the offline lane's newest-releases job runs after
# every merge (~15-20 min); it upgrades a scratch copy's uv.lock from PyPI, so it
# needs network access, and the per-task verify never runs it
uv run --locked --extra dev pytest -n 0 tests/newest_releases -p no:cacheprovider

# CLI entry point
solar-challenge --help
```

## Architecture

The source lives in `src/solar_challenge/` with a setuptools build (`pyproject.toml`). The CLI entry point is `solar_challenge.cli:app` (Typer).

### Simulation Pipeline

The simulation flows through these core modules:

1. **`location.py`** — Frozen dataclass for geographic coordinates (Bristol default: 51.45°N, 2.58°W); owns the named presets (`LOCATION_PRESETS`) and the location-string grammar, a preset name or 'lat,lon[,alt]' (`parse_location`). The CLI's `--location`, the web's request readers (`web/request_boundary.py`'s `read_location`, which reads a mapping as `scenario_blocks.parse_location_block` reads a `location:` block), the scenario builder, the home, builder and sweep templates and the assistant's trigger tools read them. A `location:` block that sets any key must set both latitude and longitude.
2. **`weather.py`** — Fetches PVGIS's TMY (v5_3) via pvlib and scales its irradiance to PVGIS's 2005-2020 mean annual GHI (`docs/tmy-irradiation-scaling.md`); caches the result to disk (MD5-keyed by location)
3. **`pv.py`** — Models PV generation using pvlib, its cells at NOCT-SAM's temperature from each module's own NOCT and efficiency (`docs/pv-cell-temperature.md`), less PVWatts v5's default system losses and the array's ageing on each array's DC power (`docs/pv-system-losses.md`); a set `module_efficiency` or `temperature_coefficient` derives the module from its template (`docs/pv-module-settings.md`); interpolates hourly output to 1-minute resolution
4. **`load.py`** — Generates household consumption profiles scaled to an annual total (the simulator's own default by household size, `OFGEM_TDCV_BY_OCCUPANTS`, unless set explicitly); stochastic mode via richardsonpy (UK CREST model, a core dependency), with a defensive fallback to the deterministic Elexon Profile Class 1 shape
5. **`battery.py`** — Tracks state of charge with configurable power limits, efficiency, and SOC constraints
6. **`flow.py`** — Per-timestep energy dispatch: self-consumption → battery charge → grid export; grid import for shortfalls
7. **`home.py`** — Orchestrates a single home simulation combining PV + Load + Battery + Weather → `SimulationResults`
8. **`fleet.py`** — `FleetRunner` is the one fleet execution value (weather provider, home simulator, `parallel`, `max_workers`), and `default_runner()` is the production one. Its one fan-out prefetches each location's weather once per call and runs homes in a `ProcessPoolExecutor`, whose workers never start as a fork of the calling process (forkserver where multiprocessing's default is fork), or in turn; a failed home is named on its own exception and the homes not yet started are cancelled. It aggregates results

### Finance & Community Layer

Built on top of simulation results; this is the board-facing decision layer:

- `finance.py` — Per-householder bills, fleet bill distributions, the home ledger and cash-flow maths
- `projection.py` — the multi-year projection, project economics and cost-recovery solve, above finance (`scenario_fleet` resolves a scenario's homes and window once)
- `optimize.py` — Discrete install-config sweeps ranked by cost recovery
- `scenario_knobs.py` — the settings a sweep or a sensitivity axis varies: each a named `Knob` whose `apply` is its one pure `ScenarioConfig` edit and whose `target` declares which part of the scenario it edits (`KNOBS`), one alias table (`ALIASES`) and `knob_named`, which resolves either; above `config`, below `optimize` and the CLI
- `flex.py` / `gridservices.py` — Flexibility value model and grid-services event-window pricing
- `event_schedule.py` — says when grid-services events can fall (`EventWindow`, `DEFAULT_EVENT_WINDOWS`) and draws a period's event days (`drawn_event_days`), below `gridservices.py`, which prices them
- `community.py` — Post-hoc peer-to-peer community netting over `FleetResults` (homes are not re-simulated)
- `board_report.py` — the board's markdown reports, `finance run`'s finance report and `optimize configs`' config ranking, with one binding-label table and one formatter set

### Configuration System (`scenario_blocks.py`, `fleet_distribution.py`, `config.py`)

The scenario grammar is three modules that import in one direction, at any scope: `errors`, `number_fields` ← `scenario_blocks.py` ← `fleet_distribution.py` ← `config.py`. `tests/unit/test_import_structure.py` guards it, and also fails when a grammar module imports a `simulate_*` runner or defines a dataclass of `dispatch.py`, or when src or tests import a grammar name from a module that does not define it, or an underscore name from a grammar module (no re-export, no shim).
- **`config.py`** — Whole scenario, fleet and community documents: `ScenarioConfig`, a complete simulation specification whose period is a one-minute `timebase.SimulationWindow`; the document loaders (`load_config`, `load_scenarios`, `load_home_config`, `load_fleet_config`, `parse_sweep_fleet_configs`, `load_community_config`); and `${VAR}` substitution in config files (`substitute_config_variables`), with `config_variables` naming the variables a document's placeholders hold
- **`fleet_distribution.py`** — The `fleet_distribution:` grammar and the homes it generates: the distribution types for fleet diversity (`WeightedDiscreteDistribution`, `NormalDistribution`, `UniformDistribution`, `ShuffledPoolDistribution`, `ProportionalDistribution`); `SweepSpec`, a sweep's points from `min` to `max` in `steps`, geometric or linear, given as a `proportional_to` multiplier of `type: sweep` at one of the fields `SWEEP_PLACEMENTS` holds, and the sweep's expansion into one fleet per point (`detect_sweep_spec`, `expand_sweep_configs`); `FleetDistributionConfig`, which `parse_fleet_distribution_config` reads; and `generate_homes_from_distribution()`, which draws heterogeneous home configs from it
- **`scenario_blocks.py`** — The block readers, each reading one block of a scenario file into a value of a domain module, naming the block's path (`parse_home_block`, `parse_location_block`, `parse_tariff_config`, `parse_finance_config` and the rest)
- **Component block tables** — `scenario_blocks.py`'s `PV_BLOCK`, `BATTERY_BLOCK`, `LOAD_BLOCK`, `HEAT_PUMP_BLOCK`, `EV_BLOCK` and `LOCATION_BLOCK` hold each block's keys in field order, the fields with no YAML form, sub-blocks and when-omitted values, and its fleet rows: the keys a `fleet_distribution:` block draws or sets, each with its `FieldKind`, in draw order (`fleet`), the reason for each key it leaves out (`not_in_fleet`) and the field whose null draw means no such component (`presence`). The fleet grammar's parser and `generate_homes_from_distribution` read those rows. A new dataclass field is placed in its table's `keys` or `outside_grammar`, and in its `fleet` or `not_in_fleet`; `tests/unit/config/test_component_blocks.py` (T1) fails until it is
- **`scenario_writer.py`** — Writes HomeConfigs back as scenario YAML, the inverse of scenario_blocks.py's readers; both read scenario_blocks.py's component block tables, so a field's key is declared once

### CLI (`cli/`)

Typer-based; subcommand groups are registered in `cli/main.py` (run `solar-challenge --help` for the authoritative list).

`fleet sweep` sweeps one axis. `--param NAME` resolves NAME through `scenario_knobs`' registry (`knob_named`) first, then as the document's `${NAME}`, refusing a name with both readings or neither, and a knob whose `target` is not `KnobTarget.HOMES`, since every point would simulate the same fleet; without `--param`, it sweeps the YAML sweep at a `fleet_distribution.SWEEP_PLACEMENTS` field. `SweepSpec` generates every axis's points, each named `<axis label>=<value>` and written to `<axis label>_<value>.csv`, the value at four decimals, or the fewest more that tell the points apart (`config.sweep_value_labels`).

### Output & Validation

- `output.py` — per-run output: CSV export, the markdown summary and community reports, seasonal and period aggregation
- `validation.py` — Energy balance checks, generation/consumption sanity validation

## Key Patterns

- **Frozen dataclasses** throughout for immutability (config objects, Location, etc.)
- **Validation in `__post_init__`** — Domain constraints enforced at construction time
- **mypy strict mode** enabled; a third-party package that ships no types mypy can read is listed in `pyproject.toml`'s `ignore_missing_imports` override, never suppressed per import (`docs/type-check.md` says why scipy is there rather than scipy-stubs)
- **pytest deprecations are errors** — `filterwarnings` in `pyproject.toml` turns every `PytestDeprecationWarning` into an error in every run, so the suite keeps running on the pytest releases the `dev` extra's range admits (`tests/unit/test_pytest_deprecations_are_errors.py` says why). Fix the use the message names, e.g. parametrize over a list or tuple, not an iterator; if the use is in a plugin's code, raise that plugin's floor to a release without it. Do not filter the warning out. A pytest newer than `uv.lock`'s can flag a use the locked one passes.
- **Deprecated calls from solar_challenge and its tests are errors** — `filterwarnings` in `pyproject.toml` also turns every `DeprecationWarning` attributed to a `solar_challenge` module, or to one of the test suite's own `tests.*` modules, into an error. That includes pandas' `Pandas4Warning`, so the newest-releases lane fails at, and names, each call site a coming release removes (`tests/unit/test_deprecated_calls_from_solar_challenge_and_its_tests_are_errors.py` says why). Fix the call the error's traceback names, as its message says. Do not filter the warning out. A dependency's own deprecated calls, such as pvlib's on pandas 3.1, stay warnings.
- **The verify runs the suite in parallel** — the verify's test command in `dark-factory-orchestrator.yaml` passes `-n auto --dist loadgroup`, so the verify, and the lanes that re-run its suite, run it on pytest-xdist workers; in the verify, `verify_env`'s `PYTEST_XDIST_AUTO_NUM_WORKERS` caps what `auto` takes. pyproject's addopts pass no `-n`, so an agent's or an ad-hoc run is serial by default; pass `-n 4` by hand to spread one over four workers, never `-n auto`, which takes a worker per core of the shared host (`docs/orchestrator-config.md` §4 says why). Since the verify runs it on workers, a test shares nothing another test writes: it writes under its own `tmp_path` and binds its servers to port 0. Every session keeps its numbered temp dirs under `solar-challenge-pytest-<uid>` in the temp directory (`tests/_project_temp_root.py`), not under the `pytest-of-<user>` root other projects' runs share, unless `PYTEST_DEBUG_TEMPROOT` or `--basetemp` names another. `@pytest.mark.xdist_group(<what it shares>)` runs every test of that name on one worker under `--dist loadgroup` (`tests/unit/test_parallel_suite.py::test_dist_loadgroup_runs_the_tests_of_an_xdist_group_on_one_worker`). A fixture that must be built once per run, whichever workers run its tests, builds its directory with `tests/_once_per_run.py`'s `built_once` at `run_shared_path`, as `tests/integration/test_external_install.py`'s wheel and consumer environment do. A pytest session a test not marked slow starts resolves `-n auto` to no workers, since `tests/conftest.py` sets `PYTEST_XDIST_AUTO_NUM_WORKERS=0` for it, so pass `-n 1` to test a worker, as `tests/unit/test_parallel_suite.py` does; a slow test's sessions keep the count `-n auto` resolves to, so the lanes run the verify suite as the verify does. A session that names `tests/e2e` (the directory, a file or a node-id under it) is the other exception: `tests/e2e/conftest.py` resolves `-n auto` to no workers, so it runs in pytest's own process unless the command passes an explicit `-n N` (`tests/unit/test_e2e_suite_runs_serially.py::test_the_e2e_suite_runs_in_its_sessions_own_process_when_its_command_passes_n_auto`). No process of the suite, serial or a worker, holds `COLUMNS` or `LINES`, and no child a test starts inherits them. To reproduce a red as dark-factory's serial recovery runs it, pass `-p no:xdist -o addopts='-v --tb=short'`.
- **Floors are the lock** — every requirement in `pyproject.toml`'s `[project].dependencies` and extras declares `name>=<the version uv.lock pins>`, so a consumer that re-locks gets at least the releases this repo tests; `tests/unit/test_dependency_floors.py` fails otherwise, naming the requirement, its table, the locked version and the fix. A dependency edit declares its floor at the version `uv lock` picks, in the same change: `uv add <dist>` (with `--optional <extra>` for an extra) writes such a floor itself (probed offline with uv 0.11.6). After a re-lock moves a dependency (e.g. `uv lock --upgrade-package <dist>`), raise its floor to the new pin and run `uv lock` again, which then changes only the specifier. `[build-system].requires` is outside the rule, because `uv.lock` does not lock build requirements.
- **Release notes are one file per task** — a change merged since the last tag that alters the frozen public surface, or what a public name returns, writes `docs/unreleased/<doc>/<task id>.md`, never a paragraph in a doc, and a task that writes one declares that file, not the doc, in `metadata.files`, so note writers never share a file lock; the rule is in `docs/domain-library-consumption.md`, *Changes merged since the last tag*, and `tests/unit/test_unreleased_notes.py` enforces the layout
- **Reproducible simulations** via per-home seeding (seed parameter in configs)
- **Scenario files** in `scenarios/` (YAML) — e.g., `bristol-phase1.yaml` defines a 100-home fleet
- **Offline fast tests** — `tests/conftest.py` runs every test not marked `slow` offline, the e2e suite's included, with every fixture it sets up or tears down, whatever its scope: a lookup or connection off the machine fails the test, naming the destination. So does an HTTP(S) request from a child process the test starts: the guard points the child's proxy variables at a refusing proxy on this machine and leaves only this machine in `NO_PROXY`, and uv, curl, and Python's requests and urllib honour those variables. `default_weather()` reads the test's own empty `weather_cache` fixture, in the test and in a child process that inherits its environment, since the window names its directory in `SOLAR_CHALLENGE_WEATHER_CACHE_DIR`; seed it with `weather_cache.put(synthetic_june_weather(day), "tmy", location)`, or pass `simulate_home` a `weather` provider. A test that needs Bristol's real TMY reads the PVGIS one committed under `tests/fixtures/weather_cache` with `tests/_committed_weather_cache.py`'s `committed_bristol_tmy()`, as `tests/integration/test_pv_performance_ratio.py` does; the lane's `pvgis` job checks that it is still PVGIS's live TMY. In `tests/e2e`, the live server's jobs read the weather cache that `tests/e2e/conftest.py`'s `live_server_weather` returns, through the `PvgisTmy` the session app's runner is given: `synthetic_tmy()` at every `LOCATION_PRESETS` location, so a job at any other site still reaches the network and fails its test. Mark a test `slow` only if it needs a live service: PVGIS; PyPI, from which each interpreter-matrix case provisions its interpreter's environment; the npm registry, from which the css-build check installs Tailwind; or the Anthropic API, which `tests/unit/web_assistant/test_chat.py::TestChatLiveSmoke` posts to through the assistant's chat endpoint. The per-task verify never runs a slow test, so each must run in an offline-lane job's suite or be listed, with the service it needs, in `tests/unit/test_offline_lane_contracts.py`'s `SLOW_TESTS_NO_LANE_JOB_RUNS`; otherwise `tests/unit/test_offline_lane_contracts.py::test_every_slow_test_runs_in_a_lane_job_or_is_listed_as_one_no_lane_job_runs` fails. Run a uv command that resolves from the package index with `UV_OFFLINE=1`, reading the index from uv's cache, as `tests/unit/test_stale_uv_lock.py` and the wheel build in `tests/integration/test_external_install.py` do. A test that needs third-party packages installed takes them from `uv.lock`, with `uv sync --locked` into a temporary `UV_PROJECT_ENVIRONMENT`, as `tests/integration/test_external_install.py`'s consumer environment does: the verify's own locked sync has already cached every wheel the lock pins, while an offline resolution of requirement ranges reads only the index pages some earlier online resolution left in uv's cache. When that cache is cold, newly cleaned or behind a dependency change, run `uv lock --dry-run --refresh` once with network access for the stale-lock probes; for the external install's wheel build, or for a uv probe that needs a wheel the cache lacks (e.g. a dependency new to the `e2e` extra), run the failing uv command once with network access.

## Optional Dependencies

See `[project.optional-dependencies]` in `pyproject.toml` for the authoritative list. `richardsonpy` is a core dependency (the `stochastic` extra is an empty back-compat alias). The `web` extra covers the dashboard and its assistant; `e2e` covers the Playwright browser suite.

## Dark Factory

This project is a dark-factory orchestrator target (onboarded via `factory-init`).

- **Canonical `project_id`: `solar_challenge`** — the directory name is
  hyphenated (`solar-challenge`) but the canonical id uses underscores.
  Always use this exact id for fused-memory writes and task operations; the
  dashboard may display the hyphenated form.
- Route **all** task operations through the **fused-memory MCP** with
  `project_root: "/home/leo/src/solar-challenge"` — never edit task state
  directly.
- Write-tag memory operations with `project_id: "solar_challenge"` and a
  descriptive `agent_id`.
- Config lives at the repo root: `dark-factory-orchestrator.yaml` (+ `.mcp.json`, `.envrc`).
  Escalation MCP runs on port **8106**; fused-memory is shared on 8002.
  The reason for each of its settings is in `docs/orchestrator-config.md`.
- Orchestrator verify uses `uv run --locked --extra dev …` (worktree-safe; the
  local `venv/` is not present inside task worktrees). Every uv command the
  orchestrator runs, verify and offline lane alike, passes `--locked`, so it
  refuses a `uv.lock` that `pyproject.toml` has outgrown instead of silently
  re-locking it. A dependency edit to `pyproject.toml` must commit its `uv lock`
  re-lock in the same change, or verify fails with uv's "The lockfile at
  `uv.lock` needs to be updated" error.
- Merge and task verifies may run on `leo-laptop` (the host comes from
  Dark Factory's private roster file, not this repo; `verify_host_policy` and
  the `verify_task_*` keys in `dark-factory-orchestrator.yaml` govern its use):
  a merge verify there first, and on this
  workstation when the laptop is busy, benched or unreachable; a task verify on
  whichever host grants it a turn first. A red whose runner is `laptop`, and
  which does not reproduce here, may come from the laptop's environment. A
  merge verify's runner is in its `merge_verify` event; a task verify's is in
  its `workflow_verify` event and its dispatch record, beside its verify logs.
  A task sees a laptop red only when `verify_task_remote_red_confirms_locally`
  is off: while it is on, the red re-runs here and the task gets this
  workstation's verdict. `docs/laptop-merge-verify.md` §5 says how to read and
  reproduce such a red. `docs/laptop-merge-verify.md` §6 says how to send merge
  or task verifies back to this host.
- An offline-lane job whose suite needs a live service declares, as its
  `outage_probe` in `dark-factory-orchestrator.yaml`, `scripts/outage_probe.py`
  naming that service; the script's docstring says what counts as an outage and
  what each service is asked. After a red run the lane runs the probe. When it
  reports an outage, the lane raises one escalation naming the service instead
  of filing a fix task, and closes it once the probe passes again. Check a
  service as the lane does with
  `uv run --locked --extra dev python scripts/outage_probe.py <service>`, whose
  `--help` lists the services.
- After every merge, the offline lane re-runs the verify suite on each admitted
  Python minor other than the pin (`tests/interpreter_matrix`). A fix task it
  files names the interpreter in its failing node-id, e.g.
  `tests/interpreter_matrix/test_verify_suite.py::test_verify_suite_passes_on_python[3.14]`;
  reproduce it by running that node-id. A red case's failure message, in the
  pass's `detect.log` under the main checkout's
  `data/orchestrator/offline-lane/interpreter-matrix/`, carries the inner verify
  run's ERRORS and FAILURES sections, each failing test's traceback and captured
  output, ahead of the tail of its output: read it before re-running the case.
  Its outage probe asks PyPI
  (`scripts/outage_probe.py pypi`), whose files a case's locked sync downloads
  whenever `uv.lock` changes. If uv could not download from PyPI, retry later
  before changing code.
- The lane's `e2e` job runs the non-slow Playwright suite after every merge. A
  fix task it files names the failing e2e node-ids, e.g.
  `tests/e2e/test_history.py::<test>[chromium]`, or `e2e::unconfirmable` when
  the red run printed no failing node-id (it hit the job's `timeout`, its
  browser install failed, or pytest could not start, e.g. uv refused a stale
  `uv.lock`). Reproduce with
  `uv run --locked --extra dev --extra web --extra e2e pytest -n 0 <node-id> -p no:cacheprovider`.
  An e2e test that fails after Chromium failed one of its requests with
  `net::ERR_NETWORK_CHANGED` runs once more and shows as `RERUN`;
  `docs/e2e-network-change-reruns.md` says why.
  A red pass keeps each failed test's Playwright trace under the main
  checkout's `data/e2e-traces`, at the path its `Playwright trace` section
  names; open it with
  `uv run --locked --extra dev --extra web --extra e2e playwright show-trace <file>`.
  The browser comes from `~/.cache/ms-playwright`, which the sandbox cannot
  write, so the playwright locked in `uv.lock` must match an installed
  chromium-headless-shell. This shows the revision it needs:
  `uv run --extra e2e playwright install --dry-run chromium-headless-shell`.
  Installing it (the same command without `--dry-run`) has to happen outside
  the sandbox. The lane job installs that browser before its suite, so neither
  another project's `playwright install` nor a `uv.lock` move of playwright
  turns the lane red (`docs/orchestrator-config.md` says why). An
  `e2e::unconfirmable` whose install could not reach playwright's download host
  was an outage: retry later before changing code. If e2e tests
  ERROR at setup in a sandboxed session with
  `Executable doesn't exist at ~/.cache/ms-playwright/chromium_headless_shell-<revision>/...`,
  that install is still the whole fix, run in the main checkout, whose `.venv`
  lasts: no code change.
- The lane's `pvgis` job runs `tests/integration/test_pvgis.py`, the PVGIS
  contract tests, after every merge. They check PVGIS's live response, never a
  cached TMY, so a change in PVGIS's or pvlib's response turns the lane red.
  Its outage probe asks PVGIS (`scripts/outage_probe.py pvgis`). A
  fix task it files names `tests/integration/test_pvgis.py` node-ids, or `pvgis::unconfirmable`
  when the red run printed no failing node-id (it hit the job's `timeout`, or
  pytest could not start, e.g. uv refused a stale `uv.lock`). Reproduce with
  `uv run --locked --extra dev pytest -n 0 <node-id> -p no:cacheprovider`. The
  failure line a fix task quotes is the traceback's first: for a request PVGIS
  refused, pvlib's JSONDecodeError on PVGIS's HTML error page. The HTTP status
  is at the end of the traceback, in the pass's `detect.log` under the main
  checkout's `data/orchestrator/offline-lane/pvgis/`. A JSONDecodeError with no
  HTTPError beneath it may be the page a redirect led to; `curl -sI` on the tmy
  URL tells which. A redirect to the JRC's temporary-unavailability page is its
  maintenance, an outage the probe reports. With no redirect, PVGIS answered at
  the URL asked, so a body there that is not JSON is a change in its response,
  which the bullet's last sentence covers. If the named tests pass, the red was
  a PVGIS outage that outlasted the run and its confirm re-run; it needs no
  code change. If every test ERRORs at setup of `bristol_tmy` and the probe
  reports an outage, PVGIS is still out of reach: retry later before changing
  code. Any other failure means PVGIS's response, or pvlib's mapping of it, has
  changed.
- The lane's `css-build` job rebuilds the web package's `static/dist/style.css`
  from the committed sources and `package-lock.json` in a scratch copy, and
  fails when the committed file differs. Tailwind scans the raw text of
  templates and `static/js`, so an edit there can change the build too. Its
  outage probe asks the npm registry (`scripts/outage_probe.py npm`), from
  which `npm ci` installs every tarball `package-lock.json` resolves. If npm
  could not reach the registry, retry later before changing code. A fix
  task it files names
  `tests/css_build/test_dist_style_css.py::test_dist_style_css_matches_a_fresh_build_of_its_sources`,
  or `css-build::unconfirmable` when the red run printed no failing node-id (it
  hit the job's `timeout`, or pytest could not start). The fix is the Tailwind
  rebuild in Commands, then a commit of the stylesheet. The job also rebuilds
  `static/dist/favicon.svg`, which `build-favicon.js` draws in the theme's
  primary-500, and fails when the committed favicon differs. A fix task for
  that names
  `tests/css_build/test_dist_style_css.py::test_dist_favicon_svg_matches_a_fresh_build_of_its_sources`.
  The fix is the favicon rebuild in Commands, then a commit of the favicon. The
  job also fails when a license text beside the stylesheet in `static/dist` is
  not byte for byte the file of the locked tailwindcss package that
  `tests/_tailwindcss_license_copies.py` names for it. A fix task for that names
  `tests/css_build/test_dist_style_css.py::test_dist_license_text_matches_the_locked_tailwindcss_package[<file>]`,
  `<file>` being the stale copy. The fix is the `cp` its failure message gives,
  from `node_modules/tailwindcss` after `npm ci` in `src/solar_challenge/web`,
  then a commit of the copy. Reproduce with
  `uv run --locked --extra dev pytest -n 0 <node-id> -p no:cacheprovider`. To change
  the Tailwind version, run `npm install tailwindcss@<version>`, which rewrites
  `package-lock.json`, then rebuild and copy each license text from the new
  `node_modules/tailwindcss`.
- The lane's `newest-releases` job re-runs the verify suite in a scratch copy
  of the tree whose `uv.lock` is upgraded to the newest releases
  `pyproject.toml`'s ranges admit, the releases a consumer that re-locks
  installs. A red there usually comes from an upstream release, not from the
  merged commit in the fix task's suspect range. Its outage probe asks PyPI
  (`scripts/outage_probe.py pypi`). A fix task it files names
  `tests/newest_releases/test_verify_suite_on_newest_releases.py::test_verify_suite_passes_on_the_newest_releases_the_dependency_ranges_admit`,
  or `newest-releases::unconfirmable` when the red run printed no failing
  node-id (pytest could not start, e.g. uv refused a stale `uv.lock`). Its
  failure message, in the pass's `detect.log` under the main checkout's
  `data/orchestrator/offline-lane/newest-releases/`, lists the releases
  `uv lock --upgrade` moved, then the inner run's ERRORS and FAILURES sections,
  then the tail of its output, which names the failing tests. If it moved none,
  the message says so: the red then comes
  from the tree, not from an upstream release. Make the code or the test work
  on both the locked and the new release; bound that dependency's range in
  `pyproject.toml`, committing the `uv lock` re-lock with it, only when the
  release itself is broken. A re-lock that moves a direct dependency raises
  that dependency's floor to its new pin in the same change, as the "Floors
  are the lock" bullet in Key Patterns says; the lane deselects the floor
  test, whose rule its upgraded copy breaks by design. Fix a pytest
  deprecation error as the "pytest
  deprecations are errors" bullet in Key Patterns says, and a
  `DeprecationWarning` raised from a `solar_challenge` or `tests` module as the
  "Deprecated calls from solar_challenge and its tests are errors" bullet there says. If uv could not reach
  PyPI, retry later before changing code. Reproduce with the newest-releases
  check in Commands; to iterate on one failing test, overlay its one new
  release on the locked environment:
  `uv run --locked --extra dev --extra web --with '<dist>==<new version>' pytest -n 0 <node-id> -p no:cacheprovider`.
