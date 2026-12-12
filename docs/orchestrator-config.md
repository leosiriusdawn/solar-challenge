# Orchestrator Configuration: Why Each Setting Is Set

**Config:** [`dark-factory-orchestrator.yaml`](../dark-factory-orchestrator.yaml)

---

## 1. Purpose

`dark-factory-orchestrator.yaml` is configuration, so it carries values and at most a one-line
comment per block. This document holds the reason for each setting. The package defaults
live in dark-factory's `orchestrator/defaults.yaml`; the yaml overrides only what is
project-specific.

It holds no measured durations. A measurement goes stale with the host and the suite, and a
timeout is sized against a bound, not against one run. Where a setting depends on another,
the relation is stated here and the numbers are read from the yaml.

[`CLAUDE.md`](../CLAUDE.md)'s "Dark Factory" section says how to triage a red each offline-lane
job files and how to reproduce it; this document does not restate it.

## 2. Cost Ceiling (`orch_daily_cost_ceiling_usd`)

The package default is a pre-failover backstop. It trips during normal operation now that
per-account Max caps are the real spend governor: spend here is notional, imputed across
flat-rate Max subscription accounts, not metered API billing. Left at the default, the
scheduler pauses itself on architect-heavy days, a false positive. The value mirrors
dark-factory's own `config.yaml`, where it effectively disables the ceiling.

## 3. `fused_memory` and `escalation`

One fused-memory server serves every project, so only `project_id` is per-project and the
URL is shared. The escalation MCP server has a port of its own per project, and it must match
`.mcp.json`, so interactive sessions and the orchestrator share one escalation server.

## 4. Verify Commands (Test, Lint and Type Check)

The commands run inside a fresh git worktree, so they may use nothing that is not committed.
The project is editable-installed into a local, gitignored `venv/` that a worktree lacks, so
each command is a `uv run`, which resolves the pyproject dependencies into an ephemeral
per-worktree `.venv`.

- **`--locked`.** Every `uv run` here and in the offline-lane commands passes it, so uv refuses
  a `uv.lock` that `pyproject.toml` has outgrown, with an error naming the fix (`uv lock`),
  instead of silently re-locking in the worktree. That silent re-lock once let a commit that
  forgot `uv lock` pass verify and merge its stale lock. `tests/unit/test_stale_uv_lock.py`
  guards this.
- **`-m 'not slow'`.** Slow tests need a live service (PVGIS, PyPI, npm, the Anthropic API),
  which does not belong in a per-task verify loop. They run in the offline lane instead (§8),
  and `tests/unit/test_offline_lane_contracts.py` checks that each does, unless it lists the
  test as needing a service no lane job runs it against.
- **`--ignore=tests/e2e`.** The Playwright suite is likewise out of the per-task verify; the
  offline lane's `e2e` job runs it after every merge. The `--ignore` also keeps it out of
  collection on a task tree whose `collect_ignore` predates e2e, because dark-factory runs
  main's test command on each task's tree.
- **`--extra web`.** Every test module that needs the `web` extra calls `pytest.importorskip`,
  so without the extra those modules skip rather than fail, and the verify passes while
  silently losing their coverage. `tests/unit/test_per_task_verify.py` guards this. The
  type-check command takes the extra so `web/*` modules type-check against their real
  dependencies.
- **`-n auto --dist loadgroup`.** The test command runs the suite on pytest-xdist workers,
  `--dist loadgroup` asking for the tests that share an `xdist_group` on one worker (CLAUDE.md's
  parallel-suite bullet says whether it does). The interpreter-matrix and newest-releases lanes
  run the same command verbatim. The flags live in the test command, not in pyproject's addopts,
  so an agent's or a person's pytest run stays serial: under addopts, every run rooted at the
  repo took a worker per host core (2026-11-24: load ~300 on 32 cores; task 1683, as
  solar-challenge-platform's task 1723 chose before it). `verify_env`'s
  `PYTEST_XDIST_AUTO_NUM_WORKERS` caps what `auto` takes in the verify, and a reload applies it
  with no restart; `verify_env` does not reach agents' own runs. dark-factory's serial recovery
  strips `-n` and `--dist` from the command before it adds `-p no:xdist`, and its admission `-n`
  knob (`verify_admission_pytest_n`) is left at its no-op default, so neither adds a second
  `-n`. The test command is restart tier: a reload reports it under `restart_required`, and the
  orchestrator runs its old command until it restarts.
- **`lint_command: "true"`.** A no-op: the lint runs in the test suite. `docs/lint-gate.md`
  says why.

`CLAUDE.md`'s "Offline fast tests" and "Floors are the lock" bullets say what the suite
assumes of the environment.

## 5. The Verify Timeout (`verify_command_timeout_secs`)

The warm per-command timeout that task verifies and the main-tip sweep run under. It is
restart-tier: it takes effect at the next orchestrator restart.

A task verify that only times out is rerun `verify_timeout_retries` times (dark-factory's
default, not overridden here), so it fails after `verify_timeout_retries + 1` timeouts. A hung
task verify therefore costs that many times the timeout before it fails.

## 6. Cgroup Scope (`verify_use_cgroup_scope`)

Verify legs run in `df-verify-<project>-*.scope` systemd units, each weighted by its role
(merge, task, background) through dark-factory's `verify_cgroup_cpu_weight_*` settings; the
weights are read there, not copied here. Without the scope, this project's task verifies
share the service unit's CPU weight with its agents and out-weigh other projects' task legs.
The flag is restart-tier; the weights are hot-reloadable.

Source: dark-factory `plans/verify-rate-improvement-2026-10-09/MEMO.md`, item 14.

## 7. Remote Verify Runners

`verify_host_policy`, `verify_drift_check_every_n_lands`,
`verify_cross_check_remote_green`, `verify_env_probes`, `verify_task_host_policy`,
`verify_task_remote_red_confirms_locally` and `verify_task_remote_cross_check_every_n` are
explained in `docs/laptop-merge-verify.md`: why merge verifies run on `leo-laptop` first and
here when the laptop is busy, benched or unreachable, which task verifies may run on the laptop
and how their laptop verdicts are checked here, what lives on the laptop, what the env probes
compare, which keys take effect when, and how to roll back. The remote verify host itself is not
declared in this yaml: Dark Factory reads it from a private roster file outside the repo (its
`SETUP.md` §12).

## 8. `git` and the Offline Lane

`main_branch`, `branch_prefix`, `remote` and `worktree_dir` are the branch layout.

After every merge to main the offline lane runs each `offline_lane_commands` job in order, off
the merge path at idle priority. It never gates a merge. A confirmed red files a fix task
naming the failing node-ids, unless the job's `outage_probe` reports an outage, which is
escalated instead. Each job whose suite needs a live service declares `scripts/outage_probe.py`,
naming that service, as its `outage_probe`; the script defines what counts as an outage.
`outage_probe_timeout_secs` is pinned beside each probe, not left to dark-factory's default,
because the probe's request timeout is sized to fit it. Each probe runs as
`uv run --locked --extra dev`, since the script needs requests from the dev extra and
`solar_challenge` for the PVGIS request, so it starts only once uv has synced the job's
environment. If PyPI is out of reach while `uv.lock` pins a file this host's uv cache lacks,
the job's own sync fails, and so does the probe's: the lane reads a broken probe, so the red
goes to its confirm and is filed, with a broken-probe escalation beside it.

Each job passes `-n 0`, so its suite runs serially even if pyproject's addopts, or a
`PYTEST_ADDOPTS` the lane inherits, ask for workers, as
`tests/unit/test_offline_lane_contracts.py` checks. On a worker per core, each worker
would repeat its suite's module-scoped work, which asks a live service or builds (pvgis' TMY,
css-build's `npm ci`), the interpreter-matrix cases would run at once, each a verify over every
core, and each e2e worker would start its own live server and Chromium. No e2e test needs
another's session state, so the suite passes when split over workers, by test or by file. But
on a loaded host the workers' pages starve one another past their `Page.goto` and `expect`
waits, and a small count does not avoid it (task 1540 measured four workers). A serial run
flakes on a loaded host too, and the lane files each failure its serial confirm clears as flake
debt, so the e2e job stays serial until a worker count is shown to flake no more than a serial
run does. The e2e suite also enforces serial runs itself, as
`tests/unit/test_e2e_suite_runs_serially.py` checks: `tests/e2e/conftest.py` resolves `-n auto`
to no workers, so even a command that passes `-n auto` runs it serially.

Each job gives an option's value in the option's own word, `--option=value`, wherever a word of
its own would name a path outside its worktree, as `tests/unit/test_offline_lane_contracts.py`
checks. pytest chooses its rootdir and ini file from the words it reads as paths before
`tests/e2e/conftest.py` or a plugin registers its options, so it reads the value of such an
option, given as a word of its own, as a path. Once that path is an existing directory outside
the worktree, the rootdir moves to the common ancestor of the two: for the lane's
`_offline-deep` worktree and a path in the main checkout, the main checkout. The run then reads
the main checkout's `pyproject.toml`, and every node id starts `.worktrees/_offline-deep/`,
which no reproduce command finds. It happened: once the e2e job's first red pass created
`data/e2e-traces` (2026-12-04), the interpreter-matrix lane went red (task 1819).

- **`interpreter-matrix`.** The verify suite on each Python minor `requires-python` admits,
  except the `.python-version` pin. Its probe asks PyPI, whose files a case's locked sync
  downloads whenever `uv.lock` changes.
- **`e2e`.** The non-slow Playwright suite. Its command first installs the
  chromium-headless-shell the locked playwright needs, then runs the suite, both through
  `uv run` with the same options, so they share one environment and the install is the suite's
  own playwright. Playwright's install deletes every browser in `~/.cache/ms-playwright` that no
  still-present install registered, and the environments this project's runs register one from
  are temporary: a task worktree's `.venv`, and the lane's, which its reset deletes before every
  pass. So another project's install could delete ours, and a `uv.lock` move of playwright
  needs a revision nobody has installed. The lane is the one runner of the suite that may write
  that cache and reach the download host. When the browser is present the install downloads
  nothing, and `PLAYWRIGHT_SKIP_BROWSER_GC=1` stops it deleting other installs' browsers in
  turn. `LaneCommand` has no timeout field and the lane is single-flight, so without the
  `timeout` prefix on each step a hung download or browser run would stall every later lane
  run. Each prefix is sized as a generous multiple of its step's run, not at the run. The suite
  step runs its tests serially, at the lane's idle priority, so its run grows with the host's
  load as well as with the suite. Its `timeout` gives each test it collects the per-test budget
  `tests/_e2e_serial_budget.py` states, and `tests/unit/test_e2e_lane.py` fails the per-task
  verify once the suite outgrows the bound, rather than the lane killing a green run before
  pytest reports. That budget follows the slowest pace a lane pass has been measured at, with
  headroom, not a typical pace (task 1569 measured the lane's own passes), because a serial run
  slows steeply as the host's load rises: a budget below the pace the lane meets would let the
  suite outgrow the bound while that test stays green. The same budget bounds the pytest
  session `tests/e2e/test_failure_traces.py` starts in the lane. No check compares a lane
  pass's pace with the budget. A
  pass slower than the budget that still ends inside the bound raises nothing, so a slower pace
  first shows when the step's `timeout` kills passes and the lane files a task for them that
  names no test. Whoever triages that task reads each pass's pace from the record directories
  it names, as task 1570's triage did. A pace slower than the budget is the cue to raise the
  budget and the step's `timeout` together. A raised `timeout` reaches the running lane only
  when the orchestrator reloads its config. Only a missing browser sends the install to the
  download host, and an outage there fails it, which the lane files as `e2e::unconfirmable`: the
  job declares no outage probe, since its suite needs no live service. The lane contract probes
  collect only the suite step (`tests/_lane_collection.py::collect_lane_job`), so no verify runs
  the install, and `tests/unit/test_e2e_lane.py` checks that the job keeps it.
  The suite step passes `--tracing retain-on-failure`, and its `--failure-trace-root=<dir>` names a
  directory under the main checkout's git-ignored `data/`, `data/e2e-traces`, so each pytest
  session keeps the Playwright trace of each failed test in a directory of its own,
  `<root>/<UTC start>Z-<pid>/<test slug>/trace.zip`, and a page load's timeout shows where its
  time went. The detect run and a confirm re-run are separate sessions, each naming its
  directory in the header of its own log (`detect.log`, `confirm.log`), and each failed test's
  `Playwright trace` section names the test's directory. The traces stay out of the lane's
  worktree, whose reset deletes untracked files before every pass, and out of pytest-playwright's
  `--output`, which it wipes at every session start. They stay out of
  `data/orchestrator/offline-lane` too, where dark-factory's record store reads every
  subdirectory as a lane job's records. Nothing prunes `data/e2e-traces`, so a red pass's traces
  outlive its 60-day pass record. Open one with
  `uv run --locked --extra dev --extra web --extra e2e playwright show-trace <file>`.
  `tests/unit/test_e2e_lane.py` pins the two options, and `tests/e2e/test_failure_traces.py`
  checks with real Playwright that a failing test leaves exactly one trace and a passing one none.
- **`pvgis`.** The PVGIS contract tests, `tests/integration/test_pvgis.py`. They check PVGIS's
  live TMY, so a change in PVGIS or pvlib is seen and an outage is never a silent green. One of
  them also checks that the Bristol TMY committed under `tests/fixtures/weather_cache`, which
  the per-task verify's yield guard `tests/integration/test_pv_performance_ratio.py` reads, is
  still PVGIS's live one, so that copy cannot go stale unseen. Its probe asks PVGIS. The
  `timeout` prefix caps a hung request.
- **`css-build`.** Rebuilds `static/dist/style.css` in a scratch copy from the committed sources
  and `package-lock.json` (`tests/css_build`), and goes red when the committed file differs,
  for example after an unrebuilt `tailwind.config.js` edit, or when the Tailwind license texts
  beside it are not the locked tailwindcss package's. It also rebuilds `static/dist/favicon.svg`,
  which `build-favicon.js` draws in the theme's primary-500, and goes red when the committed
  favicon differs, for example after an accent edit in `static/src/theme-tokens.json` committed
  without `npm run build:favicon`. It needs npm and
  `registry.npmjs.org`, which its probe asks. The `timeout` prefix caps a hung run.
- **`newest-releases`.** Re-runs the verify suite in a scratch copy whose `uv.lock` is upgraded
  to the newest releases `pyproject.toml`'s ranges admit (`tests/newest_releases`), the
  releases a consumer that re-locks installs, so an upstream release that breaks this code
  files a fix task. It needs PyPI, which its probe asks. Like `interpreter-matrix` it has no
  `timeout` prefix: the suite's budget of 7200 s of its own time (`tests/_verify_suite.py`,
  `tests/_own_time.py`) bounds a hang. A hang whose processes are blocked fails about 2 h in;
  only a host that keeps the suite queued for a CPU can stretch a case toward the 40 h
  wall-clock backstop.

The legacy numeric and infra seams (`offline_lane_legacy_numeric_enabled`,
`offline_lane_infra_enabled`) are off because this repo has neither script they run.
`tests/unit/test_offline_lane_contracts.py::test_offline_lane_starts_and_skips_the_seams_this_repo_lacks`
keeps them off and names both.

`offline_lane_enabled` and `persistent_offline_deep_worktree` take effect at orchestrator
restart (the fleet redeploy applies them); `offline_lane_commands` is hot-reloadable.

## 9. Sandbox

`sandbox` turns on the Landlock OS filesystem sandbox: kernel-enforced, whole-filesystem
read-only except each task's own writable scope. The backend is pinned to `landlock`, the
proven fleet backend; `bwrap` is effectively dead fleet-wide. The rollout is dark-factory's
`os-sandbox-worktree-containment` PRD, fleet-remainder wave, gated on the reify wave.
`sandbox.*` is not in the config hot-reload allowlist, so an edit is inert until the next
orchestrator restart, which the scheduled fleet redeploy performs; no separate deploy task is
needed.

## 10. Enforcement Flags

- **`convert_to_blocked_enforce`.** Enforces strand conversion (task 3539) fleet-wide, by
  Leo's ruling of 2026-10-18 on `esc-3546-1` (task 3546, the mu gate). Restart-only.
- **`workflow_exit_contract_enforce`.** Enforces the `run()`-exit contract (task 3542)
  fleet-wide, by Leo's ruling E of 2026-10-20 (dark-factory task 7255), after a clean soak
  following task 3113's deploy. Restart-only, so it goes live at the next fleet restart.
