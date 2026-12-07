# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks with real Playwright that the offline lane's e2e suite step keeps exactly one trace of a failing test and none of a passing one.

The session runs a deliberately failing test and a passing one, laid out as the
lane's e2e job runs tests/e2e, through the suite step's own pytest arguments, its
trace root moved under tmp_path. tests/unit/test_e2e_failure_traces.py pins the
conftest's plumbing in the per-task verify, which installs no e2e extra; this
test checks that pytest-playwright really writes the trace where the session's
output says it is.
"""

import os
import zipfile
from pathlib import Path

import pytest

from tests._e2e_serial_budget import SERIAL_BUDGET_SECS_PER_TEST
from tests._orchestrator_config import lane_job_steps, pytest_arguments
from tests.e2e._failure_traces import (
    TRACE_ROOT_OPTION,
    names_a_trace_root,
    session_directories_named_in,
    trace_root_argument,
    trace_roots_named_in,
)

_SUITE = "tests/e2e"

_SESSION_COST_IN_TESTS = 20
"""The serial budgets of lane tests the inner session gets: a pytest start, a Chromium launch and two tests, which took 21 s at a load of ~180 on 2026-11-29."""

_SESSION_TIMEOUT_SECS = SERIAL_BUDGET_SECS_PER_TEST * _SESSION_COST_IN_TESTS

DELIBERATE = """
import pytest


def test_fails_on_purpose(page):
    page.set_content("<p>deliberately failing</p>")
    pytest.fail("fails on purpose, to leave a trace")


def test_passes(page):
    page.set_content("<p>passing</p>")
"""


@pytest.fixture(scope="module")
def playwright_browsers_path() -> str:
    """The directory this session's Playwright launches its browsers from, read before pytester moves HOME.

    It is PLAYWRIGHT_BROWSERS_PATH, or ms-playwright in the user's cache directory,
    as Playwright resolves it on Linux. A pytester session runs with HOME at its own
    directory, where no browser is installed; module scope sets this up before pytester.
    """
    cache = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or str(Path(cache) / "ms-playwright")


def _suite_step_arguments(project_root: Path, trace_root: Path) -> list[str]:
    """Return the e2e suite step's pytest arguments, run on the pytester session's e2e/ and keeping its traces under *trace_root*."""
    suite = lane_job_steps(project_root, "e2e").suite
    arguments = list(pytest_arguments(suite))
    assert _SUITE in arguments and len(trace_roots_named_in(arguments)) == 1, (
        f"the suite step of the {suite.label}, {suite.command!r}, does not name both {_SUITE} and one trace root, "
        f"given as {TRACE_ROOT_OPTION}=<dir>"
    )
    arguments[arguments.index(_SUITE)] = "e2e"
    return [trace_root_argument(trace_root) if names_a_trace_root(word) else word for word in arguments]


def test_through_the_lane_suite_steps_options_a_failing_test_leaves_exactly_one_trace_and_a_passing_one_none(
    pytester_laid_out_as_the_e2e_suite: pytest.Pytester,
    sessions_temp_dir: Path,
    project_root: Path,
    tmp_path: Path,
    playwright_browsers_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", playwright_browsers_path)
    trace_root = tmp_path / "traces"
    pytester_laid_out_as_the_e2e_suite.makepyfile(**{"e2e/test_deliberate": DELIBERATE})

    result = pytester_laid_out_as_the_e2e_suite.runpytest_subprocess(
        *_suite_step_arguments(project_root, trace_root), timeout=_SESSION_TIMEOUT_SECS
    )

    result.assert_outcomes(failed=1, passed=1)
    [trace] = [path for path in trace_root.rglob("*") if path.is_file()]
    assert trace.name == "trace.zip" and zipfile.is_zipfile(trace), f"{trace} is not the trace.zip of one test"
    result.stdout.fnmatch_lines(
        ["*_ test_fails_on_purpose?chromium? _*", "*- Playwright trace -*", f"*{trace.parent}*"]
    )
    assert session_directories_named_in(result.outlines) == [trace.parent.parent]
