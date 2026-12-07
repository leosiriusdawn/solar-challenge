# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where an e2e session keeps the Playwright trace of each failed test, and how its output names it.

A session given TRACE_ROOT_OPTION keeps them in session_trace_directory, one
directory per test, as pytest-playwright's `--tracing retain-on-failure` writes
them; trace_root_argument is the one pytest argument giving a session its trace
root, its value in the option's own word, which names_a_trace_root recognises and
trace_roots_named_in reads back;
trace_header is the header line naming the session's directory, which
session_directories_named_in reads back, and trace_section is the report section
naming a failed test's directory. tests/e2e/conftest.py applies them,
tests/unit/test_e2e_failure_traces.py pins that plumbing, and
tests/e2e/test_failure_traces.py checks it with real Playwright.
"""

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

TRACE_ROOT_OPTION = "--failure-trace-root"

_TRACE_ROOT_PREFIX = f"{TRACE_ROOT_OPTION}="

_HEADER = "Playwright traces of failed tests: "

_SHOW_TRACE = "uv run --locked --extra dev --extra web --extra e2e playwright show-trace"


def trace_root_argument(root: Path) -> str:
    """Return the one pytest argument that gives a session *root* as its trace root, the value in the option's own word."""
    return f"{_TRACE_ROOT_PREFIX}{root}"


def names_a_trace_root(argument: str) -> bool:
    """Whether *argument* is a trace_root_argument word, giving a session its trace root."""
    return argument.startswith(_TRACE_ROOT_PREFIX)


def trace_roots_named_in(arguments: Iterable[str]) -> list[Path]:
    """Return the root each trace_root_argument word among *arguments* names, in order."""
    return [Path(word.removeprefix(_TRACE_ROOT_PREFIX)) for word in arguments if names_a_trace_root(word)]


def session_trace_directory(root: Path, started_at: datetime, pid: int) -> Path:
    """Return the directory under *root* of the session that started at *started_at*, in UTC, in process *pid*."""
    return root / f"{started_at:%Y%m%dT%H%M%SZ}-{pid}"


def trace_header(session_directory: Path) -> str:
    """Return the header line naming *session_directory* as where the session keeps its failed tests' traces."""
    return f"{_HEADER}{session_directory}"


def session_directories_named_in(output_lines: Iterable[str]) -> list[Path]:
    """Return the session directory each trace_header line among *output_lines* names, in order."""
    return [Path(line.removeprefix(_HEADER)) for line in output_lines if line.startswith(_HEADER)]


def trace_section(test_directory: Path) -> tuple[str, str]:
    """Return the report section, its title and text, naming *test_directory* as where pytest-playwright keeps the test's trace."""
    return (
        "Playwright trace",
        f"pytest-playwright keeps this test's trace in {test_directory}, if it could record one: trace.zip, or "
        "trace-<n>.zip per browser context, each overwritten by a later failed attempt's. Open it with\n"
        f"{_SHOW_TRACE} {test_directory / 'trace.zip'}",
    )
