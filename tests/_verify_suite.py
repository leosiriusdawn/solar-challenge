# SPDX-License-Identifier: AGPL-3.0-or-later
r"""Run the orchestrator verify suite verbatim, as the orchestrator runs it.

It serves the offline-lane suites that re-run the verify suite under one
variation, such as another interpreter or newer dependency releases.

Usage::

    from tests._command_runner import describe_pytest_outcome
    from tests._verify_suite import run_verify_suite

    result = run_verify_suite(project_root, env, variant="on Python 3.13")
    assert result.returncode == 0, f"the verify suite failed on Python 3.13\n{describe_pytest_outcome(result)}"
"""

from collections.abc import Mapping
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from tests._command_runner import CommandTimedOut, run_command
from tests._orchestrator_config import verify_command

# About 15x the slowest measured suite run (491 s on 3.11), as a budget of own
# time. It exists only so a hang cannot stall the single-flight offline lane
# forever: a hang whose processes are blocked fails about 7200 s into the hang,
# however crowded the host was before it. Time queued for a CPU does not count,
# so only a host that keeps the suite queued stretches a case, and at most to the
# wall-clock backstop of WALL_LIMIT_IN_BUDGETS budgets (40 h).
_SUITE_OWN_TIME_SECS = 7200


def run_verify_suite(
    project_root: Path, env: Mapping[str, str], *, variant: str, own_time_secs: float = _SUITE_OWN_TIME_SECS
) -> CompletedProcess[str]:
    """Run *project_root*'s orchestrator test_command verbatim there, in *env*, as a task verify runs it.

    *variant* says how this run differs from the per-task verify, e.g. "on Python
    3.13", for the failure raised when the suite outlasts its budget of own time or
    its wall-clock backstop; that failure quotes the reading, which says which. The
    suite runs through run_command, so a hang, an interrupt or an error that ends
    the case before the suite does leaves none of the processes it started, uv,
    pytest and its workers, running.
    """
    try:
        return run_command(verify_command(project_root, "test_command"), env, own_time_secs=own_time_secs)
    except CommandTimedOut as timed_out:
        pytest.fail(f"the verify suite {variant} did not finish within its limits and was killed: {timed_out}")
