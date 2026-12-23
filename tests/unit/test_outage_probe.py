# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for scripts/outage_probe.py, run in-process against stand-ins on this machine for the services it asks, or with every request off this machine refused."""

import json
import os
import re
import socket
import socketserver
import ssl
import textwrap
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum, auto
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from solar_challenge.location import Location
from solar_challenge.weather import CLIMATE_YEARS
from tests._network_guard import refusing_network
from tests._repository_paths import REPOSITORY_ROOT
from tests._scripts import load_script

_THIS_MACHINE = "127.0.0.1"

_LOOPBACK_TLS = REPOSITORY_ROOT / "tests" / "fixtures" / "tls"
_LOOPBACK_CERTIFICATE = _LOOPBACK_TLS / "loopback-cert.pem"
"""A self-signed certificate for this machine's address, valid for a century, whose key is loopback-key.pem beside it. It guards nothing: a client that trusts it trusts only a stand-in on this machine."""
_LOOPBACK_KEY = _LOOPBACK_TLS / "loopback-key.pem"

_STAND_IN_PATIENCE_S = 10.0
"""Seconds a TLS stand-in waits for the probe's connection before it gives up, so a probe that never connects fails its test instead of hanging it."""

_REDIRECT_TARGET = "redirect-target"
"""The path every 3xx answer of the stand-in redirects to; it answers 200 unless `statuses` names it, as the JRC's temporary-unavailability page answers PVGIS's redirect."""


def _origin_on(port: int, scheme: str = "http") -> str:
    """The origin of a server speaking *scheme* on *port* of this machine."""
    return f"{scheme}://{_THIS_MACHINE}:{port}"


def _pvgis_api_url_at(origin: str) -> str:
    """The URL of a PVGIS API release served at *origin*, ending in a slash as PVGIS_API_URL does."""
    return f"{origin}/api/v5_3/"


@dataclass(frozen=True)
class _ReceivedRequest:
    """A request the stand-in received: its name, the last segment of its path, and its query as parse_qs reads it."""

    name: str
    query: dict[str, list[str]]


class _BodyFault(Enum):
    """How an answer fails to deliver the whole body its Content-Length gives: it sends the first half, then ..."""

    CUT_SHORT = auto()
    """... closes the connection, as PVGIS's did partway through a TMY."""

    STALLED = auto()
    """... sends nothing more until the stand-in's stalls are over."""


class _ServiceStandIn(socketserver.TCPServer):
    """An HTTP server on this machine that answers each GET with the status *statuses* sets for its name, 200 for any other, and with the whole of its body unless *body_faults* sets a fault for the name, recording each request it receives.

    A 3xx answer also redirects to _REDIRECT_TARGET, a name no request asks
    for, so no redirect loops. The stalls of its answers end when *stalls_over*
    is set.
    """

    def __init__(self, statuses: Mapping[str, int], body_faults: Mapping[str, _BodyFault]) -> None:
        self.statuses = statuses
        self.body_faults = body_faults
        self.stalls_over = threading.Event()
        self.received: list[_ReceivedRequest] = []
        super().__init__((_THIS_MACHINE, 0), _AnswersWithTheNamesStatusAndBodyFault)


class _AnswersWithTheNamesStatusAndBodyFault(BaseHTTPRequestHandler):
    server: _ServiceStandIn

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        name = PurePosixPath(url.path).name
        self.server.received.append(_ReceivedRequest(name, parse_qs(url.query)))
        body = b"stand-in"
        fault = self.server.body_faults.get(name)
        status = self.server.statuses.get(name, HTTPStatus.OK)
        self.send_response(status)
        if HTTPStatus.MULTIPLE_CHOICES <= status < HTTPStatus.BAD_REQUEST:
            self.send_header("Location", f"/{_REDIRECT_TARGET}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body if fault is None else body[: len(body) // 2])
        if fault is _BodyFault.STALLED:
            self.server.stalls_over.wait()

    def log_message(self, format: str, *args: object) -> None:
        pass


@contextmanager
def _stand_in(
    statuses: Mapping[str, int], *, body_faults: Mapping[str, _BodyFault] = MappingProxyType({})
) -> Iterator[tuple[str, list[_ReceivedRequest]]]:
    """Serve a _ServiceStandIn answering with *statuses* and failing the bodies *body_faults* names, and yield its origin and the requests it receives."""
    with _ServiceStandIn(statuses, body_faults) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield _origin_on(server.server_address[1]), server.received
        finally:
            server.stalls_over.set()
            server.shutdown()
            thread.join()


@contextmanager
def _tls_stand_in_whose_stream_turns_to_garbage_in_the_body() -> Iterator[tuple[str, threading.Event]]:
    """Serve over TLS a client trusting _LOOPBACK_CERTIFICATE accepts one answer whose headers and first half of its body arrive intact and whose next TLS record is garbage; yield its origin and the event set once the garbage is sent, which a request that never got that far leaves unset."""
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(_LOOPBACK_CERTIFICATE, _LOOPBACK_KEY)
    garbage_sent = threading.Event()

    def answer(listener: socket.socket) -> None:
        connection, _ = listener.accept()
        with tls.wrap_socket(connection, server_side=True) as stream:
            stream.recv(1 << 16)
            stream.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 8\r\n\r\nstan")
            with socket.socket(fileno=os.dup(stream.fileno())) as beneath_the_tls:
                beneath_the_tls.sendall(b"\x17\x03\x03\x00\x20" + bytes(32))
            garbage_sent.set()

    with socket.create_server((_THIS_MACHINE, 0)) as listener:
        listener.settimeout(_STAND_IN_PATIENCE_S)
        thread = threading.Thread(target=answer, args=(listener,))
        thread.start()
        try:
            yield _origin_on(listener.getsockname()[1], "https"), garbage_sent
        finally:
            thread.join()


@pytest.fixture(scope="module")
def probe() -> ModuleType:
    """scripts/outage_probe.py."""
    return load_script("outage_probe")


def test_pvgis_serving_every_request_is_usable(probe: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    with _stand_in({}) as (origin, received):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    bristol = Location.bristol()
    point_and_years = {
        "lat": [str(bristol.latitude)],
        "lon": [str(bristol.longitude)],
        "startyear": [str(CLIMATE_YEARS[0])],
        "endyear": [str(CLIMATE_YEARS[-1])],
    }
    asked = [
        (request.name, {parameter: request.query.get(parameter) for parameter in point_and_years})
        for request in received
    ]
    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert asked == [("tmy", point_and_years), ("seriescalc", point_and_years)]


@pytest.mark.parametrize(
    ("endpoint", "status"), [("tmy", 403), ("tmy", 429), ("tmy", 500), ("tmy", 503), ("seriescalc", 502)]
)
def test_an_endpoint_pvgis_refuses_or_fails_is_an_outage_named_on_one_line(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], endpoint: str, status: int
) -> None:
    with _stand_in({endpoint: status}) as (origin, _):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, f"PVGIS: {endpoint}: HTTP {status}\n")


@pytest.mark.parametrize("status", [400, 404])
def test_an_answer_pvgis_gave_to_a_request_it_judged_is_no_outage(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], status: int
) -> None:
    """So the red goes to the confirm, and the contract tests say what changed."""
    with _stand_in({"tmy": status}) as (origin, _):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    assert (exit_status, capsys.readouterr().out) == (0, "")


@pytest.mark.parametrize(("endpoint", "status"), [("tmy", 302), ("tmy", 301), ("tmy", 307), ("seriescalc", 302)])
def test_a_pvgis_request_redirected_anywhere_is_an_outage_named_on_one_line(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], endpoint: str, status: int
) -> None:
    """pvlib reads whatever page a redirect leads to as the endpoint's JSON, so a redirect was not served, as when PVGIS answered 302 to the JRC's temporary-unavailability page during its maintenance.

    The probe never fetches the page the redirect points at, and its stderr
    names where the redirect points, so a human sees where PVGIS sent the
    request.
    """
    with _stand_in({endpoint: status}) as (origin, received):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    captured = capsys.readouterr()
    assert (exit_status, captured.out) == (os.EX_TEMPFAIL, f"PVGIS: {endpoint}: HTTP {status}\n")
    assert _REDIRECT_TARGET not in [request.name for request in received]
    assert f"/{_REDIRECT_TARGET}" in captured.err


@pytest.mark.parametrize("fault", list(_BodyFault))
@pytest.mark.parametrize("status", [403, 429, 503])
def test_an_endpoint_pvgis_refuses_or_fails_is_named_by_its_status_whatever_its_body_does(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], status: int, fault: _BodyFault
) -> None:
    """The body is read only after a status that is no outage, so one outage prints one line: otherwise a body cut short or stalled would name its own cause on some runs and the status on others."""
    with _stand_in({"tmy": status}, body_faults={"tmy": fault}) as (origin, _):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, f"PVGIS: tmy: HTTP {status}\n")


@pytest.mark.parametrize("endpoint", ["tmy", "seriescalc"])
def test_a_pvgis_answer_whose_body_is_cut_short_is_an_outage_named_on_one_line(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], endpoint: str
) -> None:
    """The tests read each body whole, so an answer that closes the connection before its body is whole was not served."""
    with _stand_in({}, body_faults={endpoint: _BodyFault.CUT_SHORT}) as (origin, _):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, f"PVGIS: {endpoint}: ChunkedEncodingError\n")


def test_a_pvgis_answer_whose_body_stops_arriving_is_an_outage_within_the_timeout(
    probe: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    """A body that stops arriving for the timeout is no answer within it, as a status line that never comes is (test_no_answer_within_the_timeout_is_an_outage), so one stall prints one line wherever in the answer it falls."""
    with _stand_in({}, body_faults={"tmy": _BodyFault.STALLED}) as (origin, _):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin), "--timeout", "0.2"])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, "PVGIS: tmy: no answer within 0.2 s\n")


def test_a_pvgis_body_that_fails_for_a_cause_other_than_a_stall_keeps_the_cause_requests_names(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a stall is renamed 'no answer within <timeout> s': a TLS stream that turns to garbage partway through the body is the connection failing, as a refused one is, so it keeps its own cause. The stand-in's event shows the failure fell in the body, not in the handshake that would name the same cause."""
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(_LOOPBACK_CERTIFICATE))
    with _tls_stand_in_whose_stream_turns_to_garbage_in_the_body() as (origin, garbage_sent):
        exit_status = probe.main(["pvgis", "--api-url", _pvgis_api_url_at(origin)])

    assert (exit_status, capsys.readouterr().out, garbage_sent.is_set()) == (
        os.EX_TEMPFAIL,
        "PVGIS: tmy: SSLError\n",
        True,
    )


def test_a_connection_this_machine_refuses_is_an_outage(probe: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    """The port is bound but never listened on, so the kernel refuses each connection, and no other socket can take it."""
    with socket.socket() as never_listens:
        never_listens.bind((_THIS_MACHINE, 0))
        api_url = _pvgis_api_url_at(_origin_on(never_listens.getsockname()[1]))
        exit_status = probe.main(["pvgis", "--api-url", api_url])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, "PVGIS: tmy: ConnectionError\n")


def test_no_answer_within_the_timeout_is_an_outage(probe: ModuleType, capsys: pytest.CaptureFixture[str]) -> None:
    with socket.create_server((_THIS_MACHINE, 0)) as never_accepts:
        api_url = _pvgis_api_url_at(_origin_on(never_accepts.getsockname()[1]))
        exit_status = probe.main(["pvgis", "--api-url", api_url, "--timeout", "0.2"])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, "PVGIS: tmy: no answer within 0.2 s\n")


def test_a_request_the_probe_cannot_send_raises_instead_of_reporting_an_outage(probe: ModuleType) -> None:
    """So the lane reads a broken probe and keeps filing the red: a defect of the probe's cannot pose as an outage."""
    with pytest.raises(requests.exceptions.MissingSchema):
        probe.main(["pvgis", "--api-url", "re.jrc.ec.europa.eu/api/v5_3/"])


_EDITABLE_PROJECT = """
[[package]]
name = "demo-project"
version = "0.1.0"
source = { editable = "." }
"""
"""uv.lock's table for the project's own package, which uv installs from the working tree, not from a registry."""

_NPM_ROOT = ("", {"devDependencies": {"demo": "^1.0.0"}})
"""package-lock.json's entry for the project itself, which nothing resolves."""

_NPM_LINK = ("node_modules/local", {"resolved": "packages/local", "link": True})
"""package-lock.json's entry for a package npm links from the working tree, not from the registry."""


def _demo_package_pinned_from(origin: str) -> str:
    """uv.lock's table for demo-package 1.0, pinned from the registry <origin>/simple, its sdist listed before its wheel as uv lists them."""
    return textwrap.dedent(
        f"""
        [[package]]
        name = "demo-package"
        version = "1.0"
        source = {{ registry = "{origin}/simple" }}
        sdist = {{ url = "{origin}/packages/demo_package-1.0.tar.gz" }}
        wheels = [
            {{ url = "{origin}/packages/demo_package-1.0-py3-none-any.whl" }},
        ]
        """
    )


def _uv_lock(*packages: str) -> str:
    """The text of a uv.lock holding the [[package]] tables *packages*, in order."""
    return 'version = 1\nrevision = 3\nrequires-python = ">=3.11"\n' + "".join(packages)


def _demo_resolved_at(origin: str) -> tuple[str, dict[str, str]]:
    """package-lock.json's entry for demo 1.0.0, resolved at the registry *origin*."""
    return "node_modules/demo", {"version": "1.0.0", "resolved": f"{origin}/demo/-/demo-1.0.0.tgz"}


def _package_lock(*packages: tuple[str, object]) -> str:
    """The text of a lockfileVersion 3 package-lock.json whose packages are the (path, entry) pairs *packages*, in order."""
    return json.dumps({"name": "web", "lockfileVersion": 3, "requires": True, "packages": dict(packages)}, indent=2)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_pypi_serving_the_index_page_and_a_file_of_the_first_registry_package_is_usable(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """It asks nothing for the project's own package, which no registry serves."""
    with _stand_in({}) as (origin, received):
        lock = _write(tmp_path / "uv.lock", _uv_lock(_EDITABLE_PROJECT, _demo_package_pinned_from(origin)))
        exit_status = probe.main(["pypi", "--uv-lock", str(lock)])

    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert [request.name for request in received] == ["demo-package", "demo_package-1.0-py3-none-any.whl"]


@pytest.mark.parametrize(
    ("step", "requested"), [("index", "demo-package"), ("files", "demo_package-1.0-py3-none-any.whl")]
)
def test_a_pypi_step_that_fails_is_an_outage_named_on_one_line(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path, step: str, requested: str
) -> None:
    with _stand_in({requested: 503}) as (origin, _):
        lock = _write(tmp_path / "uv.lock", _uv_lock(_EDITABLE_PROJECT, _demo_package_pinned_from(origin)))
        exit_status = probe.main(["pypi", "--uv-lock", str(lock)])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, f"PyPI: {step}: HTTP 503\n")


def test_the_npm_registry_serving_the_first_resolved_tarball_is_usable(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with _stand_in({}) as (origin, received):
        lock = _write(tmp_path / "package-lock.json", _package_lock(_NPM_ROOT, _demo_resolved_at(origin)))
        exit_status = probe.main(["npm", "--package-lock", str(lock)])

    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert [request.name for request in received] == ["demo-1.0.0.tgz"]


def test_a_tarball_the_npm_registry_fails_to_serve_is_an_outage_named_on_one_line(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with _stand_in({"demo-1.0.0.tgz": 503}) as (origin, _):
        lock = _write(tmp_path / "package-lock.json", _package_lock(_NPM_ROOT, _demo_resolved_at(origin)))
        exit_status = probe.main(["npm", "--package-lock", str(lock)])

    assert (exit_status, capsys.readouterr().out) == (os.EX_TEMPFAIL, "npm registry: tarball: HTTP 503\n")


@pytest.mark.parametrize(
    "resolved",
    [
        pytest.param("packages/local", id="link"),
        pytest.param("file:local-1.0.0.tgz", id="file"),
        pytest.param("git+ssh://git@github.com/demo/local.git#0123abc", id="git"),
    ],
)
def test_the_npm_registry_is_asked_for_the_first_tarball_resolved_at_an_http_url(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], tmp_path: Path, resolved: str
) -> None:
    """npm ci takes a package resolved anywhere else from the working tree or a git host, not from the registry."""
    with _stand_in({}) as (origin, received):
        local = ("node_modules/local", {"version": "1.0.0", "resolved": resolved})
        lock = _write(tmp_path / "package-lock.json", _package_lock(_NPM_ROOT, local, _demo_resolved_at(origin)))
        exit_status = probe.main(["npm", "--package-lock", str(lock)])

    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert [request.name for request in received] == ["demo-1.0.0.tgz"]


@pytest.mark.parametrize(
    ("service", "option", "lock_name", "lock_text_at", "asked"),
    [
        pytest.param(
            "pypi",
            "--uv-lock",
            "uv.lock",
            lambda origin: _uv_lock(_EDITABLE_PROJECT, _demo_package_pinned_from(origin)),
            ["demo-package", "demo_package-1.0-py3-none-any.whl"],
            id="pypi",
        ),
        pytest.param(
            "npm",
            "--package-lock",
            "package-lock.json",
            lambda origin: _package_lock(_NPM_ROOT, _demo_resolved_at(origin)),
            ["demo-1.0.0.tgz"],
            id="npm",
        ),
    ],
)
def test_the_pypi_and_npm_probes_read_no_body(
    probe: ModuleType,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    service: str,
    option: str,
    lock_name: str,
    lock_text_at: Callable[[str], str],
    asked: list[str],
) -> None:
    """Reading a wheel or a tarball would download it, so the answer to each request they send has a body cut short, and is still served."""
    with _stand_in({}, body_faults=dict.fromkeys(asked, _BodyFault.CUT_SHORT)) as (origin, received):
        lock = _write(tmp_path / lock_name, lock_text_at(origin))
        exit_status = probe.main([service, option, str(lock)])

    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert [request.name for request in received] == asked


@pytest.mark.parametrize(
    ("service", "option", "lock_name", "lock_text_at", "redirected"),
    [
        pytest.param(
            "pypi",
            "--uv-lock",
            "uv.lock",
            lambda origin: _uv_lock(_EDITABLE_PROJECT, _demo_package_pinned_from(origin)),
            "demo-package",
            id="pypi-index",
        ),
        pytest.param(
            "pypi",
            "--uv-lock",
            "uv.lock",
            lambda origin: _uv_lock(_EDITABLE_PROJECT, _demo_package_pinned_from(origin)),
            "demo_package-1.0-py3-none-any.whl",
            id="pypi-files",
        ),
        pytest.param(
            "npm",
            "--package-lock",
            "package-lock.json",
            lambda origin: _package_lock(_NPM_ROOT, _demo_resolved_at(origin)),
            "demo-1.0.0.tgz",
            id="npm-tarball",
        ),
    ],
)
def test_a_pypi_or_npm_request_redirected_to_where_it_is_served_is_usable(
    probe: ModuleType,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    service: str,
    option: str,
    lock_name: str,
    lock_text_at: Callable[[str], str],
    redirected: str,
) -> None:
    """uv and npm follow a registry's redirect to wherever it serves the file, so the redirect rule is PVGIS's alone."""
    with _stand_in({redirected: 302}) as (origin, received):
        lock = _write(tmp_path / lock_name, lock_text_at(origin))
        exit_status = probe.main([service, option, str(lock)])

    assert (exit_status, capsys.readouterr().out) == (0, "")
    assert _REDIRECT_TARGET in [request.name for request in received]


@pytest.mark.parametrize(
    ("service", "option", "lock_name", "lock_text"),
    [
        pytest.param("pypi", "--uv-lock", "uv.lock", _uv_lock(_EDITABLE_PROJECT), id="pypi"),
        pytest.param("npm", "--package-lock", "package-lock.json", _package_lock(_NPM_ROOT), id="npm"),
        pytest.param("npm", "--package-lock", "package-lock.json", _package_lock(_NPM_ROOT, _NPM_LINK), id="npm-link"),
    ],
)
def test_a_lock_naming_nothing_to_ask_raises_naming_the_lock(
    probe: ModuleType, tmp_path: Path, service: str, option: str, lock_name: str, lock_text: str
) -> None:
    """So the lane reads a broken probe, never a check of nothing passing as usable."""
    lock = _write(tmp_path / lock_name, lock_text)

    with pytest.raises(ValueError, match=re.escape(str(lock))):
        probe.main([service, option, str(lock)])


@pytest.mark.parametrize(
    ("service", "outage_line_start", "registry"),
    [
        pytest.param("pypi", "PyPI: index: ", "pypi.org:443", id="pypi"),
        pytest.param("npm", "npm registry: tarball: ", "registry.npmjs.org:443", id="npm"),
    ],
)
def test_by_default_the_probe_asks_the_registry_the_repositorys_own_lock_names(
    probe: ModuleType, capsys: pytest.CaptureFixture[str], service: str, outage_line_start: str, registry: str
) -> None:
    """The probe builds every request it derives from the lock before it sends the first, so a lock it no longer reads fails here, at verify time, rather than when the lane runs the probe after a red run."""
    with refusing_network() as refused:
        exit_status = probe.main([service])

    outage_line = capsys.readouterr().out
    assert (exit_status, refused) == (os.EX_TEMPFAIL, [registry]), outage_line
    assert outage_line.startswith(outage_line_start)
