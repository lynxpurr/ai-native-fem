"""Exercise the optional local job service in process, with real and stand-in workers."""

from contextlib import contextmanager
import http.client
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4

import numpy as np
import pytest

from anf import service as anf_service
from anf.application import run_analysis
from anf.artifacts import load_result, save_result
from anf.model import ModelValidationError, canonical_input_hash
from anf.service import http as anf_http
from anf.service import jobs
from anf.service.http import main
from anf.service.jobs import JobManager, Limits, QueueFull

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_TERMINAL = frozenset(("succeeded", "failed", "cancelled"))
_SLEEP = "import time\ntime.sleep(60)"
_WORKER_ERROR = {"code": "worker_error", "path": "",
                 "message": "The local worker did not complete a usable result.", "stage": "worker"}
_HOST = "127.0.0.1"
_TOKEN = ".anf-service-token"
_RECORD_KEYS = {"id", "status", "analysis", "timeout_seconds", "created_at", "started_at", "finished_at",
                "error", "result"}


def source(path):
    return json.loads((_EXAMPLES / path).read_bytes())


def manifest(directory):
    return json.loads((directory / "manifest.json").read_bytes())


def settled(manager, identity, seconds=30):
    """Wait until a job reaches a terminal state and return its record."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        record = manager.get(identity)
        if record["status"] in _TERMINAL:
            return record
        time.sleep(0.01)
    raise AssertionError(f"job {identity} is still {manager.get(identity)['status']}")


def started(manager, identity, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if manager.get(identity)["status"] == "running":
            return
        time.sleep(0.005)
    raise AssertionError(f"job {identity} never started")


def stand_in(monkeypatch, script, marker=None):
    """Replace only the worker module, so a stand-in runs through the same interpreter selection."""
    if marker is not None:
        script = f"import pathlib\npathlib.Path({str(marker)!r}).write_text('started')\n{script}"
    monkeypatch.setattr(jobs, "_WORKER_ARGUMENTS", ("-c", script))


@contextmanager
def holders_if_still_in_use():
    """On Windows, name the Python processes alive when a staging directory stays in use."""
    try:
        yield
    except PermissionError as error:
        if sys.platform != "win32":
            raise
        try:
            listing = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Select-Object ProcessId,"
                 " ParentProcessId, CommandLine | Format-List"], capture_output=True, text=True).stdout
        except OSError:
            raise error from None
        raise PermissionError(f"{error}\nPython processes at the time:\n{listing}") from error


def encoded(value):
    return len(json.dumps(value, separators=(",", ":")).encode())


@pytest.fixture
def service(tmp_path):
    managers = []

    def create(name="workspace", limits=None):
        workspace = tmp_path / name
        workspace.mkdir(exist_ok=True)
        manager = JobManager(workspace, limits)
        managers.append(manager)
        return manager, workspace

    yield create
    for manager in managers:
        manager.shutdown()


def test_succeeded_job_publishes_a_readable_artifact(service):
    manager, workspace = service("本地 workspace")
    model, reference = source("models/cantilever.json"), "cantilever.closed-form.v1"
    accepted = manager.submit(model, {"reference": reference})
    assert set(accepted) == {"id", "status", "analysis", "timeout_seconds", "created_at", "started_at",
                             "finished_at", "error", "result"}
    assert re.fullmatch(r"[0-9a-f]{32}", accepted["id"]) and accepted["status"] == "queued"
    assert accepted["analysis"] == {"input_hash": canonical_input_hash(model), "schema_version": "1.0",
                                    "reference": reference, "backend": "dense"}
    assert accepted["timeout_seconds"] == 120 and accepted["started_at"] is accepted["result"] is None
    record = settled(manager, accepted["id"])
    assert record["status"] == "succeeded" and record["error"] is None
    assert accepted["created_at"] <= record["started_at"] <= record["finished_at"]
    assert record["finished_at"].endswith("Z")
    identity = record["result"]["artifact_id"]
    assert manager.artifact(identity) == record["result"]
    artifact = load_result(workspace / identity)
    assert artifact.input_hash == record["analysis"]["input_hash"]
    assert record["result"]["verification_status"] == artifact.verification_status == "verification_passed"
    assert [entry.name for entry in workspace.iterdir()] == [identity]


def test_failed_verification_is_still_a_succeeded_job(service):
    manager, _ = service()
    record = settled(manager, manager.submit(source("models/thin-q4.json"),
                                             {"reference": "plate.thin-q4-navier-31.v1"})["id"])
    assert record["status"] == "succeeded"
    assert record["result"]["verification_status"] == "verification_failed"


def test_numerical_failure_is_a_failed_job_with_a_diagnostic_artifact(service):
    manager, workspace = service()
    model = source("models/cantilever.json")
    model["model"]["length"] = 1e-280
    record = settled(manager, manager.submit(model)["id"])
    assert record["status"] == "failed" and record["result"] is None
    assert set(record["error"]) == {"code", "path", "message", "stage"}
    assert (record["error"]["code"], record["error"]["stage"]) == ("numerical_failure", "solve")
    identity = record["diagnostic_artifact_id"]
    artifact = load_result(workspace / identity)
    assert artifact.solve_status == "numerical_failure" and not artifact.arrays
    assert manager.artifact(identity)["solve_status"] == "numerical_failure"
    assert [entry.name for entry in workspace.iterdir()] == [identity]


def test_scipy_backend_is_rejected_inside_the_worker_without_the_extra(service):
    if importlib.util.find_spec("scipy") is not None:
        pytest.skip("the sparse extra is installed")
    manager, workspace = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"), {"backend": "scipy"})["id"])
    assert record["status"] == "failed" and record["result"] is None
    assert record["error"] == {"code": "backend_unavailable", "path": "/options/backend",
                               "message": "the scipy backend requires the ai-native-fem[sparse] extra",
                               "stage": "validation"}
    assert not list(workspace.iterdir())


@pytest.mark.parametrize("path", ["models/cantilever.json", "structures/portal.json"])
def test_scipy_backend_matches_the_python_api(service, tmp_path, path):
    pytest.importorskip("scipy.linalg")
    manager, workspace = service()
    model, options = source(path), {"reference": None, "backend": "scipy"}
    save_result(run_analysis(model, options), tmp_path, "api")
    record = settled(manager, manager.submit(model, options)["id"])
    assert record["status"] == "succeeded" and record["analysis"]["backend"] == "scipy"
    assert manifest(workspace / record["result"]["artifact_id"]) == manifest(tmp_path / "api")


@pytest.mark.parametrize(("options", "timeout", "path", "code"), [
    ({"backend": "cuda"}, None, "/options/backend", "unsupported_backend"),
    ({"reference": "structure.cantilever-tip.v1"}, None, "/options/reference", "unsupported_reference"),
    ({"retries": 3}, None, "/options/retries", "unknown_field"),
    (None, 0, "/timeout_seconds", "invalid_value"),
    (None, 601, "/timeout_seconds", "invalid_value"),
    (None, 2.5, "/timeout_seconds", "invalid_value"),
])
def test_submission_errors_create_no_job(service, options, timeout, path, code):
    manager, workspace = service()
    with pytest.raises(ModelValidationError) as caught:
        manager.submit(source("models/cantilever.json"), options, timeout)
    assert (caught.value.code, caught.value.path) == (code, path)
    with pytest.raises(ModelValidationError) as caught:
        manager.submit({"schema_version": "1.0"})
    assert (caught.value.code, caught.value.path) == ("missing_field", "/problem_type")
    assert not list(workspace.iterdir())


def test_timed_out_job_leaves_nothing_behind(service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    manager, workspace = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"), timeout_seconds=1)["id"])
    assert record["status"] == "failed" and record["result"] is None
    assert "diagnostic_artifact_id" not in record and record["timeout_seconds"] == 1
    assert (record["error"]["code"], record["error"]["stage"]) == ("timeout", "solve")
    assert manager._jobs[record["id"]].process.poll() is not None
    assert not list(workspace.iterdir())


def test_cancelled_queued_job_never_starts_its_worker(service, monkeypatch, tmp_path):
    marker = tmp_path / "worker-started"
    stand_in(monkeypatch, _SLEEP)
    manager, workspace = service()
    running = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, running)
    stand_in(monkeypatch, _SLEEP, marker)
    queued = manager.submit(source("models/thin-q4.json"))["id"]
    assert manager.cancel(queued)["status"] == "cancelled"
    assert manager.cancel(queued) == manager.get(queued)
    with holders_if_still_in_use():
        assert manager.cancel(running)["status"] == "cancelled"
    assert not marker.exists()
    records = [manager.get(running), manager.get(queued)]
    assert [record["error"]["stage"] for record in records] == ["solve", "queue"]
    assert all(record["status"] == "cancelled" and record["error"]["code"] == "cancelled"
               and record["result"] is None for record in records)
    assert not list(workspace.iterdir())


def test_cancelling_a_running_job_ends_its_worker(service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    manager, workspace = service()
    identity = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, identity)
    assert any(workspace.glob(".anf-service-*"))
    with holders_if_still_in_use():
        record = manager.cancel(identity)
    assert record["status"] == "cancelled" and record["result"] is None
    assert record["error"]["code"] == "cancelled"
    assert manager._jobs[identity].process.poll() is not None
    assert not list(workspace.iterdir())
    assert manager.cancel(identity) == record


def in_use(path):
    """The error Windows raises for a directory a just-killed worker still holds."""
    error = PermissionError(13, "The process cannot access the file because it is being used by another process",
                            str(path))
    error.winerror = 32  # set by the operating system only on Windows
    return error


def test_staging_removal_waits_for_a_killed_worker_to_release_it(service, monkeypatch):
    real, attempts = shutil.rmtree, []

    def released_late(path, *args, **kwargs):
        attempts.append(path)
        if len(attempts) < 3:
            raise in_use(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(jobs.shutil, "rmtree", released_late)
    monkeypatch.setattr(jobs, "_DISCARD_PAUSE", 0)
    stand_in(monkeypatch, _SLEEP)
    manager, workspace = service()
    identity = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, identity)
    with holders_if_still_in_use():
        assert manager.cancel(identity)["status"] == "cancelled"
    assert len(attempts) == 3 and not list(workspace.iterdir())


def test_staging_removal_gives_up_when_the_directory_stays_in_use(service, monkeypatch):
    attempts = []

    def never_released(path, *args, **kwargs):
        attempts.append(path)
        raise in_use(path)

    monkeypatch.setattr(jobs.shutil, "rmtree", never_released)
    monkeypatch.setattr(jobs, "_DISCARD_TIMEOUT", 0.0)
    stand_in(monkeypatch, _SLEEP)
    manager, _ = service()
    identity = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, identity)
    with pytest.raises(PermissionError):
        manager.cancel(identity)
    assert len(attempts) == 1
    assert manager.get(identity)["status"] == "cancelled"
    assert manager._jobs[identity].process.poll() is not None


def test_staging_removal_does_not_retry_other_errors(service, monkeypatch):
    attempts = []

    def denied(path, *args, **kwargs):
        attempts.append(path)
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(jobs.shutil, "rmtree", denied)
    monkeypatch.setattr(jobs, "_DISCARD_PAUSE", 0)
    stand_in(monkeypatch, _SLEEP)
    manager, _ = service()
    identity = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, identity)
    with pytest.raises(PermissionError):
        manager.cancel(identity)
    assert len(attempts) == 1


@pytest.mark.parametrize("script", [
    "import sys\nsys.exit(3)",
    "pass",
    "import pathlib\npathlib.Path('response.json').write_text('[]')",
    "import pathlib\npathlib.Path('response.json').write_text('{\"kind\": \"result\"}')",
])
def test_abnormal_worker_exit_is_a_worker_error(service, monkeypatch, script):
    stand_in(monkeypatch, script)
    manager, workspace = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"))["id"])
    assert record["status"] == "failed" and record["result"] is None
    assert record["error"] == _WORKER_ERROR
    assert not list(workspace.iterdir())


def test_startup_clears_stale_staging_and_keeps_artifacts(service):
    manager, workspace = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"))["id"])
    identity = record["result"]["artifact_id"]
    (workspace / ".anf-service-stale").mkdir()
    (workspace / ".anf-service-stale" / "request.json").write_text("{}")
    (workspace / ".anf-service-stray").write_text("")
    fresh, _ = service("workspace")
    assert sorted(entry.name for entry in workspace.iterdir()) == [".anf-service-stray", identity]
    assert fresh.artifact(identity) == record["result"]
    assert fresh.get(record["id"]) is None


def test_queue_limit_rejects_the_next_submission(service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    manager, workspace = service(limits=Limits(queue=2))
    running = manager.submit(source("models/cantilever.json"))["id"]
    started(manager, running)
    waiting = [manager.submit(source("models/cantilever.json"))["id"] for _ in range(2)]
    with pytest.raises(QueueFull):
        manager.submit(source("models/cantilever.json"))
    with holders_if_still_in_use():
        manager.shutdown()
    records = [manager.get(identity) for identity in (running, *waiting)]
    assert all(record["status"] == "cancelled" and record["error"]["code"] == "cancelled"
               for record in records)
    assert [record["error"]["stage"] for record in records] == ["solve", "queue", "queue"]
    assert not list(workspace.iterdir())
    with pytest.raises(RuntimeError):
        manager.submit(source("models/cantilever.json"))


def test_job_record_and_summary_stay_within_their_budgets(service, monkeypatch):
    monkeypatch.setattr(jobs, "_result_summary", lambda bundle: {
        "kind": "result", "input_hash": bundle.input_hash, "diagnostics": ["detail " * 4000]})
    manager, _ = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"))["id"])
    assert record["status"] == "succeeded" and record["result"]["truncated"] is True
    assert encoded(record["result"]) <= 16 * 1024
    assert encoded(record) <= 32 * 1024


@pytest.mark.parametrize("values", [
    {"queue": 17}, {"queue": 0}, {"max_timeout": 601}, {"default_timeout": 121}, {"default_timeout": 0},
    {"default_timeout": 300, "max_timeout": 200}, {"default_timeout": 2.5},
])
def test_limits_cannot_exceed_their_design_candidates(values):
    with pytest.raises(ValueError):
        Limits(**values)


def test_worker_command_skips_a_windows_venv_launcher(monkeypatch):
    arguments = ["-I", "-m", "anf.service", "_worker"]
    monkeypatch.setattr(sys, "platform", "win32")
    command, environment = jobs._worker_command()
    if sys._base_executable == sys.executable or not os.path.isfile(sys._base_executable):
        assert command == [sys.executable, *arguments] and environment is None
    else:
        assert command == [sys._base_executable, *arguments]
        assert environment == {**os.environ, "__PYVENV_LAUNCHER__": sys.executable}
    monkeypatch.setattr(sys, "platform", "linux")
    assert jobs._worker_command() == ([sys.executable, *arguments], None)


def test_worker_started_as_the_base_interpreter_finds_the_package(service, monkeypatch):
    if sys._base_executable == sys.executable or not os.path.isfile(sys._base_executable):
        pytest.skip("not running from a virtual environment")
    monkeypatch.setattr(sys, "platform", "win32")
    manager, workspace = service()
    record = settled(manager, manager.submit(source("models/cantilever.json"))["id"])
    assert record["status"] == "succeeded"
    artifact = load_result(workspace / record["result"]["artifact_id"])
    assert artifact.input_hash == record["analysis"]["input_hash"]


def test_core_entries_do_not_import_the_service():
    script = "import anf, anf.cli, anf.mcp_server, sys\nsys.exit('anf.service' in sys.modules)"
    assert subprocess.run([sys.executable, "-I", "-c", script], capture_output=True).returncode == 0


@pytest.mark.parametrize(("path", "reference"), [
    ("models/cantilever.json", "cantilever.closed-form.v1"),
    ("structures/cantilever.json", "structure.cantilever-tip.v1"),
])
def test_cli_mcp_and_service_agree(tmp_path, service, path, reference):
    pytest.importorskip("mcp")
    from test_mcp_local import call, connection
    anyio = pytest.importorskip("anyio")
    model = source(path)
    document = tmp_path / "model.json"
    document.write_text(json.dumps(model), encoding="utf-8")
    subprocess.run([sys.executable, "-I", "-m", "anf.cli", "solve", str(document), "--output", "cli",
                    "--reference", reference, "--json"], cwd=tmp_path, check=True, capture_output=True)
    manager, workspace = service("service")
    identity = manager.submit(model, {"reference": reference})["id"]
    mcp_workspace = tmp_path / "mcp"
    mcp_workspace.mkdir()

    async def run():
        async with connection(mcp_workspace) as session:
            return await call(session, "solve_model", {"model": model, "reference": reference})

    response = anyio.run(run)
    record = settled(manager, identity)
    assert record["status"] == "succeeded"
    directories = [tmp_path / "cli", mcp_workspace / response["artifact_id"],
                   workspace / record["result"]["artifact_id"]]
    fields = ("input_hash", "solve_status", "verification_status", "arrays_sha256")
    for directory in directories:
        assert [manifest(directory)[name] for name in fields] == [manifest(directories[0])[name] for name in fields]
    for key in ("kind", "input_hash", "solve_status", "verification_status", "relative_residual",
                "strain_energy", "diagnostics", "schema_version"):
        assert record["result"].get(key) == response.get(key)
    cli, job = load_result(directories[0]), load_result(directories[2])
    for name, array in cli.arrays.items():
        np.testing.assert_array_equal(job.arrays[name], array)


# The HTTP front end: every test below talks to a Service over a real loopback socket.

_HOST = "127.0.0.1"
_TOKEN = ".anf-service-token"
_RECORD_KEYS = {"id", "status", "analysis", "timeout_seconds", "created_at", "started_at", "finished_at",
                "error", "result"}


class Reply:
    """One parsed HTTP/1.0 response, read until the server closes the connection."""

    def __init__(self, raw):
        head, _, body = raw.partition(b"\r\n\r\n")
        lines = head.decode("iso-8859-1").split("\r\n")
        self.version, self.status, _ = lines[0].split(" ", 2)
        self.headers = {name.strip().lower(): value.strip()
                        for name, _, value in (line.partition(":") for line in lines[1:])}
        self.payload = json.loads(body) if body else None
        self.raw = raw

    @property
    def error(self):
        return self.payload["error"]


def wire(method, path, port, body=None, headers=(), token=None, host=f"{_HOST}:%d",
         content_type="application/json", length=True):
    """Build a raw HTTP/1.0 request; `host=None` sends no Host header at all."""
    lines = [f"{method} {path} HTTP/1.0"]
    if host is not None:
        lines.append(f"Host: {host % port if '%d' in host else host}")
    lines += [f"{name}: {value}" for name, value in headers]
    if token is not None:
        lines.append(f"Authorization: Bearer {token}")
    if body is not None:
        if content_type is not None:
            lines.append(f"Content-Type: {content_type}")
        if length:
            lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + (body or b"")


def exchange(port, request, read=True):
    """Send raw bytes; return the whole response, or nothing when the client leaves without reading."""
    with socket.create_connection((_HOST, port), timeout=10) as client:
        client.sendall(request)
        chunks = []
        if read:
            while chunk := client.recv(65536):
                chunks.append(chunk)
    return Reply(b"".join(chunks)) if read else None


def call(service, method, path, **kwargs):
    kwargs.setdefault("token", service.token)
    return exchange(service.port, wire(method, path, service.port, **kwargs))


def submit(service, document, **kwargs):
    return call(service, "POST", "/api/v1/analyses", body=json.dumps(document).encode(), **kwargs)


def polled(service, location, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        reply = call(service, "GET", location)
        if reply.payload["status"] in _TERMINAL:
            return reply
        time.sleep(0.01)
    raise AssertionError(f"job at {location} is still {reply.payload['status']}")


@pytest.fixture
def http_service(tmp_path):
    services = []

    def create(limits=None, name="workspace"):
        workspace = tmp_path / name
        workspace.mkdir()
        service = anf_service.Service(workspace, limits=limits)
        service.start()
        services.append(service)
        return service, workspace

    yield create
    for service in services:
        service.close()


def test_the_service_listens_on_loopback_and_reports_its_limits(http_service):
    service, _ = http_service()
    assert service._server.server_address == (_HOST, service.port) and service.port > 0
    assert service._server.server_name == _HOST   # bound without a reverse name lookup
    assert service.hosts == {f"{_HOST}:{service.port}", f"localhost:{service.port}"}
    for host in (f"{_HOST}:%d", "localhost:%d", "LOCALHOST:%d"):
        reply = call(service, "GET", "/api/v1/capabilities", host=host)
        assert (reply.version, reply.status) == ("HTTP/1.0", "200")
        assert reply.headers["connection"] == "close"
        assert reply.headers["content-type"] == "application/json"
    assert reply.payload == {"version": importlib.metadata.version("ai-native-fem"),
                             "default_job_seconds": 120, "max_job_seconds": 600,
                             "request_bytes": 1024 * 1024, "queue": 16, "concurrency": 1}
    other, _ = http_service(Limits(default_timeout=30, max_timeout=90), name="other")
    caps = call(other, "GET", "/api/v1/capabilities").payload
    assert (caps["default_job_seconds"], caps["max_job_seconds"]) == (30, 90)


@pytest.mark.parametrize(("headers", "token", "host", "status", "code"), [
    ((), None, f"{_HOST}:%d", "401", "unauthorized"),
    ((), "0" * 64, f"{_HOST}:%d", "401", "unauthorized"),
    ((("Authorization", "Basic abc"),), None, f"{_HOST}:%d", "401", "unauthorized"),
    ((("Authorization", f"Bearer {'f' * 64} extra"),), None, f"{_HOST}:%d", "401", "unauthorized"),
    ((("Origin", "http://127.0.0.1"),), "valid", f"{_HOST}:%d", "403", "origin_rejected"),
    ((("Origin", "null"),), "valid", f"{_HOST}:%d", "403", "origin_rejected"),
    ((), "valid", "evil.example:%d", "403", "host_rejected"),
    ((), "valid", f"{_HOST}:%d0", "403", "host_rejected"),
    ((), "valid", None, "403", "host_rejected"),
])
def test_every_request_passes_the_host_origin_and_token_gates(http_service, headers, token, host, status, code):
    service, _ = http_service()
    credential = service.token if token == "valid" else token
    reply = call(service, "GET", "/api/v1/capabilities", headers=headers, token=credential, host=host)
    assert (reply.version, reply.status) == ("HTTP/1.0", status)
    assert set(reply.error) == {"code", "path", "message"} and reply.error["code"] == code
    assert reply.error["path"] == "" and reply.error["message"]
    assert reply.headers["connection"] == "close"
    assert ("www-authenticate" in reply.headers) == (status == "401")
    assert b"<html" not in reply.raw.lower() and b"Traceback" not in reply.raw


def test_a_submitted_job_is_located_polled_and_read_back(http_service):
    service, workspace = http_service()
    model, reference = source("models/cantilever.json"), "cantilever.closed-form.v1"
    accepted = submit(service, {"model": model, "options": {"reference": reference}})
    assert (accepted.version, accepted.status) == ("HTTP/1.0", "202")
    record = accepted.payload
    assert accepted.headers["location"] == f"/api/v1/jobs/{record['id']}"
    assert set(record) == _RECORD_KEYS and record["status"] == "queued"
    assert record["analysis"] == {"input_hash": canonical_input_hash(model), "schema_version": "1.0",
                                  "reference": reference, "backend": "dense"}
    final = polled(service, accepted.headers["location"])
    assert final.status == "200" and final.payload["status"] == "succeeded"
    identity = final.payload["result"]["artifact_id"]
    artifact = call(service, "GET", f"/api/v1/artifacts/{identity}")
    assert artifact.status == "200" and artifact.payload == final.payload["result"]
    assert load_result(workspace / identity).input_hash == record["analysis"]["input_hash"]
    assert call(service, "GET", f"/api/v1/jobs/{record['id']}?verbose=1").payload == final.payload
    unknown = uuid4().hex
    for method, path in (("GET", f"/api/v1/jobs/{unknown}"), ("GET", f"/api/v1/artifacts/{unknown}"),
                         ("POST", f"/api/v1/jobs/{unknown}/cancel")):
        reply = call(service, method, path)
        assert (reply.status, reply.error["code"]) == ("404", "not_found")


def test_an_ordinary_http_client_can_use_the_service(http_service):
    service, _ = http_service()
    address = f"http://{_HOST}:{service.port}"
    connection = http.client.HTTPConnection(_HOST, service.port, timeout=10)
    connection.request("GET", "/api/v1/capabilities", headers={"Authorization": f"Bearer {service.token}"})
    response = connection.getresponse()
    assert response.version == 10 and response.status == 200 and response.will_close
    assert json.loads(response.read())["queue"] == 16
    connection.close()
    request = urllib.request.Request(f"{address}/api/v1/capabilities",
                                     headers={"Authorization": f"Bearer {service.token}"})
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200 and json.loads(response.read())["concurrency"] == 1
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(urllib.request.Request(f"{address}/api/v1/capabilities"), timeout=10)
    assert refused.value.code == 401
    assert json.loads(refused.value.read())["error"]["code"] == "unauthorized"


@pytest.mark.parametrize(("document", "error_code", "path"), [
    ({"model": source("models/cantilever.json"), "retries": 3}, "unknown_field", "/retries"),
    ({}, "missing_field", "/model"),
    ({"model": {"schema_version": "1.0"}}, "missing_field", "/model/problem_type"),
    ({"model": source("models/cantilever.json"), "options": {"backend": "cuda"}},
     "unsupported_backend", "/options/backend"),
    ({"model": source("models/cantilever.json"), "options": {"reference": "nope"}},
     "unsupported_reference", "/options/reference"),
    ({"model": source("models/cantilever.json"), "timeout_seconds": 601}, "invalid_value", "/timeout_seconds"),
    ({"model": source("models/cantilever.json"), "timeout_seconds": 0}, "invalid_value", "/timeout_seconds"),
    ({"model": source("models/cantilever.json"), "timeout_seconds": 2.5}, "invalid_value", "/timeout_seconds"),
    ({"model": source("models/cantilever.json"), "timeout_seconds": True}, "invalid_type", "/timeout_seconds"),
    ({"model": "cantilever"}, "invalid_json", "/model"),
    ({"model": [source("models/cantilever.json")]}, "invalid_type", "/model"),
])
def test_invalid_submissions_are_refused_before_the_queue(http_service, document, error_code, path):
    service, workspace = http_service()
    reply = submit(service, document)
    assert reply.status == "400" and reply.error["code"] == error_code and reply.error["path"] == path
    assert service.manager._jobs == {}
    assert [entry.name for entry in workspace.iterdir()] == [_TOKEN]


@pytest.mark.parametrize(("body", "kwargs", "status", "error_code"), [
    (b"{not json", {}, "400", "invalid_json"),
    (b'{"model": {}, "model": {}}', {}, "400", "duplicate_field"),
    (b"[]", {}, "400", "invalid_request"),
    (b"", {}, "400", "invalid_json"),
    (b"\xff\xfe\x00", {}, "400", "invalid_json"),
    (b"{}", {}, "400", "missing_field"),
    (b"{}", {"length": False}, "411", "length_required"),
    (b"{}", {"length": False, "headers": (("Transfer-Encoding", "chunked"),)}, "400", "invalid_request"),
    (b"{}", {"length": False, "headers": (("Content-Length", "soon"),)}, "400", "invalid_request"),
    (b"{}", {"length": False, "headers": (("Content-Length", "2"), ("Content-Length", "2"))}, "400",
     "invalid_request"),
    (b"{}", {"headers": (("Expect", "100-continue"),)}, "417", "expectation_not_supported"),
    (b"{}", {"content_type": "text/plain"}, "415", "unsupported_media_type"),
    (b"{}", {"content_type": None}, "415", "unsupported_media_type"),
])
def test_malformed_bodies_are_refused_with_json(http_service, body, kwargs, status, error_code):
    service, workspace = http_service()
    reply = call(service, "POST", "/api/v1/analyses", body=body, **kwargs)
    assert reply.status == status and reply.error["code"] == error_code
    assert service.manager._jobs == {}
    assert [entry.name for entry in workspace.iterdir()] == [_TOKEN]


def test_an_oversized_body_is_refused_without_being_read(http_service):
    service, workspace = http_service()
    request = wire("POST", "/api/v1/analyses", service.port, body=b"{}", token=service.token, length=False,
                   headers=(("Content-Length", str(1024 * 1024 + 1)),))
    reply = exchange(service.port, request)
    assert (reply.status, reply.error) == ("413", {"code": "size_limit", "path": "",
                                                   "message": "Requests are limited to 1 MiB."})
    assert service.manager._jobs == {}
    assert [entry.name for entry in workspace.iterdir()] == [_TOKEN]


def test_wrong_routes_and_methods_are_refused_with_json(http_service):
    service, _ = http_service()
    job, body = f"/api/v1/jobs/{uuid4().hex}", b"{}"
    cases = [
        (wire("GET", "/api/v1/analyses", service.port, token=service.token), "405", "method_not_allowed", "POST"),
        (wire("POST", "/api/v1/capabilities", service.port, body=body, token=service.token), "405",
         "method_not_allowed", "GET"),
        (wire("POST", job, service.port, body=body, token=service.token), "405", "method_not_allowed", "GET"),
        (wire("GET", job + "/", service.port, token=service.token), "404", "not_found", None),
        (wire("GET", job + "/extra", service.port, token=service.token), "404", "not_found", None),
        (wire("GET", "/api/v1/jobs/..%2fetc%2fpasswd", service.port, token=service.token), "400",
         "invalid_request", None),
        (wire("GET", "/api/v1/jobs/..%2Fetc%2Fpasswd/cancel", service.port, token=service.token), "400",
         "invalid_request", None),
        (wire("GET", "/api/v1/jobs/NOTHEX", service.port, token=service.token), "400", "invalid_request", None),
        (wire("GET", "/api/v1/jobs/" + "A" * 32, service.port, token=service.token), "400", "invalid_request", None),
        (wire("GET", "/api/v1/unknown", service.port, token=service.token), "404", "not_found", None),
        (wire("GET", "/api/v2/capabilities", service.port, token=service.token), "404", "not_found", None),
        (wire("GET", "/", service.port, token=service.token), "404", "not_found", None),
        (wire("PUT", "/api/v1/analyses", service.port, body=body, token=service.token), "501",
         "method_not_allowed", None),
        (wire("GET", "/" + "a" * 70000, service.port, token=service.token), "414", "size_limit", None),
        (b"GET / HTTP/9.9\r\n\r\n", "505", "invalid_request", None),
        (b"GET / HTTPx/1.0\r\n\r\n", "400", "invalid_request", None),
        (b"BOGUS\r\n\r\n", "400", "invalid_request", None),
        (b"GET /\r\n\r\n", "403", "host_rejected", None),
    ]
    for request, status, error_code, allow in cases:
        reply = exchange(service.port, request)
        assert (reply.version, reply.status) == ("HTTP/1.0", status), request[:60]
        assert set(reply.error) == {"code", "path", "message"} and reply.error["code"] == error_code, request[:60]
        assert reply.headers.get("allow") == allow, request[:60]
        assert reply.headers["content-type"] == "application/json", request[:60]
        assert reply.headers["connection"] == "close", request[:60]
        assert b"<html" not in reply.raw.lower() and b"Traceback" not in reply.raw, request[:60]
    assert service.manager._jobs == {}


def test_a_queue_that_is_full_refuses_the_next_submission(http_service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    service, _ = http_service(Limits(queue=1))
    running = submit(service, {"model": source("models/cantilever.json")}).payload["id"]
    started(service.manager, running)
    waiting = submit(service, {"model": source("models/thin-q4.json")})
    assert waiting.status == "202"
    refused = submit(service, {"model": source("models/thin-q4.json")})
    assert (refused.status, refused.error) == ("429", {"code": "queue_full", "path": "",
                                                       "message": "The queue is full; no job was created."})
    assert len(service.manager._jobs) == 2
    for identity in (running, waiting.payload["id"]):
        assert call(service, "POST", f"/api/v1/jobs/{identity}/cancel").payload["status"] == "cancelled"


def test_the_cancel_endpoint_ends_a_running_job(http_service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    service, workspace = http_service()
    identity = submit(service, {"model": source("models/cantilever.json")}).payload["id"]
    started(service.manager, identity)
    reply = call(service, "POST", f"/api/v1/jobs/{identity}/cancel")
    assert reply.status == "200" and reply.payload["status"] == "cancelled"
    assert reply.payload["error"]["code"] == "cancelled" and reply.payload["result"] is None
    assert call(service, "POST", f"/api/v1/jobs/{identity}/cancel").payload == reply.payload
    assert call(service, "GET", f"/api/v1/jobs/{identity}").payload == reply.payload
    assert [entry.name for entry in workspace.iterdir()] == [_TOKEN]


def test_protocol_input_and_job_errors_look_different_on_the_wire(http_service):
    service, _ = http_service()
    protocol = call(service, "GET", "/api/v1/capabilities", token=None)
    assert (protocol.status, protocol.error["code"]) == ("401", "unauthorized")
    invalid = submit(service, {"model": {"schema_version": "1.0"}})
    assert (invalid.status, invalid.error["code"], invalid.error["path"]) == ("400", "missing_field",
                                                                              "/model/problem_type")
    model = source("models/cantilever.json")
    model["model"]["length"] = 1e-280
    job = polled(service, submit(service, {"model": model}).headers["location"])
    assert (job.status, job.payload["status"]) == ("200", "failed")
    assert job.payload["error"] == {"code": "numerical_failure", "path": "",
                                    "message": "calculation exceeds the supported floating-point range",
                                    "stage": "solve"}
    diagnostic = call(service, "GET", f"/api/v1/artifacts/{job.payload['diagnostic_artifact_id']}")
    assert diagnostic.payload["solve_status"] == "numerical_failure"
    for response in (protocol, invalid, job):
        assert b"<html" not in response.raw.lower() and b"Traceback" not in response.raw


def test_a_client_that_leaves_before_the_reply_does_not_stop_its_job(http_service):
    service, workspace = http_service()
    request = wire("POST", "/api/v1/analyses", service.port, token=service.token,
                   body=json.dumps({"model": source("structures/portal.json")}).encode())
    exchange(service.port, request, read=False)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and not service.manager._jobs:
        time.sleep(0.01)
    [identity] = service.manager._jobs
    assert settled(service.manager, identity)["status"] == "succeeded"
    assert [entry.name for entry in workspace.iterdir() if entry.name != _TOKEN] != []


def test_an_abandoned_query_does_not_change_the_job(http_service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    service, _ = http_service()
    identity = submit(service, {"model": source("models/cantilever.json"), "timeout_seconds": 1}).payload["id"]
    started(service.manager, identity)
    exchange(service.port, wire("GET", f"/api/v1/jobs/{identity}", service.port, token=service.token), read=False)
    record = settled(service.manager, identity)
    assert (record["status"], record["error"]["code"]) == ("failed", "timeout")


def test_one_workspace_holds_one_service_at_a_time(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".anf-service-stale").mkdir()
    (workspace / ".anf-service-stale" / "request.json").write_text("{}")
    service = anf_service.Service(workspace)
    try:
        assert (workspace / ".anf-service-stale").exists() is False
        assert service.token_file == workspace / _TOKEN and service.token_file.read_text() == service.token
        if os.name != "nt":
            assert stat.S_IMODE(service.token_file.stat().st_mode) == 0o600
        live = workspace / ".anf-service-live"
        live.mkdir()
        with pytest.raises(anf_service.ServiceError) as caught:
            anf_service.Service(workspace)
        assert _TOKEN in str(caught.value)
        assert service.token_file.read_text() == service.token and live.exists()
        service.start()
        assert call(service, "GET", "/api/v1/capabilities").status == "200"
    finally:
        service.close()
    assert service.token_file.exists() is False
    again = anf_service.Service(workspace)
    again.close()
    assert again.token != service.token


def test_closing_the_service_cancels_unfinished_jobs(http_service, monkeypatch):
    stand_in(monkeypatch, _SLEEP)
    service, workspace = http_service()
    identity = submit(service, {"model": source("models/cantilever.json")}).payload["id"]
    started(service.manager, identity)
    service.close()
    record = service.manager.get(identity)
    assert (record["status"], record["error"]["code"]) == ("cancelled", "cancelled")
    assert list(workspace.iterdir()) == []
    with pytest.raises(OSError):
        socket.create_connection((_HOST, service.port), timeout=1).close()


def test_startup_failures_leave_no_token_behind(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    holder = anf_service.Service(workspace)
    taken = tmp_path / "taken"
    taken.mkdir()
    try:
        with pytest.raises(OSError):
            anf_service.Service(taken, port=holder.port)
        with pytest.raises(FileNotFoundError):
            anf_service.Service(tmp_path / "missing")
        (workspace / "not-a-directory").write_text("")
        with pytest.raises(ValueError):
            anf_service.Service(workspace / "not-a-directory")
        assert list(taken.iterdir()) == [] and sorted(entry.name for entry in workspace.iterdir()) == [
            _TOKEN, "not-a-directory"]
    finally:
        holder.close()


def test_an_unexpected_failure_is_a_json_500_without_a_traceback(http_service, monkeypatch, caplog):
    service, _ = http_service()

    def broken(identity):
        raise RuntimeError("secret detail of the service")

    monkeypatch.setattr(service.manager, "get", broken)
    reply = call(service, "GET", f"/api/v1/jobs/{uuid4().hex}")
    assert (reply.status, reply.error) == ("500", {"code": "internal_error", "path": "",
                                                   "message": "The service could not process the request."})
    assert reply.headers["connection"] == "close"
    assert b"Traceback" not in reply.raw and b"secret detail" not in reply.raw
    assert "unhandled error" in caplog.text
    assert call(service, "GET", "/api/v1/capabilities").status == "200"


def test_a_declared_body_that_never_arrives_is_refused(http_service, monkeypatch):
    assert anf_http._Handler.timeout == anf_http._READ_TIMEOUT == 10   # the shipped value
    monkeypatch.setattr(anf_http._Handler, "timeout", 0.5)              # shorter here: same path, less waiting
    service, _ = http_service()
    head = (f"POST /api/v1/analyses HTTP/1.0\r\nHost: {_HOST}:{service.port}\r\n"
            f"Authorization: Bearer {service.token}\r\n"
            "Content-Type: application/json\r\nContent-Length: 8\r\n\r\n").encode()   # no body follows
    with socket.create_connection((_HOST, service.port), timeout=10) as client:
        client.sendall(head)
        chunks = []
        while chunk := client.recv(65536):
            chunks.append(chunk)
    reply = Reply(b"".join(chunks))
    assert (reply.status, reply.error) == ("400", {"code": "invalid_request", "path": "",
                                                   "message": "The request body was not received in time."})
    assert service.manager._jobs == {}


def test_a_service_can_restart_on_its_port_right_after_it_stopped(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    first = anf_service.Service(workspace)
    first.start()
    try:
        port = first.port
        assert call(first, "GET", "/api/v1/capabilities").status == "200"   # a connection the server closed
    finally:
        first.close()
    second = anf_service.Service(workspace, port=port)   # no wait between stop and restart
    second.start()
    try:
        assert second.port == port and call(second, "GET", "/api/v1/capabilities").status == "200"
    finally:
        second.close()


def test_the_logs_name_the_job_but_not_its_declaration(http_service, caplog):
    caplog.set_level(logging.INFO, logger="anf.service")
    service, _ = http_service()
    model = source("models/cantilever.json")
    model["model"]["length"] = 123.456789
    reply = submit(service, {"model": model})
    final = polled(service, reply.headers["location"])
    text = caplog.text
    assert reply.payload["id"] in text and final.payload["analysis"]["input_hash"] in text
    assert "succeeded" in text and "POST" in text and "/api/v1/analyses" in text
    assert "123.456789" not in text and service.token not in text


def service_command(workspace):
    executable = Path(sysconfig.get_path("scripts")) / ("anf-service.exe" if os.name == "nt" else "anf-service")
    if Path(anf_service.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        assert executable.is_file(), "the package must install the anf-service command"
    base = [str(executable)] if executable.is_file() else [sys.executable, "-I", "-m", "anf.service"]
    return [*base, "--workspace", str(workspace), "--port", "0"]


def test_the_installed_command_starts_serves_and_stops(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    document = tmp_path / "model.json"
    document.write_text(json.dumps(source("models/cantilever.json")), encoding="utf-8")
    process = subprocess.Popen(service_command(workspace), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, cwd=tmp_path)
    watchdog = threading.Timer(60, process.kill)
    watchdog.start()
    try:
        ready = json.loads(process.stdout.readline())
        assert set(ready) == {"address", "token_file", "pid"} and type(ready["pid"]) is int
        if os.name != "nt":   # a Windows console-script launcher starts the interpreter as a child
            assert ready["pid"] == process.pid
        assert Path(ready["token_file"]) == workspace / _TOKEN
        token = (workspace / _TOKEN).read_text()
        address = ready["address"]
        assert address == f"http://{_HOST}:{int(address.rsplit(':', 1)[1])}"

        def fetch(method, path, data=None):
            request = urllib.request.Request(
                address + path, method=method, data=None if data is None else json.dumps(data).encode(),
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            # 30 s, not 10: a Windows CI leg can transiently stall a response
            # thread past 10 s (D42 section 4 — the installed-command poll,
            # three logged occurrences, retries green); the budget rides the
            # watchdog, not the per-request timeout.
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.headers.get("Location"), json.loads(response.read())

        assert fetch("GET", "/api/v1/capabilities")[2]["concurrency"] == 1
        status, location, _ = fetch("POST", "/api/v1/analyses", {"model": source("models/cantilever.json")})
        assert status == 202 and location.startswith("/api/v1/jobs/")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and fetch("GET", location)[2]["status"] not in _TERMINAL:
            time.sleep(0.02)
        record = fetch("GET", location)[2]
        assert record["status"] == "succeeded"
        cli = subprocess.run([sys.executable, "-I", "-m", "anf.cli", "solve", str(document), "--output", "cli",
                              "--json"], cwd=tmp_path, check=True, capture_output=True)
        assert json.loads(cli.stdout)["input_hash"] == record["analysis"]["input_hash"]
        assert manifest(tmp_path / "cli")["arrays_sha256"] == (
            manifest(workspace / record["result"]["artifact_id"])["arrays_sha256"])
    finally:
        if os.name == "nt":  # a Windows process cannot be asked to stop; it is terminated
            process.kill()
        else:
            process.send_signal(signal.SIGTERM)
        process.wait(30)
        watchdog.cancel()
    if os.name == "nt":
        assert (workspace / _TOKEN).exists()
    else:
        assert process.returncode == 0
        assert (workspace / _TOKEN).exists() is False
    assert "anf.service" in process.stderr.read()


def test_startup_arguments_are_checked(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert main(["--workspace", str(workspace), "--port", "0", "--max-job-seconds", "601"]) == 2
    assert main(["--workspace", str(workspace), "--port", "0", "--default-job-seconds", "0"]) == 2
    assert main(["--workspace", str(workspace)]) == 2
    assert main(["--workspace", str(tmp_path / "missing"), "--port", "0"]) == 2
    assert main(["--workspace", str(workspace), "--port", "http"]) == 2
    assert list(workspace.iterdir()) == []


def test_the_worker_dispatch_rejects_bad_invocations():
    usage = [sys.executable, "-I", "-m", "anf.service", "_worker"]
    assert subprocess.run(usage, capture_output=True).returncode == 2
    assert subprocess.run([*usage, "missing-directory"], capture_output=True).returncode == 1
