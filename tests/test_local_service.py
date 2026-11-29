"""Exercise the optional local job service in process, with real and stand-in workers."""

from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from anf.application import run_analysis
from anf.artifacts import load_result, save_result
from anf.model import ModelValidationError, canonical_input_hash
from anf.service import jobs
from anf.service.jobs import JobManager, Limits, QueueFull

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_TERMINAL = frozenset(("succeeded", "failed", "cancelled"))
_SLEEP = "import time\ntime.sleep(60)"
_WORKER_ERROR = {"code": "worker_error", "path": "",
                 "message": "The local worker did not complete a usable result.", "stage": "worker"}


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
    assert [entry.name for entry in workspace.iterdir()] == [identity]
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
