"""In-memory job table that runs one analysis at a time in an isolated worker process."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from uuid import uuid4

from ..artifacts import ArtifactError, _read_regular, _require_directory, load_result
from ..mcp_server import _bounded, _result_summary
from ..model import (ModelValidationError, _JSON_LIMIT, _choice, _count, _fields, canonical_input_hash,
                     validate_model)
from ..verification import _CLASSICAL_REFERENCES, _STRUCTURE_REFERENCE
from .worker import ARTIFACT, REQUEST, RESPONSE

DEFAULT_TIMEOUT = 120
MAX_TIMEOUT = 600
QUEUE_LIMIT = 16
TERMINAL = frozenset(("succeeded", "failed", "cancelled"))
_STAGING_PREFIX = ".anf-service-"
_ARTIFACT_ID = re.compile(r"[0-9a-f]{32}")
_DISCARD_TIMEOUT = 5.0
_DISCARD_PAUSE = 0.05
_IN_USE = frozenset((5, 32, 145))  # Windows: access denied, sharing violation, directory not empty
_WORKER_ARGUMENTS = ("-m", "anf.service", "_worker")
_LOG = logging.getLogger("anf.service")


class QueueFull(Exception):
    """The queue already holds its maximum number of waiting jobs."""


@dataclass(frozen=True)
class Limits:
    """Resource budget of one service instance; no value may exceed its design candidate."""

    default_timeout: int = DEFAULT_TIMEOUT
    max_timeout: int = MAX_TIMEOUT
    queue: int = QUEUE_LIMIT

    def __post_init__(self):
        if not all(type(value) is int for value in (self.default_timeout, self.max_timeout, self.queue)):
            raise ValueError("limits must be integers")
        if (not 1 <= self.default_timeout <= DEFAULT_TIMEOUT
                or not self.default_timeout <= self.max_timeout <= MAX_TIMEOUT):
            raise ValueError("time limits must be integers with 1 <= default <= "
                             f"{DEFAULT_TIMEOUT}, default <= maximum <= {MAX_TIMEOUT}")
        if not 1 <= self.queue <= QUEUE_LIMIT:
            raise ValueError(f"the queue limit must be from 1 to {QUEUE_LIMIT}")


class _Job:
    """One analysis; `lock` makes completion and cancellation mutually exclusive."""

    def __init__(self, record, request, timeout):
        self.record = record
        self.request = request
        self.timeout = timeout
        self.lock = threading.Lock()
        self.process = None
        self.staging = None


def _worker_command():
    """Return the command line and environment that start one isolated interpreter.

    On Windows a venv's python.exe is a launcher that runs the real interpreter as a child
    process, and ending the launcher can leave that child running. There the worker is started
    as the real interpreter itself, told about its environment the way the launcher does.
    """
    executable, environment = sys.executable, None
    base = sys._base_executable
    if sys.platform == "win32" and base != executable and os.path.isfile(base):
        executable, environment = base, {**os.environ, "__PYVENV_LAUNCHER__": executable}
    return [executable, "-I", *_WORKER_ARGUMENTS], environment


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _error(code, path, message, stage):
    return {"code": code, "path": path, "message": message, "stage": stage}


def _worker_error():
    return _error("worker_error", "", "The local worker did not complete a usable result.", "worker")


def _cancelled(running, cause):
    when = "while it was running" if running else "before it started"
    return _error("cancelled", "", f"{cause} {when}.", "solve" if running else "queue")


def _request(model, options, timeout_seconds, limits):
    """Validate a submission without solving it; return the worker request and the record's analysis fields."""
    spec = validate_model(model)
    options = _fields({} if options is None else options, "/options", (), {"reference": None, "backend": "dense"})
    backend = _choice(options["backend"], "/options/backend", ("dense", "scipy"), "unsupported_backend")
    structural = spec.schema_version == "1.1"
    references = (_STRUCTURE_REFERENCE.id,) if structural else _CLASSICAL_REFERENCES
    reference = options["reference"]
    if reference is not None and (not isinstance(reference, str) or reference not in references):
        raise ModelValidationError("/options/reference", "unsupported_reference",
                                   "expected null or a registered ID for this model schema"
                                   if structural else "expected null or an ID from REFERENCE_REGISTRY")
    timeout = (limits.default_timeout if timeout_seconds is None
               else _count(timeout_seconds, "/timeout_seconds", 1, limits.max_timeout))
    try:
        request = json.dumps({"model": model, "options": {"reference": reference, "backend": backend}},
                             allow_nan=False).encode("utf-8")
    except (TypeError, ValueError):
        raise ModelValidationError("", "invalid_request", "expected a JSON request") from None
    if len(request) > _JSON_LIMIT:
        raise ModelValidationError("", "size_limit", "Requests are limited to 1 MiB.")
    analysis = {"input_hash": canonical_input_hash(spec), "schema_version": spec.schema_version,
                "reference": reference, "backend": backend}
    return request, analysis, timeout


def _response(job, code):
    """Read the worker's response; anything else counts as an abnormal exit."""
    if code:
        raise ValueError(f"worker exit code {code}")
    response = json.loads(_read_regular(job.staging / RESPONSE, _JSON_LIMIT))
    if not isinstance(response, dict) or response.get("kind") not in ("result", "error"):
        raise ValueError("unexpected worker response")
    if response["kind"] == "error":
        error = response["error"]
        if (not isinstance(error, dict)
                or not all(isinstance(error.get(key), str) for key in ("code", "path", "message"))):
            raise ValueError("unexpected worker error")
    return response


def _finish(job, status, error):
    job.record.update(status=status, error=error, finished_at=_now())
    _announce(job)


def _announce(job):
    """Log a job's ID, status and input hash; never its declaration."""
    record = job.record
    _LOG.info("job %s %s %s", record["id"], record["status"], record["analysis"]["input_hash"])


def _discard(job):
    """Drop a job's staging directory.

    On Windows the directory of a worker that was just killed can stay in use for a
    moment, so a sharing violation is retried for a short time before it is raised.
    """
    if job.staging is None:
        return
    path, deadline = job.staging, time.monotonic() + _DISCARD_TIMEOUT
    while True:
        try:
            shutil.rmtree(path)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in _IN_USE or time.monotonic() >= deadline:
                raise
            time.sleep(_DISCARD_PAUSE)
        else:
            job.staging = None
            return


def _terminate(job, status, error):
    """End a running job by force: kill its worker, wait for the exit, then drop the staging directory."""
    try:
        job.process.kill()
    except OSError:
        pass
    try:
        job.process.wait()
    finally:
        _finish(job, status, error)
    _discard(job)


class JobManager:
    """Queue analyses, run one at a time in isolated workers and publish their artifacts."""

    def __init__(self, workspace, limits=None):
        self.workspace = Path(workspace).resolve(strict=True)
        _require_directory(self.workspace)
        self.limits = Limits() if limits is None else limits
        self._jobs = {}
        self._queue = deque()
        self._condition = threading.Condition()
        self._runner = None
        self._closing = False
        self._clear_staging()

    def submit(self, model, options=None, timeout_seconds=None):
        """Validate a declaration and queue it; return the job record as accepted."""
        request, analysis, timeout = _request(model, options, timeout_seconds, self.limits)
        with self._condition:
            if self._closing:
                raise RuntimeError("the job manager is closed")
            waiting = sum(job.record["status"] == "queued" for job in self._jobs.values())
            if waiting >= self.limits.queue:
                raise QueueFull("the queue is full")
            identity = uuid4().hex
            record = {"id": identity, "status": "queued", "analysis": analysis, "timeout_seconds": timeout,
                      "created_at": _now(), "started_at": None, "finished_at": None, "error": None,
                      "result": None}
            self._jobs[identity] = _Job(record, request, timeout)
            self._queue.append(identity)
            if self._runner is None:
                self._runner = threading.Thread(target=self._loop, name="anf-service-jobs", daemon=True)
                self._runner.start()
            self._condition.notify_all()
        return deepcopy(record)

    def get(self, job_id):
        """Return a copy of a job record, or None for an unknown ID."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        with job.lock:
            return deepcopy(job.record)

    def cancel(self, job_id):
        """Cancel a job; a job that already reached a terminal state is returned unchanged."""
        job = self._jobs.get(job_id)
        if job is None:
            return None
        with job.lock:
            status = job.record["status"]
            if status == "queued":
                _finish(job, "cancelled", _cancelled(False, "The job was cancelled"))
            elif status == "running":
                _terminate(job, "cancelled", _cancelled(True, "The job was cancelled"))
            return deepcopy(job.record)

    def artifact(self, artifact_id):
        """Return the bounded summary of a published artifact, or None when it is unknown."""
        if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
            return None
        try:
            summary = _result_summary(load_result(self.workspace / artifact_id))
        except ArtifactError:
            return None
        return _bounded({**summary, "artifact_id": artifact_id})[0]

    def shutdown(self):
        """Cancel every unfinished job and stop the runner."""
        with self._condition:
            self._closing = True
            self._queue.clear()
            self._condition.notify_all()
            runner = self._runner
        for job in list(self._jobs.values()):
            with job.lock:
                status = job.record["status"]
                if status == "queued":
                    _finish(job, "cancelled", _cancelled(False, "The service stopped"))
                elif status == "running":
                    _terminate(job, "cancelled", _cancelled(True, "The service stopped"))
        if runner is not None:
            runner.join()

    def _clear_staging(self):
        """Drop staging directories left by an earlier process; files and published artifacts stay."""
        for entry in self.workspace.iterdir():
            if entry.name.startswith(_STAGING_PREFIX) and entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)

    def _loop(self):
        while True:
            with self._condition:
                while not self._queue and not self._closing:
                    self._condition.wait()
                if not self._queue:
                    return
                job = self._jobs[self._queue.popleft()]
            try:
                self._run(job)
            except Exception:  # a defect must strand neither this job nor the runner
                with job.lock:
                    if job.record["status"] not in TERMINAL:
                        _finish(job, "failed", _worker_error())
                traceback.print_exc()

    def _run(self, job):
        with job.lock:
            if job.record["status"] != "queued":
                return
            try:
                job.staging = Path(tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=self.workspace))
                (job.staging / REQUEST).write_bytes(job.request)
                command, environment = _worker_command()
                job.process = subprocess.Popen([*command, str(job.staging)], cwd=job.staging,
                                               env=environment, stdin=subprocess.DEVNULL,
                                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                _finish(job, "failed", _worker_error())
                _discard(job)
                return
            job.record.update(status="running", started_at=_now())
        try:
            code = job.process.wait(timeout=job.timeout)
        except subprocess.TimeoutExpired:
            with job.lock:
                if job.record["status"] == "running":
                    _terminate(job, "failed",
                               _error("timeout", "", f"The job exceeded its budget of {job.timeout} seconds.", "solve"))
            return
        with job.lock:
            if job.record["status"] == "running":
                self._collect(job, code)

    def _collect(self, job, code):
        """Publish the worker's artifact first, then let the record reach its terminal state."""
        try:
            response = _response(job, code)
            if response["kind"] == "error":
                _finish(job, "failed", {**response["error"], "stage": "validation"})
                _discard(job)
                return
            bundle = load_result(job.staging / ARTIFACT)
            identity = uuid4().hex
            summary = _bounded({**_result_summary(bundle), "artifact_id": identity})[0]
            failure = (None if bundle.solve_status != "numerical_failure"
                       else _error("numerical_failure", "", bundle.diagnostics[0]["message"], "solve"))
            destination = self.workspace / identity
            if os.path.lexists(destination):
                raise ArtifactError("artifact ID is already in use")
            (job.staging / ARTIFACT).rename(destination)
        except (ArtifactError, KeyError, TypeError, ValueError, OSError):
            _finish(job, "failed", _worker_error())
            _discard(job)
            return
        if failure is None:
            job.record.update(status="succeeded", result=summary, finished_at=_now())
        else:
            job.record.update(status="failed", error=failure, diagnostic_artifact_id=identity, finished_at=_now())
        _announce(job)
        _discard(job)
