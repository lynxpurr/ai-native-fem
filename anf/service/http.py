"""Loopback-only HTTP front end of the optional local service: token-checked JSON under /api/v1."""

import argparse
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import signal
import socketserver
import sys
import threading

from ..application import _versions
from ..artifacts import _require_directory
from ..model import ModelValidationError, _JSON_LIMIT, _decode_json, _fields, validate_model
from .jobs import DEFAULT_TIMEOUT, MAX_TIMEOUT, _ARTIFACT_ID, JobManager, Limits, QueueFull

_LOG = logging.getLogger("anf.service")
_HOST = "127.0.0.1"
_READ_TIMEOUT = 10
_TOKEN_NAME = ".anf-service-token"
_CONCURRENCY = 1
_CODES = {400: "invalid_request", 404: "not_found", 405: "method_not_allowed", 408: "invalid_request",
          411: "length_required", 413: "size_limit", 414: "size_limit", 415: "unsupported_media_type",
          417: "expectation_not_supported", 429: "queue_full", 431: "size_limit", 501: "method_not_allowed",
          505: "invalid_request"}


class ServiceError(Exception):
    """The service cannot start on the requested workspace or port."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _UsageError(message)


class _UsageError(ValueError):
    pass


def _plain(value):
    """Turn the parser's exact decimals into floats, the conversion validation applies to them anyway."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "anf-service"
    sys_version = ""
    timeout = _READ_TIMEOUT
    _answered = True

    def version_string(self):
        return self.server_version

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def log_request(self, code="-", size="-"):
        _LOG.info("%s %r %s", getattr(self, "command", None), getattr(self, "path", ""), code)

    def log_message(self, format, *args):
        _LOG.warning("%s %r %s", getattr(self, "command", None), getattr(self, "path", ""), format % args)

    def send_error(self, code, message=None, explain=None):
        """Answer every refusal, including the parser's own, with the JSON error object."""
        self.close_connection = True
        self._fail(code, _CODES.get(code, "internal_error" if code >= 500 else "invalid_request"),
                   explain or message or str(code))

    def _handle(self, method):
        self.close_connection = True
        try:
            self._route(method)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            _LOG.info("client disconnected before the response: %s %r", method, getattr(self, "path", ""))
        except Exception:
            _LOG.exception("unhandled error in %s %r", method, getattr(self, "path", ""))
            if not self._answered:
                try:
                    self._fail(500, "internal_error", "The service could not process the request.")
                except OSError:
                    pass

    def _route(self, method):
        self._answered = False
        if self._refused(self.server.service):
            return
        route = self.path.partition("?")[0].split("/")
        if route[:3] != ["", "api", "v1"]:
            self._fail(404, "not_found", "Unknown resource.")
        elif route[3:] == ["capabilities"]:
            self._only(method, "GET", self._capabilities)
        elif route[3:] == ["analyses"]:
            self._only(method, "POST", self._submit)
        elif len(route) == 5 and route[3] == "jobs":
            identity = self._identity(route[4])
            if identity is not None:
                self._only(method, "GET", lambda: self._job(identity))
        elif len(route) == 6 and route[3] == "jobs" and route[5] == "cancel":
            identity = self._identity(route[4])
            if identity is not None:
                self._only(method, "POST", lambda: self._cancel(identity))
        elif len(route) == 5 and route[3] == "artifacts":
            identity = self._identity(route[4])
            if identity is not None:
                self._only(method, "GET", lambda: self._artifact(identity))
        else:
            self._fail(404, "not_found", "Unknown resource.")

    def _refused(self, service):
        """Apply the three gates every request passes: Host, Origin and the bearer token."""
        if self.headers.get("Host", "").lower() not in service.hosts:
            self._fail(403, "host_rejected", "The Host header must name this service's loopback address and port.")
            return True
        if "Origin" in self.headers:
            self._fail(403, "origin_rejected", "Requests from a browser origin are not accepted.")
            return True
        scheme, _, credential = self.headers.get("Authorization", "").partition(" ")
        presented = credential.strip() if scheme.lower() == "bearer" else ""
        if not presented or not hmac.compare_digest(presented.encode("utf-8"), service.token.encode("ascii")):
            self._fail(401, "unauthorized", "A valid bearer token is required.",
                       headers=(("WWW-Authenticate", "Bearer"),))
            return True
        return False

    def _identity(self, text):
        if _ARTIFACT_ID.fullmatch(text) is None:
            self._fail(400, "invalid_request", "Expected a 32-digit lowercase hexadecimal ID.")
            return None
        return text

    def _only(self, method, allowed, action):
        if method != allowed:
            self._fail(405, "method_not_allowed", f"Only {allowed} is supported here.", headers=(("Allow", allowed),))
        else:
            action()

    def _capabilities(self):
        limits = self.server.service.manager.limits
        self._send(200, {"version": _versions()["anf"], "default_job_seconds": limits.default_timeout,
                         "max_job_seconds": limits.max_timeout, "request_bytes": _JSON_LIMIT,
                         "queue": limits.queue, "concurrency": _CONCURRENCY})

    def _submit(self):
        if "Transfer-Encoding" in self.headers:
            self._fail(400, "invalid_request", "Send the request body with a Content-Length.")
            return
        if "Expect" in self.headers:
            self._fail(417, "expectation_not_supported", "An Expect header is not supported.")
            return
        lengths = self.headers.get_all("Content-Length") or []
        if not lengths:
            self._fail(411, "length_required", "A Content-Length is required.")
            return
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self._fail(400, "invalid_request", "Content-Length must be one non-negative integer.")
            return
        length = int(lengths[0])
        if length > _JSON_LIMIT:
            self._fail(413, "size_limit", "Requests are limited to 1 MiB.")
            return
        if self.headers.get_content_type() != "application/json":
            self._fail(415, "unsupported_media_type", "Send the request as application/json.")
            return
        try:
            payload = self.rfile.read(length)
        except TimeoutError:
            self._fail(400, "invalid_request", "The request body was not received in time.")
            return
        try:
            document = _decode_json(payload)
            if not isinstance(document, dict):
                raise ModelValidationError("", "invalid_request", "expected a JSON object")
            request = _fields(_plain(document), "", ("model",), {"options": None, "timeout_seconds": None})
            try:
                validate_model(request["model"])
            except ModelValidationError as error:
                raise ModelValidationError("/model" + error.path, error.code, error.message) from None
            record = self.server.service.manager.submit(request["model"], request["options"],
                                                        request["timeout_seconds"])
        except ModelValidationError as error:
            self._fail(400, error.code, error.message, error.path)
            return
        except QueueFull:
            self._fail(429, "queue_full", "The queue is full; no job was created.")
            return
        self._send(202, record, headers=(("Location", f"/api/v1/jobs/{record['id']}"),))

    def _job(self, identity):
        record = self.server.service.manager.get(identity)
        if record is None:
            self._fail(404, "not_found", "Unknown job.")
        else:
            self._send(200, record)

    def _cancel(self, identity):
        record = self.server.service.manager.cancel(identity)
        if record is None:
            self._fail(404, "not_found", "Unknown job.")
        else:
            self._send(200, record)

    def _artifact(self, identity):
        summary = self.server.service.manager.artifact(identity)
        if summary is None:
            self._fail(404, "not_found", "Unknown artifact.")
        else:
            self._send(200, summary)

    def _fail(self, status, code, message, path="", headers=()):
        self._send(status, {"error": {"code": code, "path": path, "message": message}}, headers)

    def _send(self, status, payload, headers=()):
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("ascii")
        # After a parser refusal the library still assumes HTTP/0.9 and would send no status line.
        self.request_version = self.protocol_version
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self._answered = True
        if self.command != "HEAD":
            self.wfile.write(body)


class _Server(ThreadingHTTPServer):
    # The library's address reuse lets a second listener bind a port that is already taken on
    # Windows, so only POSIX keeps it (measured in CI on 2026-11-29: the second bind succeeded).
    allow_reuse_address = os.name != "nt"

    def __init__(self, service, port):
        super().__init__((_HOST, port), _Handler)
        self.service = service

    def server_bind(self):
        """Bind without the library's reverse name lookup, so start-up never waits on a resolver."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        _LOG.exception("request from %s failed", client_address[0])


class Service:
    """One instance of the service: a job manager, a per-run token and a loopback listener."""

    def __init__(self, workspace, port=0, limits=None):
        self.workspace = Path(workspace).resolve(strict=True)
        _require_directory(self.workspace)
        self.token = secrets.token_hex(32)
        self.token_file = self.workspace / _TOKEN_NAME
        try:
            descriptor = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ServiceError(f"{self.token_file} already exists: another instance may be using this workspace, "
                               "or one stopped without cleaning up. Check that none is running, then remove the "
                               "file.") from None
        with os.fdopen(descriptor, "w", encoding="ascii") as stream:
            stream.write(self.token)
        try:
            # Only now, with the workspace locked, may leftover staging directories be removed.
            self.manager = JobManager(self.workspace, limits)
            self._server = _Server(self, port)
            self.port = self._server.server_address[1]
        except BaseException:
            self.token_file.unlink(missing_ok=True)
            raise
        self.url = f"http://{_HOST}:{self.port}"
        self.hosts = frozenset((f"{_HOST}:{self.port}", f"localhost:{self.port}"))
        self._thread = None
        self._closed = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    def start(self):
        """Serve in a background thread until close() is called."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._server.serve_forever, name="anf-service-http", daemon=True)
            self._thread.start()

    def serve(self):
        """Serve in the calling thread until interrupted."""
        self._server.serve_forever()

    def close(self):
        """Stop accepting requests, cancel unfinished jobs and remove the token file."""
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join()
        self.manager.shutdown()
        self._server.server_close()
        self.token_file.unlink(missing_ok=True)


def _stop(signum, frame):
    raise SystemExit(0)


def main(argv=None):
    """Launch the optional local service and serve until it is interrupted."""
    parser = _Parser(prog="anf-service", description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="existing writable artifact directory")
    parser.add_argument("--port", type=int, required=True, help="loopback port; 0 lets the system choose")
    parser.add_argument("--default-job-seconds", type=int, default=DEFAULT_TIMEOUT,
                        help="time budget of a job that names none")
    parser.add_argument("--max-job-seconds", type=int, default=MAX_TIMEOUT, help="largest budget a job may name")
    try:
        args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    except _UsageError as error:
        print(f"anf-service: {error}", file=sys.stderr)
        return 2
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        service = Service(args.workspace, args.port, Limits(args.default_job_seconds, args.max_job_seconds))
    except (OSError, ValueError, ServiceError) as error:
        print(f"anf-service: {error}", file=sys.stderr)
        return 2
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    print(json.dumps({"address": service.url, "token_file": str(service.token_file), "pid": os.getpid()}), flush=True)
    try:
        service.serve()
    except KeyboardInterrupt:
        pass
    finally:
        service.close()
    return 0
