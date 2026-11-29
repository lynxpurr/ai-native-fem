"""Submit the cantilever to the local service, wait for it and read the artifact summary."""

import http.client
import json
from pathlib import Path
import tempfile
import time

from anf.service import Service

MODEL = Path(__file__).resolve().parents[1] / "models" / "cantilever.json"
TERMINAL = ("succeeded", "failed", "cancelled")


def call(service, token, method, path, document=None):
    """One request on its own connection, as the HTTP/1.0 service expects."""
    body = None if document is None else json.dumps(document).encode("utf-8")
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(body))
    connection = http.client.HTTPConnection("127.0.0.1", service.port, timeout=30)
    try:
        connection.request(method, path, body=body, headers=headers)
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        connection.close()


def wait(service, token, identity, seconds=60.0):
    """Poll the job record until it reaches a terminal state."""
    deadline = time.monotonic() + seconds
    while True:
        status, job = call(service, token, "GET", f"/api/v1/jobs/{identity}")
        if status != 200:
            raise RuntimeError(f"job lookup failed: {status} {job}")
        if job["status"] in TERMINAL:
            return job
        if time.monotonic() > deadline:
            raise TimeoutError(f"job {identity} did not finish within {seconds} seconds")
        time.sleep(0.1)


def main():
    workspace = tempfile.mkdtemp(prefix="anf-service-example-")
    model = json.loads(MODEL.read_bytes())
    with Service(workspace, port=0) as service:
        token = service.token_file.read_text(encoding="ascii").strip()
        status, capabilities = call(service, token, "GET", "/api/v1/capabilities")
        assert status == 200, capabilities
        print("capabilities:", json.dumps(capabilities))

        status, job = call(service, token, "POST", "/api/v1/analyses", {
            "model": model,
            "options": {"reference": "cantilever.closed-form.v1"},
            "timeout_seconds": 60,
        })
        assert status == 202, job
        print("submitted:", job["id"], job["status"])

        finished = wait(service, token, job["id"])
        assert finished["status"] == "succeeded", finished
        result = finished["result"]
        print("finished:", result["verification_status"], result["relative_residual"])

        status, artifact = call(service, token, "GET", f"/api/v1/artifacts/{result['artifact_id']}")
        assert status == 200, artifact
        print("artifact:", artifact["artifact_id"], artifact["solve_status"])
    print("workspace:", workspace, "(remove it when you are done)")


if __name__ == "__main__":
    main()