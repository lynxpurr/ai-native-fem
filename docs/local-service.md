# Run the optional local service

The base installation includes an optional loopback HTTP service. Start it
explicitly when a program or script wants to queue analyses; the `anf`
command and the MCP server run without it, and nothing imports the service
unless the service or its launcher is used. It adds no dependency of its own,
so it needs neither the `mcp` nor the `sparse` extra.

The service validates a model, runs one analysis at a time in an isolated
worker process and publishes the result as a normal artifact directory in the
workspace. It binds `127.0.0.1` only, requires a per-run bearer token and
answers every request with JSON.

## Start the service

Install a prerelease wheel from the [GitHub Releases
page](https://github.com/lynxpurr/ai-native-fem/releases), then run from an
active environment:

```sh
anf-service --workspace PATH --port 0
```

`PATH` is an existing, writable directory for artifacts. Port `0` lets the
system choose a free loopback port; pass a fixed port when a client needs to
know it in advance. The service prints one JSON ready line on stdout and
writes logs to stderr:

```json
{"address": "http://127.0.0.1:53217", "token_file": "/path/to/workspace/.anf-service-token", "pid": 1234}
```

Stop it with Ctrl-C. On POSIX a `SIGTERM` also stops it cleanly; both remove
the token file and cancel unfinished jobs.

`python -m anf.service --workspace PATH --port 0` starts the same service.

### One instance per workspace

The service creates `PATH/.anf-service-token` exclusively when it starts. If
the file already exists, startup fails with a message naming it. A leftover
token file usually means an instance stopped without cleaning up or another
one is still running: check that no `anf-service` process uses the workspace,
then remove the file and start again. Do not run two services on one workspace.

### Keep the port available

While the service listens, the loopback port is exclusive, including on
Windows. Stop the service before starting another one on the same fixed port.

## Authenticate every request

Every request passes three gates, in this order:

1. `Host` must be `127.0.0.1:PORT` or `localhost:PORT`, where `PORT` is the
   listening port. Anything else is refused with `403 host_rejected`.
2. A request carrying any `Origin` header is refused with `403 origin_rejected`.
   This keeps browser pages from reaching the service through the local port.
3. `Authorization: Bearer <token>` is required. A missing or wrong token is
   refused with `401 unauthorized` and a `WWW-Authenticate: Bearer` header.

Read the token from the file named in the ready line. File permissions are
`0600` where the platform supports them. The token is a per-run secret;
protect it like any local credential. Any local process able to read it can
use the service.

```sh
TOKEN=$(cat PATH/.anf-service-token)
```

## Request rules

- The server speaks HTTP/1.0 and closes the connection after each response.
  Send one request per connection.
- Every response, including a refusal by the HTTP parser, is a JSON object.
- A `POST` body must be `application/json` with exactly one `Content-Length`
  of at most 1 MiB. `Transfer-Encoding` (chunked bodies) and `Expect` are
  refused. The server reads a request line within 10 seconds.
- Job and artifact IDs are 32 lowercase hexadecimal digits; any other ID is a
  `400 invalid_request`, and a well-formed unknown ID is `404 not_found`.

## API

The API lives under `/api/v1`.

| Request | Meaning |
| --- | --- |
| `GET /api/v1/capabilities` | Package version and the limits below. |
| `POST /api/v1/analyses` | Validate and queue one analysis; `202` with the job record and a `Location` header. |
| `GET /api/v1/jobs/{id}` | The job record. |
| `POST /api/v1/jobs/{id}/cancel` | Cancel a queued or running job and return its record. |
| `GET /api/v1/artifacts/{id}` | The bounded summary of a published artifact; never file bytes. |

Submit the same `model` declaration that `anf.application.run_analysis`
accepts: schema 1.0 beam/plate or schema 1.1 planar structures. `options` may
carry `reference` (a registered ID or `null`) and `backend` (`dense` or
`scipy`). The `scipy` backend needs the `sparse` extra; without it the job
ends `failed` with `backend_unavailable`. `timeout_seconds` overrides the
default job budget.

```json
{
  "model": {"schema_version": "1.0", "units": "SI", "...": "..."},
  "options": {"reference": "cantilever.closed-form.v1", "backend": "dense"},
  "timeout_seconds": 60
}
```

A job record looks like this; `analysis` carries the input fingerprint, the
schema version and the resolved options:

```json
{
  "id": "0f0e6a6c0b7f4a0a9d7b6f0a1c2d3e4f",
  "status": "queued",
  "analysis": {"input_hash": "<sha256>", "schema_version": "1.0",
               "reference": "cantilever.closed-form.v1", "backend": "dense"},
  "timeout_seconds": 60,
  "created_at": "2026-11-29T12:00:00.437Z",
  "started_at": null, "finished_at": null,
  "error": null, "result": null
}
```

### Job states

A job moves from `queued` to `running` and ends in `succeeded`, `failed` or
`cancelled`; a terminal record never changes again. Cancelling a finished job
returns its record unchanged. Only one job runs at a time. Up to 16 jobs may
wait; a submission that would exceed that is refused with `429 queue_full` and
creates no job.

- A declaration, option or timeout error is refused at submission with `400`
  and no job is created.
- `succeeded` means the worker finished and published an artifact. It does
  not mean verification passed; read `result.verification_status`, as with the
  CLI exit-code rule.
- A numerical failure is a `failed` record whose `error` names the diagnostic
  and whose `diagnostic_artifact_id` points at the saved diagnostic artifact.
- A job that exceeds its time budget is `failed` with a timeout error; a
  cancelled job is `cancelled` and leaves no published artifact.

A client that disconnects after submission does not cancel its job; only the
cancel endpoint cancels. If a reply is lost, read the job record again.

Completed records carry `result`, the same bounded summary that
`GET /api/v1/artifacts/{id}` returns: `kind`, `input_hash`, `solve_status`,
`verification_status`, `relative_residual`, `strain_energy`, `diagnostics`
and `artifact_id`, plus `schema_version` for planar structures.

### Errors

An error response is `{"error": {"code": ..., "path": ..., "message": ...}}`.

| Status | Code | When |
| --- | --- | --- |
| 400 | `invalid_request` | Malformed body, bad ID or timeout, an option outside its domain, an invalid declaration or an oversized request found during validation. |
| 401 | `unauthorized` | Missing or wrong bearer token. |
| 403 | `host_rejected`, `origin_rejected` | The first two gates. |
| 404 | `not_found` | Unknown route, job or artifact. |
| 405 | `method_not_allowed` | Wrong method for the route; the reply carries `Allow`. |
| 411 | `length_required` | No `Content-Length` on a submission. |
| 413 | `size_limit` | Body over 1 MiB. |
| 414, 431 | `size_limit` | Request line or headers too large. |
| 415 | `unsupported_media_type` | Body not declared `application/json`. |
| 417 | `expectation_not_supported` | An `Expect` header was sent. |
| 429 | `queue_full` | The waiting queue is full. |
| 500 | `internal_error` | An unexpected failure; the traceback stays in the server log. |

## Limits

| Limit | Value | Flag |
| --- | --- | --- |
| Default job budget | 120 seconds | `--default-job-seconds` |
| Largest job budget | 600 seconds | `--max-job-seconds` |
| Waiting jobs | 16 | none |
| Request body | 1 MiB | none |
| Read timeout | 10 seconds | none |
| Concurrent jobs | 1 | none |
| Concurrent connections | no limit; one thread per connection | none |

The two budget flags can only lower the limits. The budgets cover time, queue
depth, request size and concurrency. They do not limit a worker's memory; a
memory limit is a separate design. No cap applies to concurrent
connections: the service is in your user account on the loopback interface,
so the token, the Host/Origin gates and your account's isolation are the
protection, not a connection count.

## Talk to it with curl

Start the service in one terminal, then use a second one:

```sh
TOKEN=$(cat PATH/.anf-service-token)
BASE=http://127.0.0.1:53217

curl -s -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/capabilities"

curl -s -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  --data-binary @request.json "$BASE/api/v1/analyses"

curl -s -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/jobs/<id>"
curl -s -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/artifacts/<artifact-id>"
curl -s -X POST -H "Authorization: Bearer $TOKEN" "$BASE/api/v1/jobs/<id>/cancel"
```

`request.json` is the submission object shown above. A finished `succeeded`
job prints its `result`; the artifact directory is `PATH/<artifact-id>`.

## Write a client

The example in the matching source distribution starts the service
in-process with `anf.service.Service`, reads the token file, submits the
cantilever, waits for the terminal job state and reads the artifact summary:

```sh
python examples/service/cantilever.py
```

It prints the capabilities, the verification status and the artifact ID. Use
`anf.artifacts.load_result` to read the numeric arrays from the artifact
directory; the HTTP API intentionally returns summaries only.

## Windows

- The ready line's `pid` is the process serving requests. When the service is
  started through the installed `anf-service` command, that command is a
  launcher that runs the interpreter as a child, so the pid of the launcher
  process can differ. The service's own pid is the meaningful one.
- The loopback port is exclusive while the service listens.
- Stop the service from its console with Ctrl-C. If a program starts it with
  `subprocess`, stopping it must reach the interpreter, not only a launcher;
  the in-process `Service` avoids the issue entirely.

## What it does not do

- It listens on loopback only, has no TLS and no user accounts.
- It accepts one static analysis per job: schema 1.0 beam/plate or schema 1.1
  planar structures with a reference and/or backend option. Load cases, modal,
  harmonic, transient, buckling, studies, parameter grids and mesh import are
  not exposed.
- Jobs live in memory and end with the process. Artifacts are ordinary result
  directories, kept until you delete them; staged worker output is cleaned at
  start-up and after each job.
- It returns result summaries, never file bytes, and it never logs the model
  declaration or the token.