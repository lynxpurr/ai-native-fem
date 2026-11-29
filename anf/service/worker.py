"""Isolated job worker for the optional local service."""

import json
from pathlib import Path

from ..application import run_analysis
from ..artifacts import ArtifactError, _read_regular, save_result
from ..model import _JSON_LIMIT, ModelValidationError

REQUEST = "request.json"
RESPONSE = "response.json"
ARTIFACT = "artifact"


def _worker(staging):
    """Solve the staged request once; return 0 when a response file was written."""
    staging = Path(staging)
    try:
        request = json.loads(_read_regular(staging / REQUEST, _JSON_LIMIT))
        model, options = request["model"], request["options"]
    except (ArtifactError, KeyError, TypeError, ValueError):
        return 1
    try:
        result = run_analysis(model, options)
        save_result(result, staging, ARTIFACT)
    except ModelValidationError as error:
        response = {"kind": "error",
                    "error": {"code": error.code, "path": error.path, "message": error.message}}
    else:
        response = {"kind": "result"}
    (staging / RESPONSE).write_text(json.dumps(response, allow_nan=False), encoding="utf-8")
    return 0
