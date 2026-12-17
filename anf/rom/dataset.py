"""Teacher dataset generation and manifests for the projection ROM layer.

The first approved teacher family (ANF-022 design D37-1) is the released
schema 1.0 plate solver itself: ``mitc4_rectangle`` with hard simply
supported edges, the configuration carried by the validation record's
255-term continuous-series evidence. The family is the only one
``generate_dataset`` accepts; anything else is rejected deterministically.

Every sample records its input fingerprint (the public
``anf.verification.input_parameters`` canonicalization), the solver status
and relative residual, a float64 little-endian sha256 of the deflection
field and the fold assigned by the machine-readable split rule. Wall-clock
times are recorded but excluded from the dataset digest, which covers the
stable fields only (D37-4): regeneration on the same platform and
environment reproduces the digest exactly, and cross-platform comparisons
go through the digest rather than byte equality.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite

import numpy as np

from ..plate import Plate, PlateResult, solve_plate
from ..verification import input_parameters

ENERGY_FLOOR = 1e-9  # joule; frozen denominator for scaled_absolute energy rows

PLATE_MITC4_HSS_V1 = "plate_mitc4_hss.v1"

_FAMILY_SPECS: dict[str, dict] = {
    PLATE_MITC4_HSS_V1: {
        "young_modulus": 70e9,
        "length_y": 1.0,
        "support": "hard_simply_supported",
        "formulation": "mitc4_rectangle",
        "parameters": ("thickness", "poisson_ratio", "length_x"),
        "observable": "deflection",
    },
}


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(obj) -> str:
    return sha256(_canonical(obj).encode("utf-8")).hexdigest()


def field_digest(values) -> str:
    """sha256 of the deflection field as little-endian float64 bytes."""
    array = np.ascontiguousarray(values, dtype="<f8")
    return sha256(array.tobytes()).hexdigest()


@dataclass(frozen=True)
class GridSpec:
    """One dataset instance of an approved family (all values frozen)."""

    family: str
    thickness: tuple[float, ...]
    poisson_ratio: tuple[float, ...]
    length_x: tuple[float, ...]
    pressure: float = 1000.0
    mesh: tuple[int, int] = (16, 16)

    def __post_init__(self):
        if self.family not in _FAMILY_SPECS:
            raise ValueError(
                f"unsupported_model_family: {self.family!r} "
                f"(approved: {sorted(_FAMILY_SPECS)})")
        for name, values in (("thickness", self.thickness),
                             ("poisson_ratio", self.poisson_ratio),
                             ("length_x", self.length_x)):
            if not values or not all(isinstance(v, float) and isfinite(v) and v > 0.0
                                     for v in values):
                raise ValueError(f"{name} must be nonempty positive finite floats")
            if any(b <= a for a, b in zip(values, values[1:])):
                raise ValueError(f"{name} must be strictly ascending")
        if not (isinstance(self.pressure, float) and isfinite(self.pressure)
                and self.pressure != 0.0):
            raise ValueError("pressure must be a nonzero finite scaling factor")
        if (not isinstance(self.mesh, tuple) or len(self.mesh) != 2
                or not all(isinstance(n, int) and n >= 1 for n in self.mesh)):
            raise ValueError("mesh must be (nx, ny) positive integers")

    @property
    def box(self) -> dict[str, tuple[float, float]]:
        return {"thickness": (min(self.thickness), max(self.thickness)),
                "poisson_ratio": (min(self.poisson_ratio), max(self.poisson_ratio)),
                "length_x": (min(self.length_x), max(self.length_x))}

    def parameters(self) -> list[dict[str, float]]:
        return [{"thickness": t, "poisson_ratio": nu, "length_x": lx, "pressure": self.pressure}
                for t in self.thickness for nu in self.poisson_ratio for lx in self.length_x]

    def to_json(self) -> str:
        return _canonical({"family": self.family,
                           "thickness": list(self.thickness),
                           "poisson_ratio": list(self.poisson_ratio),
                           "length_x": list(self.length_x),
                           "pressure": self.pressure, "mesh": list(self.mesh)})

    @classmethod
    def from_json(cls, text: str) -> "GridSpec":
        raw = json.loads(text)
        return cls(family=raw["family"], thickness=tuple(raw["thickness"]),
                   poisson_ratio=tuple(raw["poisson_ratio"]),
                   length_x=tuple(raw["length_x"]), pressure=float(raw["pressure"]),
                   mesh=tuple(raw["mesh"]))


DEFAULT_SPLIT_PATTERN = ("train", "train", "validation", "train", "test")


def assign_folds(parameters: list[dict[str, float]], rule: dict) -> list[str]:
    """Deterministic parameter-stratified folds; no randomness anywhere."""
    if rule.get("strategy") != "sorted_round_robin" or rule.get(
            "sort_key") != ["thickness", "poisson_ratio", "length_x"]:
        raise ValueError("unsupported split rule")
    pattern = tuple(rule["pattern"])
    order = sorted(range(len(parameters)),
                   key=lambda i: (parameters[i]["thickness"],
                                  parameters[i]["poisson_ratio"],
                                  parameters[i]["length_x"]))
    folds = [""] * len(parameters)
    for position, index in enumerate(order):
        folds[index] = pattern[position % len(pattern)]
    return folds


@dataclass(frozen=True)
class SampleRecord:
    """One teacher solve; wall time is volatile and digest-excluded."""

    parameters: dict[str, float]
    input_hash: str
    solve_status: str  # "solved" | "failed"
    relative_residual: float | None
    field_digest: str | None
    fold: str
    wall_seconds: float | None = None
    failure_code: str | None = None

    def __post_init__(self):
        if self.solve_status not in ("solved", "failed"):
            raise ValueError("solve_status must be solved or failed")
        if self.fold not in ("train", "validation", "test"):
            raise ValueError("fold must be train, validation or test")
        if self.solve_status == "solved" and (self.relative_residual is None
                                              or self.field_digest is None):
            raise ValueError("solved samples carry residual and field digest")
        if self.solve_status == "failed" and self.failure_code is None:
            raise ValueError("failed samples carry a failure code")

    def stable_dict(self) -> dict:
        return {"parameters": self.parameters, "input_hash": self.input_hash,
                "solve_status": self.solve_status,
                "relative_residual": self.relative_residual,
                "field_digest": self.field_digest, "fold": self.fold}

    def to_json(self) -> str:
        return _canonical({**self.stable_dict(), "wall_seconds": self.wall_seconds,
                           "failure_code": self.failure_code})


@dataclass(frozen=True)
class DatasetManifest:
    """Frozen dataset contract: identity, box, rule, environment, samples."""

    dataset_id: str
    schema_version: int
    family: str
    grid_json: str
    box: dict[str, tuple[float, float]]
    mesh: tuple[int, int]
    units: str
    environment: dict[str, str]
    generator_version: str
    split_rule: dict
    samples: tuple[SampleRecord, ...]
    dataset_digest: str = ""

    def __post_init__(self):
        if self.schema_version != 1:
            raise ValueError("schema_version must be 1")
        if not self.dataset_digest:
            object.__setattr__(self, "dataset_digest", self.compute_digest())
        elif self.dataset_digest != self.compute_digest():
            raise ValueError("dataset_digest does not match the stable fields")

    def compute_digest(self) -> str:
        payload = {"dataset_id": self.dataset_id, "schema_version": self.schema_version,
                   "family": self.family, "grid": json.loads(self.grid_json),
                   "box": self.box, "mesh": list(self.mesh), "units": self.units,
                   "environment": self.environment,
                   "generator_version": self.generator_version,
                   "split_rule": self.split_rule,
                   "samples": [sample.stable_dict() for sample in self.samples]}
        return _digest(payload)

    def sample_folds(self) -> list[str]:
        return [sample.fold for sample in self.samples]

    def to_json(self) -> str:
        return _canonical({"dataset_id": self.dataset_id,
                           "schema_version": self.schema_version,
                           "family": self.family, "grid": json.loads(self.grid_json),
                           "box": {k: list(v) for k, v in self.box.items()},
                           "mesh": list(self.mesh), "units": self.units,
                           "environment": self.environment,
                           "generator_version": self.generator_version,
                           "split_rule": self.split_rule,
                           "samples": [json.loads(sample.to_json()) for sample in self.samples],
                           "dataset_digest": self.compute_digest()})


@dataclass(frozen=True)
class GeneratedDataset:
    """Manifest plus the in-memory snapshots aligned row by row."""

    manifest: DatasetManifest
    snapshots: np.ndarray  # (n_samples, field_dim); failed rows are all zero

    @property
    def solved_mask(self) -> np.ndarray:
        return np.array([s.solve_status == "solved" for s in self.manifest.samples])


def _environment() -> dict[str, str]:
    import platform

    from importlib.metadata import PackageNotFoundError, version as _version
    try:
        anf_version = _version("ai-native-fem")
    except PackageNotFoundError:
        anf_version = "uninstalled"
    try:  # the sparse extra is optional; the base install has no scipy
        import scipy
        scipy_version = scipy.__version__
    except ModuleNotFoundError:
        scipy_version = "absent"
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy_version, "anf": anf_version}


def generate_dataset(spec: GridSpec, *, dataset_id: str | None = None,
                     split_rule: dict | None = None) -> GeneratedDataset:
    """Solve the frozen grid once per sample and record everything.

    Failures stay in the manifest with their code and a zero snapshot row;
    they never enter a basis (``fit_pod`` reads the solved mask).
    """
    family = _FAMILY_SPECS[spec.family]
    rule = dict(split_rule) if split_rule else {
        "strategy": "sorted_round_robin",
        "sort_key": ["thickness", "poisson_ratio", "length_x"],
        "pattern": list(DEFAULT_SPLIT_PATTERN)}
    parameters = spec.parameters()
    folds = assign_folds(parameters, rule)
    nx, ny = spec.mesh
    records, rows = [], []
    for values, fold in zip(parameters, folds):
        # A parameter point the teacher cannot even construct or solve is a
        # failed sample, kept in the manifest; the fallback fingerprint covers
        # the construction-failure case where no model ever exists.
        fingerprint = _digest({"family": spec.family, "parameters": values})
        started = time.perf_counter()
        try:
            model = Plate(values["length_x"], family["length_y"], values["thickness"],
                          family["young_modulus"], values["poisson_ratio"],
                          nx=nx, ny=ny, support=family["support"],
                          formulation=family["formulation"])
            fingerprint = _digest(input_parameters(model, pressure=values["pressure"]))
            result: PlateResult = solve_plate(model, pressure=values["pressure"])
            wall = time.perf_counter() - started
            flat = np.asarray(result.deflection, dtype=float).reshape(-1)
            records.append(SampleRecord(
                parameters=values, input_hash=fingerprint,
                solve_status="solved", relative_residual=float(result.relative_residual),
                field_digest=field_digest(flat), fold=fold, wall_seconds=wall))
            rows.append(flat)
        except (ValueError, ArithmeticError) as error:
            wall = time.perf_counter() - started
            records.append(SampleRecord(
                parameters=values, input_hash=fingerprint, solve_status="failed",
                relative_residual=None, field_digest=None, fold=fold,
                wall_seconds=wall, failure_code=type(error).__name__))
            rows.append(np.zeros((nx + 1) * (ny + 1)))
    grid_identity = _digest(json.loads(spec.to_json()))[:12]
    manifest = DatasetManifest(
        dataset_id=dataset_id or f"{spec.family}.grid-{grid_identity}",
        schema_version=1, family=spec.family, grid_json=spec.to_json(),
        box=spec.box, mesh=spec.mesh, units="SI", environment=_environment(),
        generator_version="anf.rom.generate_dataset/1",
        split_rule=rule, samples=tuple(records))
    return GeneratedDataset(manifest=manifest, snapshots=np.vstack(rows))
