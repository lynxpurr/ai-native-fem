"""Projection evaluation with prior domain-box semantics (ANF-022 D37-6/7).

This is an evaluation of an FEM snapshot against a POD basis — the snapshot
is in the signature. There is no parameter-to-field prediction operator in
this layer (D37-12: prediction is explicitly out of scope and belongs to a
future gate). The verdicts are their own vocabulary and never the
verification four states: ``not_fit`` > ``outside_domain`` (non-finite or
outside the frozen box) > ``reconstructed``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..plate import PlateResult
from .dataset import ENERGY_FLOOR, DatasetManifest
from .pod import PodBasis

VERDICTS = ("not_fit", "outside_domain", "reconstructed")
ENERGY_METRICS = ("relative", "scaled_absolute", "not_applicable")


@dataclass(frozen=True)
class ProjectionReport:
    """One projection evaluation; JSON round-trips exactly."""

    verdict: str
    dataset_id: str
    family: str
    rank: int
    frobenius_error: float | None
    pointwise_error: float | None
    field_metric: str  # "relative" | "not_applicable" (zero true field)
    absolute_residual: float | None  # max|w_rom| when the true field is zero
    energy_metric: str
    energy_error: float | None
    energy_fem: float | None
    energy_rom: float | None
    reasons: tuple[str, ...] = ()
    rule_version: str = "pod-projection-v1"
    schema_version: str = "1.3"

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        if self.field_metric not in ("relative", "not_applicable"):
            raise ValueError("field_metric must be relative or not_applicable")
        if self.energy_metric not in ENERGY_METRICS:
            raise ValueError(f"energy_metric must be one of {ENERGY_METRICS}")

    def to_json(self) -> str:
        return json.dumps(self, default=lambda o: list(o) if isinstance(o, tuple) else o.__dict__,
                          sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "ProjectionReport":
        data = json.loads(text)
        data["reasons"] = tuple(data.get("reasons", ()))
        return cls(**data)


def _inside_box(parameters: dict[str, float], box) -> tuple[bool, str]:
    for name in ("thickness", "poisson_ratio", "length_x"):
        value = parameters.get(name)
        if not isinstance(value, float) or not isfinite(value):
            return False, f"non_finite_parameter:{name}"
        low, high = box[name]
        if not (low <= value <= high):
            return False, f"outside_box:{name}"
    return True, ""


def _trapz2(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.trapezoid(np.trapezoid(values, x, axis=1), y))


def evaluate_rom(basis: PodBasis, manifest: DatasetManifest | None, *,
                 parameters: dict[str, float], result: PlateResult,
                 pressure: float) -> ProjectionReport:
    """Project one FEM deflection field onto the basis and score it."""
    if manifest is None:
        return ProjectionReport(
            verdict="not_fit", dataset_id=basis.dataset_id, family=basis.family,
            rank=basis.rank, frobenius_error=None, pointwise_error=None,
            field_metric="relative", absolute_residual=None,
            energy_metric="not_applicable", energy_error=None,
            energy_fem=None, energy_rom=None,
            reasons=("manifest_required",))
    if manifest.dataset_id != basis.dataset_id:
        return ProjectionReport(
            verdict="not_fit", dataset_id=basis.dataset_id, family=basis.family,
            rank=basis.rank, frobenius_error=None, pointwise_error=None,
            field_metric="relative", absolute_residual=None,
            energy_metric="not_applicable", energy_error=None,
            energy_fem=None, energy_rom=None,
            reasons=("dataset_mismatch",))

    inside, reason = _inside_box(parameters, manifest.box)
    if not inside:
        return ProjectionReport(
            verdict="outside_domain", dataset_id=basis.dataset_id, family=basis.family,
            rank=basis.rank, frobenius_error=None, pointwise_error=None,
            field_metric="relative", absolute_residual=None,
            energy_metric="not_applicable", energy_error=None,
            energy_fem=None, energy_rom=None, reasons=(reason,))

    field = np.asarray(result.deflection, dtype=float).reshape(-1)
    if field.shape != basis.mean.shape:
        raise ValueError("deflection field dimension does not match the basis")
    reconstruction = basis.project(field)
    scale = float(np.max(np.abs(field)))
    if scale == 0.0:
        field_metric, frobenius, pointwise = "not_applicable", None, None
        absolute_residual = float(np.max(np.abs(reconstruction)))
    else:
        field_metric = "relative"
        residual = field - reconstruction
        frobenius = float(np.linalg.norm(residual) / np.linalg.norm(field))
        pointwise = float(np.max(np.abs(residual)) / scale)
        absolute_residual = None

    energy_fem = float(result.strain_energy)
    grid = np.asarray(result.deflection, dtype=float)
    energy_rom = 0.5 * float(pressure) * _trapz2(
        reconstruction.reshape(grid.shape), np.asarray(result.x), np.asarray(result.y))
    if pressure == 0.0:
        energy_metric, energy_error = "not_applicable", None
    elif abs(energy_fem) >= ENERGY_FLOOR:
        energy_metric = "relative"
        energy_error = abs(energy_rom - energy_fem) / abs(energy_fem)
    else:
        energy_metric = "scaled_absolute"
        energy_error = abs(energy_rom - energy_fem) / ENERGY_FLOOR

    return ProjectionReport(
        verdict="reconstructed", dataset_id=basis.dataset_id, family=basis.family,
        rank=basis.rank, frobenius_error=frobenius, pointwise_error=pointwise,
        field_metric=field_metric, absolute_residual=absolute_residual,
        energy_metric=energy_metric, energy_error=energy_error,
        energy_fem=energy_fem, energy_rom=energy_rom)
