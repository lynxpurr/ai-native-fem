"""POD fitting with validation-fold rank selection (ANF-022 D37-5).

The rank is the smallest whose worst per-point validation-fold projection
error meets the frozen threshold; energy fractions are recorded in parallel
and never used as the criterion (one mode can hold 99.999% of the energy
while held-out error stays in the tens of percent — design probe, archived).
The final basis is refitted on train+validation; generalization claims quote
the test fold only. Failed samples never enter a basis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import DatasetManifest, GeneratedDataset, assign_folds

DEFAULT_THRESHOLD = 1e-4  # worst validation-fold per-point relative error


def _fit_matrix(snapshots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centered = snapshots - snapshots.mean(axis=0)
    components, singular, _ = np.linalg.svd(centered.T, full_matrices=False)
    return components.T, singular  # (r_max, dim), (r_max,)


def _worst_pmax(basis: np.ndarray, mean: np.ndarray, targets: np.ndarray) -> float:
    worst = 0.0
    for x in targets:
        rec = basis.T @ (basis @ (x - mean)) + mean
        worst = max(worst, float(np.max(np.abs(x - rec)) / np.max(np.abs(x))))
    return worst


@dataclass(frozen=True)
class PodBasis:
    """A refit POD basis with its selection trail; no prediction operator."""

    dataset_id: str
    family: str
    rank: int
    threshold: float
    mean: np.ndarray
    components: np.ndarray  # (rank, field_dim), orthonormal rows
    singular_values: np.ndarray  # of the train+validation refit
    validation_errors: tuple[tuple[int, float], ...]  # rank -> worst pmax
    refit_scope: str = "train+validation"
    rule_version: str = "pod-projection-v1"

    def __post_init__(self):
        if self.rank < 1 or self.components.shape[0] != self.rank:
            raise ValueError("rank must match the component count")
        if self.mean.shape != (self.components.shape[1],):
            raise ValueError("mean must be a field vector")

    def project(self, snapshot: np.ndarray) -> np.ndarray:
        x = np.asarray(snapshot, dtype=float).reshape(-1)
        if x.shape != self.mean.shape:
            raise ValueError("snapshot dimension does not match the basis")
        return self.components.T @ (self.components @ (x - self.mean)) + self.mean


def fit_pod(dataset: GeneratedDataset, *, threshold: float = DEFAULT_THRESHOLD) -> PodBasis:
    """Fit on train, select the rank on validation, refit on train+validation."""
    manifest: DatasetManifest = dataset.manifest
    snapshots = np.asarray(dataset.snapshots, dtype=float)
    solved = dataset.solved_mask
    if snapshots.ndim != 2 or snapshots.shape[0] != len(manifest.samples):
        raise ValueError("snapshots must align with the manifest samples")
    folds = manifest.sample_folds()
    train_rows = [i for i, ok in enumerate(solved) if ok and folds[i] == "train"]
    validation_rows = [i for i, ok in enumerate(solved) if ok and folds[i] == "validation"]
    if len(train_rows) < 3 or not validation_rows:
        raise ValueError("the split must provide >=3 training and >=1 validation samples")

    train_matrix = snapshots[train_rows]
    validation_matrix = snapshots[validation_rows]
    r_max = min(len(train_rows) - 1, snapshots.shape[1])
    if r_max < 1:
        raise ValueError("not enough training snapshots for a basis")

    errors: list[tuple[int, float]] = []
    chosen = 0
    basis_cache = _fit_matrix(train_matrix)
    for rank in range(1, r_max + 1):
        components = basis_cache[0][:rank]
        mean = train_matrix.mean(axis=0)
        error = _worst_pmax(components, mean, validation_matrix)
        errors.append((rank, error))
        if chosen == 0 and error <= threshold:
            chosen = rank
    if chosen == 0:
        table = ", ".join(f"r{r}={e:.3e}" for r, e in errors)
        raise ValueError(
            f"validation-fold error stays above the threshold {threshold}: {table}")

    refit_rows = [i for i, ok in enumerate(solved) if ok and folds[i] != "test"]
    refit_matrix = snapshots[refit_rows]
    components, singular = _fit_matrix(refit_matrix)
    return PodBasis(
        dataset_id=manifest.dataset_id, family=manifest.family, rank=chosen,
        threshold=threshold, mean=refit_matrix.mean(axis=0),
        components=components[:chosen], singular_values=singular[:chosen],
        validation_errors=tuple(errors))
