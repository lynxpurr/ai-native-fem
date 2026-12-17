"""Teacher datasets and projection POD evaluation (ANF-022, schema 1.3).

The teacher is the released plate solver; the manifest is the dataset
contract; ``fit_pod`` selects the rank on a validation fold; and
``evaluate_rom`` projects an FEM deflection field onto the basis. There is
no parameter-to-field prediction here — that question belongs to a future
gate (design D37-12). The verdict vocabulary is its own and never the
verification four states.
"""
from .dataset import (DEFAULT_SPLIT_PATTERN, ENERGY_FLOOR, PLATE_MITC4_HSS_V1,
                      DatasetManifest, GeneratedDataset, GridSpec, SampleRecord,
                      assign_folds, field_digest, generate_dataset)
from .evaluate import ENERGY_METRICS, VERDICTS, ProjectionReport, evaluate_rom
from .pod import DEFAULT_THRESHOLD, PodBasis, fit_pod

__all__ = [
    "DEFAULT_SPLIT_PATTERN", "DEFAULT_THRESHOLD", "ENERGY_FLOOR",
    "ENERGY_METRICS", "PLATE_MITC4_HSS_V1", "VERDICTS", "DatasetManifest",
    "GeneratedDataset", "GridSpec", "PodBasis", "ProjectionReport",
    "SampleRecord", "assign_folds", "evaluate_rom", "field_digest",
    "fit_pod", "generate_dataset",
]
