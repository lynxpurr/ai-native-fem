"""Teacher datasets, projection POD and predictive surrogates (ANF-022/023).

The teacher is the released plate solver; the manifest is the dataset
contract; ``fit_pod`` selects the rank on a validation fold; and
``evaluate_rom`` projects an FEM deflection field onto the basis. The
parameter-to-field prediction question moved here with ANF-023 (design
D39): ``fit_surrogate`` fits the scale-normalized POD basis plus one
numpy-only coefficient regressor (fixed-dictionary ridge or a small
manual-backprop MLP) and ``predict_field`` predicts deflection fields
under the same box semantics, with pressure handled analytically through
the bending scale. Prediction payloads are versioned ``pod-prediction-v1``,
always carry ``is_estimate: True`` and never impersonate a verified
solution; the verdict vocabulary stays shared with, and disjoint from,
the verification four states.
"""
from .dataset import (DEFAULT_SPLIT_PATTERN, ENERGY_FLOOR, PLATE_MITC4_HSS_V1,
                      DatasetManifest, GeneratedDataset, GridSpec, SampleRecord,
                      assign_folds, field_digest, generate_dataset)
from .evaluate import ENERGY_METRICS, VERDICTS, ProjectionReport, evaluate_rom
from .pod import DEFAULT_THRESHOLD, PodBasis, fit_pod
from .surrogate import (FEATURE_NAMES, MLP_EPOCHS, MLP_HIDDEN, MLP_LR_GRID,
                        MLP_MOMENTUM, MLP_SEED, RIDGE_LAMBDAS, RULE_VERSION,
                        SCHEMA_VERSION, SELECTION_CALIBER, FieldPrediction,
                        SurrogateModel, fit_surrogate, predict_field)

__all__ = [
    "DEFAULT_SPLIT_PATTERN", "DEFAULT_THRESHOLD", "ENERGY_FLOOR",
    "ENERGY_METRICS", "FEATURE_NAMES", "MLP_EPOCHS", "MLP_HIDDEN",
    "MLP_LR_GRID", "MLP_MOMENTUM", "MLP_SEED", "PLATE_MITC4_HSS_V1",
    "RIDGE_LAMBDAS", "RULE_VERSION", "SCHEMA_VERSION", "SELECTION_CALIBER",
    "VERDICTS", "DatasetManifest", "FieldPrediction", "GeneratedDataset",
    "GridSpec", "PodBasis", "ProjectionReport", "SampleRecord",
    "SurrogateModel", "assign_folds", "evaluate_rom", "field_digest",
    "fit_pod", "fit_surrogate", "generate_dataset", "predict_field",
]
