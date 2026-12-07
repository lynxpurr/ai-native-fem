"""ANF-016 PR B/C: the laminate layer, the coupled solve and schema 1.9.

The anchors follow the accepted design record with the thresholds frozen in its
section 10: L1 degeneration and the two summation-form identities, L2 reversal
and symmetry of the coupling matrix with typed cross-ply formulas, L4 the
transverse-shear rotation, and L5 the section coupling closed forms (PR B);
L3 the element zero-energy modes, L6 the solved-level constant-curvature
patch, L7 degeneration against the released schema 1.8 path, L13 per-ply
stress recovery, L14 the 1800-DOF scale case and the L15 negative battery
(PR C).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf._linear import relative_residual
from anf.elements.membrane import (
    COUPLED_MEMBRANE_ROWS,
    COUPLED_PLATE_ROWS,
    coupled_field_element,
    membrane_q4,
    plate_q4_general,
)
from anf.fields import solve_flat_field
from anf.laminates import (
    INTERLEAVED_TO_BLOCK,
    Laminate,
    LaminatedPlate,
    Ply,
    _solve_laminated,
    laminate_abd,
    ply_transverse_shear,
    solve_laminated_plate,
)
from anf.materials import PlaneStressMaterial, rotated_stiffness, voigt_rotations
from anf.model import (
    ModelValidationError,
    canonical_laminated_plate_input_hash,
    validate_flat_field_model,
    validate_laminated_plate_model,
)

ROOT = Path(__file__).resolve().parents[1]

ORTHO = {"young_modulus_1": 140e9, "young_modulus_2": 9e9,
         "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}
ISO = {"young_modulus": 210e9, "poisson_ratio": 0.3}
G13_SEP, G23_SEP = 3.0e9, 1.5e9
SHEAR_FACTOR = 5.0 / 6.0


def cfrp():
    return PlaneStressMaterial(**ORTHO)


def reddy():
    # Reddy (1986) CR-3955 "Material 1" scaled by E2 = 1e9 Pa; a frozen
    # numerical example of the design record, not a material promise.
    return PlaneStressMaterial(25.0e9, 1.0e9, 0.25, 0.5e9)


def isotropic():
    return PlaneStressMaterial.isotropic(210e9, 0.3)


def matrix_relative(matrix, reference):
    scale = float(np.max(np.abs(reference))) if reference.size else 0.0
    diff = float(np.max(np.abs(matrix - reference)))
    if scale == 0.0:
        return 0.0 if diff == 0.0 else math.inf
    return diff / scale


def ply_block(kind="orthotropic", **overrides):
    block = dict(ORTHO if kind == "orthotropic" else ISO, kind=kind)
    block.update(overrides)
    return block


# ---------------------------------------------------------------------------
# L1: single-ply degeneration and the two summation-form identities
# ---------------------------------------------------------------------------

def test_l1_single_ply_degeneration_is_bitwise():
    thickness = 0.05
    single = Laminate([Ply(isotropic(), 0.0, thickness)])
    membrane, coupling, bending, _ = single.abd()
    qbar = isotropic().rotated_stiffness
    assert matrix_relative(membrane, thickness * qbar) == 0.0
    assert float(np.max(np.abs(coupling))) == 0.0
    assert matrix_relative(bending, thickness ** 3 / 12.0 * qbar) == 0.0


def test_l1_summation_forms_agree_bitwise_on_a_single_ply():
    single = Laminate([Ply(isotropic(), 0.0, 0.05)])
    a, c, d, _ = single.abd()
    fa, fc, fd = single.abd_cubic()
    assert matrix_relative(a, fa) == 0.0
    assert matrix_relative(c, fc) == 0.0
    assert matrix_relative(d, fd) == 0.0


def test_l1_summation_forms_agree_on_a_mixed_four_ply_layup():
    mixed = Laminate([Ply(cfrp(), 10.0, 0.0006),
                      Ply(cfrp(), -25.0, 0.0004),
                      Ply(isotropic(), 40.0, 0.0005),
                      Ply(cfrp(), 70.0, 0.0003)])
    a, c, d, _ = mixed.abd()
    fa, fc, fd = mixed.abd_cubic()
    assert matrix_relative(a, fa) <= 1e-15
    assert matrix_relative(c, fc) <= 1e-15
    assert matrix_relative(d, fd) <= 1e-15


def test_laminate_abd_delegates_and_reports_levels():
    layup = Laminate([Ply(cfrp(), 0.0, 0.0025), Ply(cfrp(), 90.0, 0.0025)])
    for left, right in zip(laminate_abd(layup), layup.abd()):
        assert np.array_equal(left, right)
    assert layup.thickness == 0.005
    levels = list(layup.levels())
    assert [round(level[1], 15) for level in levels] == [-0.0025, 0.0]
    assert [round(level[2], 15) for level in levels] == [0.0, 0.0025]


# ---------------------------------------------------------------------------
# L2: reversal, symmetry and typed cross-ply formulas
# ---------------------------------------------------------------------------

def test_l2_reversal_negates_c_exactly_and_symmetry_cancels_it():
    ply_t = 0.0025
    layup = Laminate([Ply(cfrp(), 0.0, ply_t), Ply(cfrp(), 90.0, ply_t)])
    reversed_layup = Laminate([Ply(cfrp(), 90.0, ply_t), Ply(cfrp(), 0.0, ply_t)])
    a, c, d, _ = layup.abd()
    ra, rc, rd, _ = reversed_layup.abd()
    assert float(np.max(np.abs(c + rc))) == 0.0
    assert matrix_relative(a, ra) == 0.0
    assert matrix_relative(d, rd) == 0.0
    symmetric = Laminate([Ply(cfrp(), angle, ply_t) for angle in (0.0, 90.0, 90.0, 0.0)])
    assert float(np.max(np.abs(symmetric.abd()[1]))) == 0.0


def test_l2_q90_swap_identity_against_the_rotation():
    material = cfrp()
    q_raw = material.reduced_stiffness
    q90_typed = np.array([
        [q_raw[1, 1], q_raw[0, 1], 0.0],
        [q_raw[0, 1], q_raw[0, 0], 0.0],
        [0.0, 0.0, q_raw[2, 2]],
    ])
    q90_rotation = rotated_stiffness(material.reduced_stiffness, math.pi / 2)
    assert matrix_relative(q90_typed, q90_rotation) <= 1e-12


def test_l2_typed_crossply_abd():
    material = cfrp()
    q0 = rotated_stiffness(material.reduced_stiffness, 0.0)
    q_raw = material.reduced_stiffness
    q90_typed = np.array([
        [q_raw[1, 1], q_raw[0, 1], 0.0],
        [q_raw[0, 1], q_raw[0, 0], 0.0],
        [0.0, 0.0, q_raw[2, 2]],
    ])
    ply_t = 0.0025
    layup = Laminate([Ply(material, 0.0, ply_t), Ply(material, 90.0, ply_t)])
    a, c, d, _ = layup.abd()
    typed_a = (q0 + q90_typed) * ply_t
    typed_c = (q90_typed - q0) * ply_t ** 2 / 2.0
    typed_d = (q0 + q90_typed) * (2 * ply_t) ** 3 / 24.0
    assert matrix_relative(a, typed_a) <= 1e-12
    assert matrix_relative(c, typed_c) <= 1e-12
    assert matrix_relative(d, typed_d) <= 1e-12


def test_l2_quasi_isotropic_identities():
    material = cfrp()
    ply_t = 0.0025
    stack = [0.0, 45.0, 90.0, -45.0]
    quasi = Laminate([Ply(material, angle, ply_t) for angle in stack]
                     + [Ply(material, angle, ply_t) for angle in reversed(stack)])
    a, c, _, _ = quasi.abd()
    assert abs(a[0, 0] - a[1, 1]) / a[0, 0] <= 1e-12
    assert max(abs(a[0, 2]), abs(a[1, 2])) / a[0, 0] <= 1e-12
    assert float(np.max(np.abs(c))) / max(a[0, 0], a[1, 1]) <= 1e-12


# ---------------------------------------------------------------------------
# L4: the transverse-shear rotation
# ---------------------------------------------------------------------------

def test_l4_transverse_shear_rotation_matches_typed_components():
    ply = Ply(cfrp(), 30.0, 0.0025, shear13=G13_SEP, shear23=G23_SEP)
    cosine, sine = math.cos(ply.angle), math.sin(ply.angle)
    g13, g23 = ply.shear13, ply.shear23
    typed = np.array([
        [g13 * cosine * cosine + g23 * sine * sine, (g13 - g23) * sine * cosine],
        [(g13 - g23) * sine * cosine, g23 * cosine * cosine + g13 * sine * sine],
    ])
    assert matrix_relative(typed, ply_transverse_shear(ply)) == 0.0


def test_l4_shear_integral_equals_the_ply_contributions():
    ply_t = 0.0025
    layup = Laminate([Ply(cfrp(), angle, ply_t) for angle in (0.0, 90.0, 90.0, 0.0)])
    _, _, _, shear = layup.abd()
    assembled = sum(ply_transverse_shear(ply) * ply.thickness for ply in layup.plies)
    assert np.array_equal(shear, assembled)


def test_ply_transverse_shear_defaults_to_g12():
    ply = Ply(cfrp(), 0.0, 0.0025)
    assert ply.shear13 == ORTHO["shear_modulus_12"]
    assert ply.shear23 == ORTHO["shear_modulus_12"]
    assert np.array_equal(ply_transverse_shear(ply),
                          ORTHO["shear_modulus_12"] * np.eye(2))


# ---------------------------------------------------------------------------
# L5: section coupling closed forms and the ply sums
# ---------------------------------------------------------------------------

def test_l5_cramer_coupling_closed_forms():
    ply_t = 0.0025
    layup = Laminate([Ply(cfrp(), 0.0, ply_t), Ply(cfrp(), 90.0, ply_t)])
    a, c, d, _ = layup.abd()

    kappa = np.array([1.0e-3, 0.0, 0.0])
    eps0 = np.linalg.solve(a, c @ kappa)          # N = 0 under prescribed kappa
    a11, a12, a22 = a[0, 0], a[0, 1], a[1, 1]
    rhs = np.array([c[0, 0], c[1, 0]]) * kappa[0]
    typed = (rhs[0] * a22 - rhs[1] * a12) / (a11 * a22 - a12 * a12)
    assert abs(eps0[0] - typed) == 0.0

    eps = np.array([1.0e-4, 0.0, 0.0])
    curvature = np.linalg.solve(d, c.T @ eps)     # M = 0 under prescribed strain
    det_d = d[0, 0] * d[1, 1] - d[0, 1] ** 2
    typed_kappa = (d[1, 1] * (c[0, 0] * eps[0]) - d[0, 1] * (c[1, 0] * eps[0])) / det_d
    assert abs(curvature[0] - typed_kappa) / abs(typed_kappa) <= 1e-12


def test_l5_ply_sums_reproduce_the_section_resultants():
    ply_t = 0.0025
    layup = Laminate([Ply(cfrp(), 0.0, ply_t), Ply(cfrp(), 90.0, ply_t)])
    a, c, d, _ = layup.abd()

    # sigma is linear in z inside a ply, so the exact ply integral of sigma*z
    # carries the within-ply t^3/12 term; a midpoint sum alone is incomplete.
    strain_case = np.array([1.0e-4, 0.0, 0.0])
    zero = np.zeros(3)
    integrated_n = np.zeros(3)
    integrated_m = np.zeros(3)
    for ply, lower, upper in layup.levels():
        qbar = layup.rotated(ply)
        centre = 0.5 * (lower + upper)
        thickness = upper - lower
        integrated_n += qbar @ (strain_case - centre * zero) * thickness
        integrated_m += (qbar @ (strain_case - centre * zero) * centre * thickness
                         - qbar @ zero * thickness ** 3 / 12.0)
    assert matrix_relative(a @ strain_case, integrated_n) <= 1e-12
    assert matrix_relative(c @ strain_case, integrated_m) <= 1e-12

    curvature_case = np.array([1.0e-3, 0.0, 0.0])
    eps0 = np.linalg.solve(a, c @ curvature_case)  # the N = 0 strain state
    integrated_n = np.zeros(3)
    integrated_m = np.zeros(3)
    for ply, lower, upper in layup.levels():
        qbar = layup.rotated(ply)
        centre = 0.5 * (lower + upper)
        thickness = upper - lower
        integrated_n += qbar @ (eps0 - centre * curvature_case) * thickness
        integrated_m += (qbar @ (eps0 - centre * curvature_case) * centre * thickness
                         - qbar @ curvature_case * thickness ** 3 / 12.0)
    assert float(np.max(np.abs(integrated_n))) <= 1e-12   # N = 0 residual, N/m
    assert matrix_relative(c @ eps0 - d @ curvature_case, integrated_m) <= 1e-12
    # the kappa-conjugate moment is exactly the negative of the z-integral
    kappa_conjugate = -c @ eps0 + d @ curvature_case
    assert float(np.max(np.abs(kappa_conjugate + integrated_m))) <= 1e-12


# ---------------------------------------------------------------------------
# Ply/layup API negatives
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"thickness": 0.0}, {"thickness": -0.001}, {"thickness": float("nan")},
    {"thickness": float("inf")}, {"thickness": "0.0025"}, {"thickness": True},
    {"shear13": 0.0}, {"shear13": -1.0}, {"shear13": float("nan")},
    {"shear23": -1.0}, {"shear23": float("inf")},
    {"angle_deg": 180.0}, {"angle_deg": -180.0001}, {"angle_deg": float("nan")},
    {"angle_deg": float("inf")}, {"angle_deg": "45"},
])
def test_ply_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        Ply(cfrp(), **{"angle_deg": 0.0, "thickness": 0.0025, **kwargs})


def test_ply_accepts_the_minus_180_boundary():
    ply = Ply(cfrp(), -180.0, 0.0025)
    assert ply.angle_deg == -180.0


def test_ply_accepts_the_boundary_and_integer_angle():
    assert Ply(cfrp(), 0, 0.0025).angle == 0.0


@pytest.mark.parametrize("count", [0, 65])
def test_laminate_rejects_out_of_cap_ply_counts(count):
    with pytest.raises(ValueError):
        Laminate([Ply(cfrp(), 0.0, 0.0025)] * count)


def test_laminate_accepts_the_64_ply_cap():
    layup = Laminate([Ply(cfrp(), 0.0, 0.0001)] * 64)
    assert len(layup.plies) == 64
    assert layup.thickness == pytest.approx(0.0064)


# ---------------------------------------------------------------------------
# Schema 1.9 declarations
# ---------------------------------------------------------------------------

def declaration(**overrides):
    doc = {
        "schema_version": "1.9",
        "problem_type": "laminated_plate",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {
            "lx": 2.0, "ly": 1.0, "nx": 8, "ny": 4,
            "material": {"kind": "laminate",
                         "plies": [{"angle_deg": 20.0, "thickness": 0.05,
                                    "material": ply_block()}]},
            "formulation": "mitc4_rectangle",
            "shear_factor": SHEAR_FACTOR,
            "orientation": {"origin": [0, 0, 0], "e1": [1, 0, 0], "e2": [0, 1, 0]},
        },
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                     "prescribed": {}},
        "loads": {"nodal": {"18": {"force": [130.0, -75.0, 210.0]}}, "pressure": 800.0},
        "analysis": {"type": "static"},
    }
    for key, value in overrides.items():
        section, _, field = key.partition("/")
        if section == "model":
            if field.startswith("material/plies/"):
                doc["model"]["material"]["plies"][0][field.split("/", 2)[2]] = value
            else:
                doc["model"][field] = value
        else:
            doc[section][field] = value
    return doc


def test_laminated_declaration_normalizes_and_hashes():
    spec = validate_laminated_plate_model(declaration())
    assert spec.schema_version == "1.9"
    assert spec.problem_type == "laminated_plate"
    assert spec.model["thickness"] == 0.05          # derived, not an input field
    ply = spec.model["material"]["plies"][0]
    assert ply["transverse_shear_13"] == ORTHO["shear_modulus_12"]
    assert ply["transverse_shear_23"] == ORTHO["shear_modulus_12"]
    assert ply["material"]["kind"] == "orthotropic"
    digest = canonical_laminated_plate_input_hash(declaration())
    assert digest == canonical_laminated_plate_input_hash(declaration())
    assert len(digest) == 64


def test_laminated_hash_is_sensitive_to_every_ply_parameter():
    base = canonical_laminated_plate_input_hash(declaration())
    variants = [
        declaration(**{"model/material/plies/angle_deg": 21.0}),
        declaration(**{"model/material/plies/thickness": 0.051}),
        declaration(**{"model/material/plies/material": ply_block(shear_modulus_12=4.7e9)}),
        declaration(**{"model/material/plies/transverse_shear_13": 3.0e9}),
    ]
    assert all(canonical_laminated_plate_input_hash(doc) != base for doc in variants)


def test_laminated_defaults_the_formulation_and_shear_factor():
    doc = declaration()
    del doc["model"]["formulation"]
    del doc["model"]["shear_factor"]
    spec = validate_laminated_plate_model(doc)
    assert spec.model["formulation"] == "q4_full"
    assert spec.model["shear_factor"] == 5 / 6


def test_schema_18_rejects_a_laminate_material():
    # LM3: schema 1.8 keeps a homogeneous material domain; a laminate stack is
    # only expressible through schema 1.9's coupled element.
    doc = {
        "schema_version": "1.8", "problem_type": "flat_plate_field",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": 2.0, "ly": 1.0, "thickness": 0.05, "nx": 8, "ny": 4,
                  "material": {"kind": "laminate", "plies": []}},
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal"},
        "loads": {"nodal": {}, "pressure": 0.0},
        "analysis": {"type": "static"},
    }
    with pytest.raises(ModelValidationError) as info:
        validate_flat_field_model(doc)
    assert info.value.code == "unsupported_material"


@pytest.mark.parametrize("label,mutate,code,path", [
    ("schema", lambda d: d.update(schema_version="1.8"), "unsupported_schema", "/schema_version"),
    ("problem", lambda d: d.update(problem_type="flat_plate_field"), "unsupported_problem",
     "/problem_type"),
    ("analysis", lambda d: d["analysis"].update(type="modal"), "unsupported_analysis",
     "/analysis/type"),
    ("units", lambda d: d.update(units={"length": "mm", "force": "N", "stress": "Pa"}),
     "unsupported_unit", "/units/length"),
    ("lx", lambda d: d["model"].update(lx=-1.0), "invalid_value", "/model/lx"),
    ("mesh", lambda d: d["model"].update(nx=1), "invalid_value", "/model/nx"),
    ("size_limit", lambda d: d["model"].update(nx=41, ny=8), "size_limit", "/model"),
    ("model_thickness", lambda d: d["model"].update(thickness=0.05), "unknown_field",
     "/model/thickness"),
    ("material_kind", lambda d: d["model"]["material"].update(kind="orthotropic"),
     "unsupported_material", "/model/material/kind"),
    ("ply_count_zero", lambda d: d["model"]["material"].update(plies=[]), "invalid_value",
     "/model/material/plies"),
    ("ply_count_cap", lambda d: d["model"]["material"].update(
        plies=[{"angle_deg": 0.0, "thickness": 0.001, "material": ply_block()}] * 65),
     "size_limit", "/model/material/plies"),
    ("ply_material_id", lambda d: d["model"]["material"]["plies"][0].update(material_id="m1"),
     "unknown_field", "/model/material/plies/0/material_id"),
    ("angle_180", lambda d: d["model"]["material"]["plies"][0].update(angle_deg=180.0),
     "invalid_value", "/model/material/plies/0/angle_deg"),
    ("angle_nonfinite", lambda d: d["model"]["material"]["plies"][0].update(
        angle_deg=float("inf")), "invalid_value", "/model/material/plies/0/angle_deg"),
    ("thickness_string", lambda d: d["model"]["material"]["plies"][0].update(thickness="0.05"),
     "invalid_value", "/model/material/plies/0/thickness"),
    ("thickness_negative", lambda d: d["model"]["material"]["plies"][0].update(thickness=-0.05),
     "invalid_value", "/model/material/plies/0/thickness"),
    ("shear13_negative",
     lambda d: d["model"]["material"]["plies"][0].update(transverse_shear_13=-1.0),
     "invalid_value", "/model/material/plies/0/transverse_shear_13"),
    ("shear_factor", lambda d: d["model"].update(shear_factor=0.0), "invalid_value",
     "/model/shear_factor"),
    ("formulation", lambda d: d["model"].update(formulation="dkt"), "unsupported_formulation",
     "/model/formulation"),
    ("ply_kind", lambda d: d["model"]["material"]["plies"][0].update(
        material={"kind": "transverse_isotropic"}), "unsupported_material",
     "/model/material/plies/0/material/kind"),
    ("ply_modulus_nonfinite", lambda d: d["model"]["material"]["plies"][0].update(
        material=ply_block(young_modulus_1=float("inf"))), "invalid_value",
     "/model/material/plies/0/material/young_modulus_1"),
    ("ply_modulus_negative", lambda d: d["model"]["material"]["plies"][0].update(
        material=ply_block(shear_modulus_12=-1.0)), "invalid_value",
     "/model/material/plies/0/material/shear_modulus_12"),
    ("ply_poisson", lambda d: d["model"]["material"]["plies"][0].update(
        material=ply_block(poisson_ratio_12=5.0)), "invalid_value",
     "/model/material/plies/0/material/poisson_ratio_12"),
    ("isotropic_poisson", lambda d: d["model"]["material"]["plies"][0].update(
        material=ply_block(kind="isotropic", poisson_ratio=1.5)), "invalid_value",
     "/model/material/plies/0/material/poisson_ratio"),
    ("orientation_norm", lambda d: d["model"]["orientation"].update(e1=[2.0, 0.0, 0.0]),
     "invalid_value", "/model/orientation/e1"),
    ("orientation_left_handed",
     lambda d: d["model"].update(orientation={"origin": [0, 0, 0], "e1": [0, 1, 0],
                                              "e2": [1, 0, 0]}),
     "invalid_value", "/model/orientation/e2"),
    ("mitc4_clamped", lambda d: d["supports"].update(bending="clamped"),
     "unsupported_support", "/supports/bending"),
    ("bending", lambda d: d["supports"].update(bending="free"), "unsupported_support",
     "/supports/bending"),
    ("mount", lambda d: d["supports"].update(inplane_mount="corner"), "unsupported_constraint",
     "/supports/inplane_mount"),
    ("overlap", lambda d: d["supports"].update(prescribed={"0": {"u": 0.5}}), "invalid_value",
     "/supports/prescribed/0/u"),
    ("pressure_nonfinite", lambda d: d["loads"].update(pressure=float("nan")), "invalid_value",
     "/loads/pressure"),
])
def test_laminated_rejections(label, mutate, code, path):
    doc = declaration()
    mutate(doc)
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_model(doc)
    assert info.value.code == code, label
    assert info.value.path == path, label


def test_laminated_accepts_the_minus_180_boundary_angle():
    doc = declaration(**{"model/material/plies/angle_deg": -180.0})
    spec = validate_laminated_plate_model(doc)
    assert spec.model["material"]["plies"][0]["angle_deg"] == -180.0


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.9.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github/workflows/release-files.json"
    if not (schema_path.exists() and manifest_path.exists() and inventory_path.exists()):
        pytest.skip("schemas and packaging inventory ship in the sdist only")
    payload = json.loads(schema_path.read_text())
    assert payload["properties"]["schema_version"]["const"] == "1.9"
    assert payload["properties"]["problem_type"]["const"] == "laminated_plate"
    assert set(payload["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads", "analysis"}
    assert "include schemas/model-v1.9.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.9.json" in inventory["source_distribution"]
    assert "tests/test_laminates.py" in inventory["source_distribution"]
    assert "anf/laminates.py" in inventory["package"]


# ---------------------------------------------------------------------------
# PR C: the generalized coupled element and the laminated solve
# ---------------------------------------------------------------------------

REDDY_ORTHO = {"young_modulus_1": 25.0e9, "young_modulus_2": 1.0e9,
               "poisson_ratio_12": 0.25, "shear_modulus_12": 0.5e9}
REDDY_G23 = 0.2e9


def reddy_ply(angle, thickness, **extra):
    row = {"angle_deg": angle, "thickness": thickness,
           "material": dict(REDDY_ORTHO, kind="orthotropic")}
    row.update(extra)
    return row


def cfrp_ply(angle, thickness, **extra):
    row = {"angle_deg": angle, "thickness": thickness,
           "material": dict(ORTHO, kind="orthotropic")}
    row.update(extra)
    return row


def reddy_laminate(angles, thickness, **extra):
    return Laminate([Ply(reddy(), angle, thickness, **extra) for angle in angles])


# --- L3: element zero-energy modes and rigid-body annihilation ---

RIGID_MODES = ("tx", "ty", "rot", "w", "rotx", "roty")


def _rigid_vectors(width, height):
    coordinates = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    vectors = []
    for kind in RIGID_MODES:
        vector = np.zeros(20)
        for node, (x, y) in enumerate(coordinates):
            u = v = w = bx = by = 0.0
            if kind == "tx":
                u = 1.0
            elif kind == "ty":
                v = 1.0
            elif kind == "rot":
                u, v = -y, x
            elif kind == "w":
                w = 1.0
            elif kind == "rotx":      # w = -x, beta_x = -1 gives gamma = 0
                w, bx = -x, -1.0
            elif kind == "roty":      # w = -y, beta_y = -1
                w, by = -y, -1.0
            for k, value in enumerate((u, v, w, bx, by)):
                vector[5 * node + k] = value
        vectors.append(vector)
    return vectors


def test_l3_coupled_element_has_exactly_six_zero_modes():
    layup = Laminate([Ply(cfrp(), 0.0, 0.002), Ply(cfrp(), 90.0, 0.002)])
    element, _ = coupled_field_element(0.25, 0.2, *layup.abd(), SHEAR_FACTOR, "q4_full")
    eigenvalues = np.linalg.eigvalsh(element)
    scale = eigenvalues[-1]
    zeros = int(np.sum(eigenvalues < 1e-9 * scale))
    assert zeros == 6
    assert eigenvalues[zeros] / scale >= 1e-8


def test_l3_rigid_modes_annihilate_and_element_is_symmetric():
    layup = Laminate([Ply(cfrp(), 0.0, 0.002), Ply(cfrp(), 90.0, 0.002)])
    width, height = 0.25, 0.2
    element, _ = coupled_field_element(width, height, *layup.abd(), SHEAR_FACTOR,
                                       "q4_full")
    interleaved = element[np.ix_(INTERLEAVED_TO_BLOCK, INTERLEAVED_TO_BLOCK)]
    norm = float(np.linalg.norm(interleaved))
    for vector in _rigid_vectors(width, height):
        assert (float(np.linalg.norm(interleaved @ vector))
                / (norm * float(np.linalg.norm(vector)))) <= 1e-12
    assert float(np.max(np.abs(interleaved - interleaved.T))) / np.max(
        np.abs(interleaved)) <= 1e-12


def test_parity_coupled_element_degenerates_to_the_general_plate_element():
    material = isotropic()
    thickness = 0.05
    layup = Laminate([Ply(material, 0.0, thickness)])
    membrane, coupling, bending, shear = layup.abd()
    width, height = 0.3, 0.21
    for formulation in ("q4_full", "mitc4_rectangle"):
        element, unit_load = coupled_field_element(
            width, height, membrane, coupling, bending, shear, SHEAR_FACTOR, formulation)
        plate, plate_load = plate_q4_general(
            width, height, bending,
            SHEAR_FACTOR * material.transverse_shear_modulus * thickness, formulation)
        coupled_plate = element[np.ix_(COUPLED_PLATE_ROWS, COUPLED_PLATE_ROWS)]
        scale = float(np.max(np.abs(plate)))
        assert float(np.max(np.abs(coupled_plate - plate))) / scale <= 1e-12
        assert float(np.max(np.abs(unit_load[COUPLED_PLATE_ROWS[::3]] - plate_load[::3]))) / (
            float(np.max(np.abs(plate_load)))) <= 1e-12
        coupled_membrane = element[np.ix_(COUPLED_MEMBRANE_ROWS, COUPLED_MEMBRANE_ROWS)]
        reference = membrane_q4(width, height, thickness, material.rotated_stiffness)
        assert float(np.max(np.abs(coupled_membrane - reference))) / float(
            np.max(np.abs(reference))) <= 1e-12
        assert float(np.max(np.abs(element[np.ix_(COUPLED_MEMBRANE_ROWS, COUPLED_PLATE_ROWS)]))) == 0.0


# --- L7: degeneration against the released schema 1.8 path ---

def _degeneration_documents():
    laminated = declaration()
    flat = {
        "schema_version": "1.8", "problem_type": "flat_plate_field",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": 2.0, "ly": 1.0, "nx": 8, "ny": 4, "thickness": 0.05,
                  "material": dict(ORTHO, kind="orthotropic", axis_angle_deg=20.0,
                                   transverse_shear_modulus=ORTHO["shear_modulus_12"]),
                  "formulation": "mitc4_rectangle", "shear_factor": SHEAR_FACTOR},
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                     "prescribed": {}},
        "loads": {"nodal": {"18": {"force": [130.0, -75.0, 210.0]}}, "pressure": 800.0},
        "analysis": {"type": "static"},
    }
    return laminated, flat


def test_l7_single_ply_degenerates_to_the_public_flat_field():
    laminated, flat = _degeneration_documents()
    result = solve_laminated_plate(laminated)
    reference = solve_flat_field(flat)
    centre = 2 * (8 + 1) + 4
    w_result = result.displacement[5 * centre + 2]
    w_reference = reference.displacement[5 * centre + 2]
    assert abs(w_result - w_reference) / abs(w_reference) <= 1e-10
    assert abs(result.strain_energy - reference.strain_energy) / abs(
        reference.strain_energy) <= 1e-10
    assert result.relative_residual <= 1e-8


def test_public_and_internal_entries_agree_and_hash_identically():
    laminated, _ = _degeneration_documents()
    public = solve_laminated_plate(laminated)
    spec = validate_laminated_plate_model(laminated)
    internal = _solve_laminated(spec.model, spec.supports, spec.loads)
    assert internal.input_hash == public.input_hash
    assert internal.input_hash == canonical_laminated_plate_input_hash(spec)
    assert np.array_equal(internal.displacement, public.displacement)


# --- L6: solved-level constant-curvature patch (internal entry) ---

def test_l6_constant_curvature_patch_pins_the_coupling_sign():
    ply_t = 0.0025
    layup = Laminate([Ply(cfrp(), 0.0, ply_t), Ply(cfrp(), 90.0, ply_t)])
    a, c, _, _ = layup.abd()
    nx = ny = 4
    lx = ly = 0.4
    kappa = 1.0e-3
    eps0 = np.linalg.solve(a, c @ np.array([kappa, 0.0, 0.0]))
    material = {"kind": "laminate",
                "plies": [cfrp_ply(0.0, ply_t), cfrp_ply(90.0, ply_t)]}
    x = np.linspace(0.0, lx, nx + 1)
    y = np.linspace(0.0, ly, ny + 1)
    prescribed = {}
    for j in range(ny + 1):
        for i in range(nx + 1):
            if i in (0, nx) or j in (0, ny):
                node = j * (nx + 1) + i
                prescribed[str(node)] = {"w": 0.5 * kappa * x[i] ** 2,
                                         "beta_x": kappa * x[i],
                                         "beta_y": 0.0}
    # rigid-mode pins for the free membrane field (LL u, v and LR v) merged
    # into the curvature prescriptions instead of overwriting them
    prescribed["0"].update({"u": 0.0, "v": 0.0})
    prescribed[str(nx)].update({"v": 0.0})
    result = _solve_laminated(
        {"lx": lx, "ly": ly, "nx": nx, "ny": ny, "material": material,
         "thickness": 2 * ply_t, "formulation": "mitc4_rectangle",
         "shear_factor": SHEAR_FACTOR, "orientation": None},
        {"bending": None, "inplane_mount": "prescribed_only", "prescribed": prescribed},
        {"nodal": {}, "pressure": 0.0})
    worst_u = worst_v = worst_bx = 0.0
    for j in range(ny + 1):
        for i in range(nx + 1):
            base = 5 * (j * (nx + 1) + i)
            worst_u = max(worst_u, abs(result.displacement[base]
                                       - (eps0[0] * x[i] + eps0[2] * y[j])))
            worst_v = max(worst_v, abs(result.displacement[base + 1] - eps0[1] * y[j]))
            worst_bx = max(worst_bx,
                           abs(result.displacement[base + 3] - kappa * x[i]))
    assert worst_u / (abs(eps0[0]) * lx) <= 1e-10
    assert worst_v <= 1e-12
    assert worst_bx <= 1e-12
    assert result.relative_residual <= 1e-8


def test_internal_entry_rejects_conflicting_prescriptions():
    with pytest.raises(ModelValidationError) as info:
        _solve_laminated(
            {"lx": 0.4, "ly": 0.4, "nx": 2, "ny": 2,
             "material": {"kind": "laminate", "plies": [cfrp_ply(0.0, 0.0025)]},
             "thickness": 0.0025, "orientation": None},
            {"bending": "hard_simply_supported", "inplane_mount": "minimal",
             "prescribed": {"0": {"u": 0.5}}},
            {"nodal": {}, "pressure": 0.0})
    assert info.value.code == "invalid_value"


# --- L13: per-ply recovery on a solved case ---

def test_l13_ply_stress_recovery_recomputes_bitwise():
    layup = reddy_laminate((0.0, 90.0, 90.0, 0.0), 0.025, shear23=REDDY_G23)
    material = {"kind": "laminate",
                "plies": [reddy_ply(angle, 0.025, transverse_shear_23=REDDY_G23)
                          for angle in (0.0, 90.0, 90.0, 0.0)]}
    result = _solve_laminated(
        {"lx": 1.0, "ly": 1.0, "nx": 8, "ny": 8, "material": material,
         "thickness": 0.1, "formulation": "mitc4_rectangle",
         "shear_factor": SHEAR_FACTOR, "orientation": None},
        {"bending": "hard_simply_supported", "inplane_mount": "minimal", "prescribed": {}},
        {"nodal": {}, "pressure": 1.0e3})
    strains, curvatures = result.element_section_strains
    index = result.mesh.element_count // 2
    worst = scale = 0.0
    for ply_index, (ply, lower, upper) in enumerate(layup.levels()):
        qbar = layup.rotated(ply)
        for surface, z in enumerate((lower, upper)):
            expected = qbar @ (strains[index] - z * curvatures[index])
            reported = result.element_ply_stresses[index, ply_index, surface]
            worst = max(worst, float(np.max(np.abs(reported - expected))))
            scale = max(scale, float(np.max(np.abs(expected))))
            rotation = voigt_rotations(ply.angle)[1]
            assert np.array_equal(
                result.element_ply_stresses_material_axes[index, ply_index, surface],
                rotation @ reported)
    assert worst / scale == 0.0


def test_l13_material_axis_view_is_energy_equivalent():
    angled = Laminate([Ply(cfrp(), angle, 0.0025) for angle in (45.0, -45.0, -45.0, 45.0)])
    ply = angled.plies[0]
    _, stress_rotation = voigt_rotations(ply.angle)
    sigma_field = angled.rotated(ply) @ np.array([1.0e-4, 0.0, 0.0])
    sigma_material = stress_rotation @ sigma_field
    compliance_field = np.linalg.inv(angled.rotated(ply))
    compliance_material = np.linalg.inv(ply.material.reduced_stiffness)
    field_energy = float(sigma_field @ compliance_field @ sigma_field)
    material_energy = float(sigma_material @ compliance_material @ sigma_material)
    assert abs(field_energy - material_energy) / field_energy <= 1e-12


# --- L14: the 1800-DOF scale case ---

def _scale_case():
    material = {"kind": "laminate",
                "plies": [reddy_ply(angle, 0.0025)
                          for angle in (0.0, 90.0, 90.0, 0.0) * 2]}
    parameters = {"lx": 1.0, "ly": 1.0, "nx": 19, "ny": 17, "material": material,
                  "thickness": 0.02, "formulation": "q4_full",
                  "shear_factor": SHEAR_FACTOR, "orientation": None}
    supports = {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                "prescribed": {}}
    loads = {"nodal": {"100": [50.0, 30.0, 120.0]}, "pressure": 500.0}
    return parameters, supports, loads


def test_l14_scale_residual_energy_and_reaction_balance():
    parameters, supports, loads = _scale_case()
    assert 5 * 20 * 18 == 1800
    result = _solve_laminated(parameters, supports, loads)
    assert result.mesh.dof_count == 1800
    assert result.relative_residual <= 1e-8
    assert result.strain_energy > 0.0

    # rebuild the applied load from the declaration, independently of the solve
    force_total = np.zeros(result.mesh.dof_count)
    force_total[5 * 100:5 * 100 + 3] = [50.0, 30.0, 120.0]
    layup = reddy_laminate((0.0, 90.0, 90.0, 0.0) * 2, 0.0025)
    width, height = 1.0 / 19, 1.0 / 17
    element, unit_load = coupled_field_element(width, height, *layup.abd(),
                                               SHEAR_FACTOR, "q4_full")
    interleaved_load = np.zeros(20)
    interleaved_load[2::5] = unit_load[COUPLED_PLATE_ROWS[::3]]
    for nodes in result.mesh.elements():
        dofs = np.array([5 * node + k for node in nodes for k in range(5)])
        force_total[dofs[2::5]] += 500.0 * interleaved_load[2::5]
    work = float(result.displacement @ force_total)
    assert abs(2.0 * result.strain_energy - work) / abs(work) <= 1e-10

    reactions = result.reactions.reshape(-1, 5)
    applied = force_total.reshape(-1, 5)
    balance = reactions.sum(axis=0) + applied.sum(axis=0)
    assert float(np.linalg.norm(balance)) / float(
        np.linalg.norm(applied.sum(axis=0))) <= 1e-10
    # centre-element ply stress magnitude is healthy at ~8.3e5 Pa for this
    # load level. (The design probe's centre_section inverted its block
    # permutation, so its 5.4e7 note is an artifact of scrambled section
    # strains; the solve itself is bit-identical to the probe.)
    centre_stress = float(np.max(np.abs(result.element_ply_stresses)))
    assert 1.0e5 <= centre_stress <= 1.0e7


# --- L15: the frozen adversarial input battery through the product validator ---

@pytest.mark.parametrize("label,mutate,code,path", [
    ("nonfinite_modulus",
     lambda d: d["model"]["material"]["plies"][0]["material"].update(
         young_modulus_1=float("inf")), "invalid_value",
     "/model/material/plies/0/material/young_modulus_1"),
    ("negative_modulus",
     lambda d: d["model"]["material"]["plies"][0]["material"].update(
         shear_modulus_12=-1.0), "invalid_value",
     "/model/material/plies/0/material/shear_modulus_12"),
    ("poisson_out_of_bounds",
     lambda d: d["model"]["material"]["plies"][0]["material"].update(
         poisson_ratio_12=5.0), "invalid_value",
     "/model/material/plies/0/material/poisson_ratio_12"),
    ("negative_shear13",
     lambda d: d["model"]["material"]["plies"][0].update(transverse_shear_13=-1.0),
     "invalid_value", "/model/material/plies/0/transverse_shear_13"),
    ("negative_shear_factor", lambda d: d["model"].update(shear_factor=-5.0),
     "invalid_value", "/model/shear_factor"),
    ("orientation_not_normalized",
     lambda d: d["model"]["orientation"].update(e1=[2.0, 0.0, 0.0]), "invalid_value",
     "/model/orientation/e1"),
    ("orientation_left_handed",
     lambda d: d["model"].update(orientation={"origin": [0, 0, 0], "e1": [0, 1, 0],
                                              "e2": [1, 0, 0]}), "invalid_value",
     "/model/orientation/e2"),
    ("mount_prescribed_overlap", lambda d: d["supports"].update(prescribed={"0": {"u": 0.5}}),
     "invalid_value", "/supports/prescribed/0/u"),
    ("model_thickness_present", lambda d: d["model"].update(thickness=0.05),
     "unknown_field", "/model/thickness"),
    ("ply_count_over_cap",
     lambda d: d["model"]["material"].update(
         plies=[dict(d["model"]["material"]["plies"][0])] * 65), "size_limit",
     "/model/material/plies"),
    ("angle_180", lambda d: d["model"]["material"]["plies"][0].update(angle_deg=180.0),
     "invalid_value", "/model/material/plies/0/angle_deg"),
    ("non_si_units",
     lambda d: d.update(units={"length": "mm", "force": "N", "stress": "Pa"}),
     "unsupported_unit", "/units/length"),
    ("mitc4_clamped", lambda d: (d["model"].update(formulation="mitc4_rectangle"),
                                 d["supports"].update(bending="clamped")),
     "unsupported_support", "/supports/bending"),
    ("string_thickness",
     lambda d: d["model"]["material"]["plies"][0].update(thickness="0.05"),
     "invalid_value", "/model/material/plies/0/thickness"),
])
def test_l15_negative_battery(label, mutate, code, path):
    doc = declaration()
    mutate(doc)
    with pytest.raises(ModelValidationError) as info:
        validate_laminated_plate_model(doc)
    assert info.value.code == code, label
    assert info.value.path == path, label


def test_l15_minus_180_is_the_valid_boundary_control():
    validate_laminated_plate_model(declaration(**{"model/material/plies/angle_deg": -180.0}))


# --- result contract, residual semantics and the sparse path ---

def test_result_contract_and_residual_helpers():
    laminated, _ = _degeneration_documents()
    result = solve_laminated_plate(laminated)
    assert isinstance(result, LaminatedPlate)
    assert result.mesh.node_count == 45
    assert result.dof_labels[5 * 19 + 3] == "node19/beta_x"
    assert result.verification_status == "solved_unverified"
    assert result.versions["anf"] and result.versions["numpy"]
    assert result.input_hash == canonical_laminated_plate_input_hash(laminated)
    assert result.relative_residual <= 1e-8
    assert result.backward_error <= 1e-12
    assert result.scaled_residual <= 1e-8
    assert result.element_shear_forces.shape == (32, 2)
    assert result.element_ply_stresses.shape == (32, 1, 2, 3)
    assert result.element_ply_transverse_shear.shape == (32, 1, 2)
    assert result.ply_angles_deg == (20.0,)


def test_unstable_input_is_rejected_as_ill_conditioned():
    from anf.structures import StructureSolveError

    # prescribed_only leaves the membrane field unpinned: rigid modes remain
    doc = declaration()
    doc["supports"] = {"bending": "hard_simply_supported", "inplane_mount":
                       "prescribed_only", "prescribed": {}}
    doc["loads"] = {"nodal": {}, "pressure": 1.0e3}
    with pytest.raises(StructureSolveError) as info:
        solve_laminated_plate(doc)
    assert info.value.code in ("unstable_or_ill_conditioned",)


def test_dense_and_sparse_paths_agree():
    pytest.importorskip("scipy.sparse")
    from anf.backends.scipy import SparseSolve

    doc = declaration()
    doc["loads"] = {"nodal": {"27": {"force": [250.0, -80.0, 0.0]}}, "pressure": 600.0}
    dense = solve_laminated_plate(doc)
    sparse = solve_laminated_plate(doc, sparse=SparseSolve())
    assert np.max(np.abs(dense.displacement - sparse.displacement)) <= 1e-12
    assert sparse.relative_residual <= 1e-8
    assert abs(dense.strain_energy - sparse.strain_energy) <= 1e-12 * abs(
        dense.strain_energy)


# ---------------------------------------------------------------------------
# PR D: closed-form anchors (L8-L12) and the example
# ---------------------------------------------------------------------------

E2_REDDY = 1.0e9


def _modal_systems(laminate, lx, ly, load_modes):
    """Per-mode (bending stiffness, shear stiffness, load, centre sign) tuples.

    Independent analytic modal (Galerkin) reference for S-1 cross-ply plates;
    shares no discretisation code with the element. Per mode (m, n):
    u0 = U cos(ax) sin(by), v0 = V sin(ax) cos(by), w = W sin(ax) sin(by),
    beta_x = Fx cos(ax) sin(by), beta_y = Fy sin(ax) cos(by). The modal matrix
    is affine in the shear factor, so kappa sweeps reuse these systems.
    """
    a_stiff, c_stiff, d_stiff, shear_s = laminate.abd()
    if abs(shear_s[0, 1]) > 1e-12 * max(abs(shear_s[0, 0]), abs(shear_s[1, 1])):
        raise ValueError("modal reference requires a diagonal A_s (cross-ply)")
    systems = []
    for (m, n), q_mn in load_modes.items():
        alpha, beta = m * math.pi / lx, n * math.pi / ly

        def eps0_amp(x):
            u, v = x[0], x[1]
            return np.array([-u * alpha, -v * beta, -u * beta - v * alpha])

        def kappa_amp(x):
            fx, fy = x[3], x[4]
            return np.array([-fx * alpha, -fy * beta, -fx * beta - fy * alpha])

        def shear_amp(x):
            return np.array([x[2] * alpha - x[3], x[2] * beta - x[4]])

        k_bending = np.zeros((5, 5))
        k_shear = np.zeros((5, 5))
        for row in range(5):
            for col in range(5):
                unit_r = np.zeros(5); unit_r[row] = 1.0
                unit_c = np.zeros(5); unit_c[col] = 1.0
                e_r, k_r = eps0_amp(unit_r), kappa_amp(unit_r)
                e_c, k_c = eps0_amp(unit_c), kappa_amp(unit_c)
                g_r, g_c = shear_amp(unit_r), shear_amp(unit_c)
                k_bending[row, col] = (e_r @ a_stiff @ e_c + k_r @ d_stiff @ k_c
                                       - e_r @ c_stiff @ k_c - k_r @ c_stiff @ e_c)
                k_shear[row, col] = g_r @ shear_s @ g_c
        rhs = np.zeros(5)
        rhs[2] = q_mn
        centre_sign = math.sin(m * math.pi / 2.0) * math.sin(n * math.pi / 2.0)
        systems.append((k_bending, k_shear, rhs, centre_sign))
    return systems


def _uniform_load_modes(pressure, terms):
    """Fourier amplitudes q_mn = 16 q0 / (pi^2 m n) of a uniform pressure."""
    return {(m, n): 16.0 * pressure / (math.pi ** 2 * m * n)
            for m in range(1, terms + 1, 2) for n in range(1, terms + 1, 2)}


def _modal_deflection(laminate, shear_factor, lx, ly, load_modes):
    total_w = 0.0
    for k_bending, k_shear, rhs, centre_sign in _modal_systems(
            laminate, lx, ly, load_modes):
        amplitude = np.linalg.solve(k_bending + shear_factor * k_shear, rhs)
        total_w += centre_sign * amplitude[2]
    return total_w


def _udl_document(plies, grid, *, mount="minimal", shear_factor=SHEAR_FACTOR):
    doc = {
        "schema_version": "1.9", "problem_type": "laminated_plate",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": 1.0, "ly": 1.0, "nx": grid, "ny": grid,
                  "material": {"kind": "laminate", "plies": plies},
                  "formulation": "mitc4_rectangle", "shear_factor": shear_factor},
        "supports": {"bending": "hard_simply_supported", "inplane_mount": mount,
                     "prescribed": {}},
        "loads": {"nodal": {}, "pressure": 1.0e3},
        "analysis": {"type": "static"},
    }
    return doc


def _centre_deflection(result, grid):
    centre = (grid // 2) * (grid + 1) + grid // 2
    return float(result.displacement[5 * centre + 2])


def _s1_inplane_prescribed(grid):
    """v = 0 on x-edges and u = 0 on y-edges (S-1 tangential constraint)."""
    prescribed = {}
    for j in range(grid + 1):
        for i in (0, grid):
            prescribed[str(j * (grid + 1) + i)] = {"v": 0.0}
    for i in range(grid + 1):
        for j in (0, grid):
            prescribed.setdefault(str(j * (grid + 1) + i), {})["u"] = 0.0
    return prescribed


def test_l8_symmetric_reddy_udl_against_the_modal_closed_form():
    plies = [reddy_ply(angle, 0.025, transverse_shear_23=REDDY_G23)
             for angle in (0.0, 90.0, 90.0, 0.0)]
    result = solve_laminated_plate(_udl_document(plies, 16))
    layup = reddy_laminate((0.0, 90.0, 90.0, 0.0), 0.025, shear23=REDDY_G23)
    closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    fe_w = _centre_deflection(result, 16)
    assert abs(fe_w - closed) / abs(closed) <= 1e-3
    wbar = 100.0 * E2_REDDY * layup.thickness ** 3 * fe_w / 1.0e3
    assert abs(wbar - 1.0247) / 1.0247 <= 2e-3          # recorded 1.0247
    closed_99 = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                                  _uniform_load_modes(1.0e3, 99))
    assert abs(closed - closed_99) / abs(closed) <= 1e-6
    assert result.relative_residual <= 1e-8


def test_l9_antisymmetric_udl_with_the_s1_pointwise_prescriptions():
    plies = [reddy_ply(angle, 0.05, transverse_shear_23=REDDY_G23)
             for angle in (0.0, 90.0)]
    doc = _udl_document(plies, 12, mount="prescribed_only")
    doc["supports"]["prescribed"] = _s1_inplane_prescribed(12)
    result = solve_laminated_plate(doc)
    layup = reddy_laminate((0.0, 90.0), 0.05, shear23=REDDY_G23)
    closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    fe_w = _centre_deflection(result, 12)
    assert abs(fe_w - closed) / abs(closed) <= 8e-3
    wbar = 100.0 * E2_REDDY * layup.thickness ** 3 * fe_w / 1.0e3
    assert abs(wbar - 1.9411) / 1.9411 <= 8e-3          # recorded 1.9411
    assert result.relative_residual <= 1e-8


def test_l10_separated_transverse_shear_softens_the_plate():
    plies = [cfrp_ply(angle, 0.025, transverse_shear_13=G13_SEP,
                      transverse_shear_23=G23_SEP)
             for angle in (0.0, 90.0, 90.0, 0.0)]
    result = solve_laminated_plate(_udl_document(plies, 12))
    layup = Laminate([Ply(cfrp(), angle, 0.025, shear13=G13_SEP, shear23=G23_SEP)
                      for angle in (0.0, 90.0, 90.0, 0.0)])
    closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    fe_w = _centre_deflection(result, 12)
    assert abs(fe_w - closed) / abs(closed) <= 2e-3
    equal = Laminate([Ply(cfrp(), angle, 0.025)
                      for angle in (0.0, 90.0, 90.0, 0.0)])
    equal_result = solve_laminated_plate(
        _udl_document([cfrp_ply(angle, 0.025)
                       for angle in (0.0, 90.0, 90.0, 0.0)], 12))
    equal_w = _centre_deflection(equal_result, 12)
    assert (fe_w - equal_w) / equal_w >= 0.10            # recorded +18.7%


def test_l11_isotropic_classic_coefficient_and_the_thin_limit():
    layup = Laminate([Ply(isotropic(), 0.0, 0.01)])
    result = solve_laminated_plate(_udl_document(
        [{"angle_deg": 0.0, "thickness": 0.01,
          "material": dict(ISO, kind="isotropic")}], 16))
    fe_w = _centre_deflection(result, 16)
    rigidity = 210e9 * 0.01 ** 3 / (12.0 * (1.0 - 0.3 ** 2))
    classic = 0.004062 * 1.0e3 / rigidity
    assert abs(fe_w - classic) / classic <= 2e-3

    # thin-limit consistency with the published [0/90] column (a/h = 100):
    # the published Exact rows belong to Reddy's higher-order theory, so only
    # the thin limit is gated (recorded +0.016%)
    ply_t = 0.01 / 2.0
    thin = Laminate([Ply(reddy(), 0.0, ply_t, shear23=REDDY_G23),
                     Ply(reddy(), 90.0, ply_t, shear23=REDDY_G23)])
    closed = _modal_deflection(thin, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    wbar = 100.0 * E2_REDDY * thin.thickness ** 3 * closed / 1.0e3
    assert abs(wbar - 1.6977) / 1.6977 <= 5e-3


@pytest.mark.parametrize("label,angles,ply_t,mount", [
    ("symmetric", (0.0, 90.0, 90.0, 0.0), 0.025, "minimal"),
    ("antisymmetric", (0.0, 90.0), 0.05, "prescribed_only"),
])
def test_l12_mesh_convergence_is_monotone(label, angles, ply_t, mount):
    layup = reddy_laminate(angles, ply_t, shear23=REDDY_G23)
    closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    plies = [reddy_ply(angle, ply_t, transverse_shear_23=REDDY_G23)
             for angle in angles]
    errors = []
    for grid in (4, 6, 8, 12, 16):
        doc = _udl_document(plies, grid, mount=mount)
        if mount == "prescribed_only":
            doc["supports"]["prescribed"] = _s1_inplane_prescribed(grid)
        result = solve_laminated_plate(doc)
        errors.append(abs(_centre_deflection(result, grid) - closed) / abs(closed))
    assert all(left >= right for left, right in zip(errors, errors[1:]))
    if label == "symmetric":
        assert errors[0] <= 8e-3
        assert errors[-1] <= 1e-3
    else:
        assert errors[0] <= 4e-2
        assert errors[-1] <= 5e-3


def test_l12_thickness_sweep_stays_within_the_band():
    errors = {}
    for aspect in (4, 10, 20, 100):
        ply_t = 0.1 / aspect / 4.0
        layup = reddy_laminate((0.0, 90.0, 90.0, 0.0), ply_t, shear23=REDDY_G23)
        closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                                   _uniform_load_modes(1.0e3, 199))
        plies = [reddy_ply(angle, ply_t, transverse_shear_23=REDDY_G23)
                 for angle in (0.0, 90.0, 90.0, 0.0)]
        result = solve_laminated_plate(_udl_document(plies, 16))
        errors[aspect] = abs(_centre_deflection(result, 16) - closed) / abs(closed)
        assert errors[aspect] <= 5e-3


def test_l12_q4_full_shear_locking_is_the_documented_limitation():
    ply_t = 0.1 / 100 / 4.0
    layup = reddy_laminate((0.0, 90.0, 90.0, 0.0), ply_t, shear23=REDDY_G23)
    closed = _modal_deflection(layup, SHEAR_FACTOR, 1.0, 1.0,
                               _uniform_load_modes(1.0e3, 199))
    plies = [reddy_ply(angle, ply_t, transverse_shear_23=REDDY_G23)
             for angle in (0.0, 90.0, 90.0, 0.0)]
    ratios = {}
    for formulation in ("mitc4_rectangle", "q4_full"):
        doc = _udl_document(plies, 16)
        doc["model"]["formulation"] = formulation
        result = solve_laminated_plate(doc)
        ratios[formulation] = _centre_deflection(result, 16) / closed
    assert ratios["q4_full"] <= 0.05        # recorded 0.0126 (shear locking)
    assert ratios["mitc4_rectangle"] >= 0.98


def test_laminated_example_runs():
    import runpy

    runpy.run_path(str(ROOT / "examples" / "laminated-plate" / "laminated_plate.py"),
                   run_name="__main__")
