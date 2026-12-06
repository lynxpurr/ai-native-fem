"""ANF-014 PR B: plane-stress material, Q4 membrane element and schema 1.8 validation.

The anchors follow the accepted design record with the thresholds frozen in its
section 10: A1 on the membrane-only assembly, A2 uniaxial closed forms, A3
rotation invariants with the signed direction field, and A10 stability. The
material negatives add the non-finite cases that the design-time rule accepted.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import runpy

import numpy as np
import pytest

from anf._linear import relative_residual
from anf.assembly import DenseAssembly
from anf.elements.membrane import MembraneQ4, membrane_q4, plate_q4_general
from anf.materials import (
    PlaneStressMaterial,
    reduced_stiffness,
    rotated_stiffness,
    stability_violation,
    voigt_rotations,
)
from anf.model import (
    ModelValidationError,
    canonical_flat_field_input_hash,
    validate_flat_field_model,
)

ROOT = Path(__file__).resolve().parents[1]

ORTHO = {"young_modulus_1": 140e9, "young_modulus_2": 9e9,
         "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}
ISO = {"young_modulus": 210e9, "poisson_ratio": 0.3}
THICKNESS = 0.05
MAX_RELATIVE_RESIDUAL = 1e-8


def _material(theta=0.0):
    return PlaneStressMaterial(axis_angle=theta, **ORTHO)


def _element_nodes(nx, ny, i, j):
    """Corner nodes counter-clockwise from the lower-left corner."""
    width = nx + 1
    return (j * width + i, j * width + i + 1, (j + 1) * width + i + 1, (j + 1) * width + i)


def _node_coordinates(lx, ly, nx, ny):
    return [(i * lx / nx, j * ly / ny) for j in range(ny + 1) for i in range(nx + 1)]


def _membrane_system(lx, ly, nx, ny, material, thickness=THICKNESS):
    """Assemble a membrane-only rectangle and return the global stiffness."""
    element = membrane_q4(lx / nx, ly / ny, thickness, material.rotated_stiffness)
    assembly = DenseAssembly(2 * (nx + 1) * (ny + 1))
    for j in range(ny):
        for i in range(nx):
            nodes = _element_nodes(nx, ny, i, j)
            assembly.add([2 * node + k for node in nodes for k in (0, 1)], element)
    return assembly.finish()


def _solve(stiffness, force, prescribed):
    """Solve with prescribed values; the residual uses the effective right-hand side."""
    fixed = np.array(sorted(prescribed), dtype=int)
    free = np.setdiff1d(np.arange(force.size), fixed)
    values = np.zeros(force.size)
    values[fixed] = [prescribed[dof] for dof in fixed]
    rhs = force[free] - stiffness[np.ix_(free, fixed)] @ values[fixed]
    displacement = np.zeros(force.size)
    displacement[free] = np.linalg.solve(stiffness[np.ix_(free, free)], rhs)
    displacement[fixed] = values[fixed]
    imbalance = stiffness @ displacement - force
    return displacement, relative_residual(imbalance[free], rhs)


def _local(displacement, nodes):
    return np.array([displacement[2 * node + k] for node in nodes for k in (0, 1)])


def test_reduced_stiffness_inverts_the_orthotropic_compliance():
    first, second = ORTHO["young_modulus_1"], ORTHO["young_modulus_2"]
    nu12, shear = ORTHO["poisson_ratio_12"], ORTHO["shear_modulus_12"]
    nu21 = nu12 * second / first
    compliance = np.array([[1.0 / first, -nu21 / second, 0.0],
                           [-nu12 / first, 1.0 / second, 0.0],
                           [0.0, 0.0, 1.0 / shear]])
    assert np.allclose(reduced_stiffness(**ORTHO), np.linalg.inv(compliance), rtol=1e-12, atol=0.0)
    isotropic = PlaneStressMaterial.isotropic(ISO["young_modulus"], ISO["poisson_ratio"])
    factor = ISO["young_modulus"] / (1.0 - ISO["poisson_ratio"] ** 2)
    expected = factor * np.array([[1.0, ISO["poisson_ratio"], 0.0],
                                  [ISO["poisson_ratio"], 1.0, 0.0],
                                  [0.0, 0.0, (1.0 - ISO["poisson_ratio"]) / 2.0]])
    assert np.allclose(isotropic.reduced_stiffness, expected, rtol=1e-12, atol=0.0)


def test_a2_uniaxial_closed_form_at_theta_0_and_90():
    lx, ly, strain = 2.0, 1.0, 5.0e-4
    cases = (
        (0.0, ORTHO["young_modulus_1"], ORTHO["poisson_ratio_12"]),
        (math.pi / 2.0, ORTHO["young_modulus_2"],
         ORTHO["poisson_ratio_12"] * ORTHO["young_modulus_2"] / ORTHO["young_modulus_1"]),
    )
    for theta, axial, poisson in cases:
        material = _material(theta)
        stiffness = _membrane_system(lx, ly, 1, 1, material)
        prescribed = {2 * node: strain * x
                      for node, (x, _) in enumerate(_node_coordinates(lx, ly, 1, 1))}
        prescribed[1] = 0.0
        displacement, residual = _solve(stiffness, np.zeros(stiffness.shape[0]), prescribed)
        compliance = material.compliance
        transverse = compliance[0, 1] / compliance[0, 0] * strain
        assert abs(1.0 / compliance[0, 0] - axial) / axial <= 1e-12
        assert transverse / strain == pytest.approx(-poisson, rel=1e-12)
        assert abs(displacement[2 * 3 + 1] - transverse * ly) <= 1e-12
        element = MembraneQ4(lx, ly, THICKNESS, material)
        stress = element.stress(_local(displacement, _element_nodes(1, 1, 0, 0)))
        reference = strain / compliance[0, 0]
        assert abs(stress[0] - reference) / abs(reference) <= 1e-12
        assert residual <= MAX_RELATIVE_RESIDUAL


def test_a3_rotation_invariants_and_the_signed_direction():
    stiffness = reduced_stiffness(**ORTHO)
    normalizer = float(np.max(np.abs(stiffness)))
    assert np.max(np.abs(rotated_stiffness(stiffness, 0.0) - stiffness)) <= 1e-12 * normalizer
    quarter = rotated_stiffness(stiffness, math.pi / 2.0)
    assert abs(quarter[0, 0] - stiffness[1, 1]) <= 1e-12 * normalizer
    assert abs(quarter[2, 2] - stiffness[2, 2]) <= 1e-12 * normalizer
    diagonal = rotated_stiffness(stiffness, math.pi / 4.0)
    typed_11 = 0.25 * (stiffness[0, 0] + stiffness[1, 1] + 2.0 * stiffness[0, 1]
                       + 4.0 * stiffness[2, 2])
    assert abs(diagonal[0, 0] - typed_11) <= 1e-12 * normalizer
    theta = math.radians(20.0)
    rotated = rotated_stiffness(stiffness, theta)
    cosine, sine = math.cos(theta), math.sin(theta)
    typed_16 = ((stiffness[0, 0] - stiffness[0, 1] - 2.0 * stiffness[2, 2]) * sine * cosine ** 3
                - (stiffness[1, 1] - stiffness[0, 1] - 2.0 * stiffness[2, 2]) * sine ** 3 * cosine)
    assert rotated[0, 2] > 0.0
    assert abs(rotated[0, 2] - typed_16) <= 1e-12 * normalizer
    isotropic = PlaneStressMaterial.isotropic(ISO["young_modulus"],
                                              ISO["poisson_ratio"]).reduced_stiffness
    for angle in np.linspace(0.0, math.pi, 13):
        current = rotated_stiffness(stiffness, angle)
        assert np.max(np.abs(current - current.T)) <= 1e-12 * normalizer
        assert np.max(np.abs(rotated_stiffness(stiffness, angle + math.pi)
                             - current)) <= 1e-12 * normalizer
        assert np.max(np.abs(rotated_stiffness(isotropic, angle) - isotropic)) <= 1e-12 * normalizer
    strain = np.array([0.3, -1.7, 2.2])
    strain_rotation, _ = voigt_rotations(math.pi / 6.0)
    rotated = rotated_stiffness(stiffness, math.pi / 6.0)
    material_strain = strain_rotation @ strain
    assert abs(strain @ rotated @ strain
               - material_strain @ stiffness @ material_strain) <= 1e-12 * normalizer


def test_a10_stability_rule_and_boundary_facts():
    first, second, shear = ORTHO["young_modulus_1"], ORTHO["young_modulus_2"], ORTHO["shear_modulus_12"]
    bound = math.sqrt(first / second)
    assert stability_violation(first, second, 0.3, shear) is None
    assert stability_violation(first, second, -0.3, shear) is None
    for poisson in (bound, bound * 1.05, -bound, -bound * 1.05):
        assert stability_violation(first, second, poisson, shear) == "reject_poisson_out_of_bounds"
    assert stability_violation(-1.0, second, 0.3, shear) == "reject_nonpositive_modulus"
    assert stability_violation(first, second, 0.3, 0.0) == "reject_nonpositive_modulus"
    assert abs(1.0 - bound * (bound * second / first)) <= 1e-12
    just_inside = reduced_stiffness(first, second, bound * (1.0 - 1e-9), shear)
    assert float(np.min(np.linalg.eigvalsh(just_inside))) == pytest.approx(shear, rel=1e-9)
    over_bound = reduced_stiffness(first, second, bound * 1.05, shear)
    assert np.linalg.det(over_bound) < 0.0
    assert float(np.min(np.linalg.eigvalsh(over_bound))) < 0.0
    negative_ok = reduced_stiffness(first, second, -0.3, shear)
    assert float(np.min(np.linalg.eigvalsh(negative_ok))) == pytest.approx(shear, rel=1e-9)
    negative_over = reduced_stiffness(first, second, -bound * 1.05, shear)
    assert np.linalg.det(negative_over) < 0.0
    assert float(np.min(np.linalg.eigvalsh(negative_over))) < 0.0


@pytest.mark.parametrize("moduli", [
    (math.inf, 9e9, 0.3, 4.6e9),
    (140e9, math.inf, 0.3, 4.6e9),
    (140e9, 9e9, 0.3, math.inf),
    (140e9, 9e9, math.inf, 4.6e9),
    (math.nan, 9e9, 0.3, 4.6e9),
    (140e9, 9e9, 0.3, math.nan),
    (140e9, 9e9, math.nan, 4.6e9),
])
def test_stability_rule_rejects_non_finite_moduli(moduli):
    assert stability_violation(*moduli) == "reject_nonfinite"


def test_membrane_element_has_three_rigid_modes_and_is_symmetric():
    element = MembraneQ4(0.5, 0.25, THICKNESS, _material(0.2)).stiffness()
    eigenvalues = np.linalg.eigvalsh(element)
    largest = float(eigenvalues[-1])
    assert int(np.sum(np.abs(eigenvalues) <= 1e-12 * largest)) == 3
    assert eigenvalues[3] > 1e-12 * largest
    assert float(np.max(np.abs(element - element.T)) / np.linalg.norm(element, "fro")) <= 1e-12
    corners = ((0.0, 0.0), (0.5, 0.0), (0.5, 0.25), (0.0, 0.25))
    rigid = np.array([value for x, y in corners for value in (-0.3 * y, 0.3 * x)])
    assert float(np.linalg.norm(element @ rigid)
                 / (np.linalg.norm(element, 2) * np.linalg.norm(rigid))) <= 1e-12
    strained = np.array([value for x, y in corners for value in (1e-4 * x, 2e-4 * y)])
    assert float(strained @ element @ strained / 2.0) > 0.0


def test_material_and_element_derived_quantities():
    material = _material(math.radians(20.0))
    assert material.poisson_ratio_21 == pytest.approx(
        ORTHO["poisson_ratio_12"] * ORTHO["young_modulus_2"] / ORTHO["young_modulus_1"], rel=1e-15)
    assert np.array_equal(material.reduced_stiffness, reduced_stiffness(**ORTHO))
    assert np.array_equal(material.rotated_stiffness,
                          rotated_stiffness(reduced_stiffness(**ORTHO), math.radians(20.0)))
    assert np.allclose(material.compliance, np.linalg.inv(material.rotated_stiffness), rtol=1e-12)
    assert material.transverse_shear_modulus == ORTHO["shear_modulus_12"]
    isotropic = PlaneStressMaterial.isotropic(ISO["young_modulus"], ISO["poisson_ratio"])
    assert isotropic.shear_modulus_12 == pytest.approx(
        ISO["young_modulus"] / (2.0 * (1.0 + ISO["poisson_ratio"])), rel=1e-15)
    assert isotropic.transverse_shear_modulus == isotropic.shear_modulus_12
    element = MembraneQ4(1.0, 0.5, THICKNESS, _material(0.0))
    corners = ((0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5))
    local = np.array([value for x, y in corners for value in (1e-4 * x, 3e-4 * y)])
    strain = element.strain(local)
    assert np.allclose(strain, [1e-4, 3e-4, 0.0], rtol=1e-12, atol=1e-18)
    stress = element.stress(local)
    assert np.allclose(stress, _material(0.0).rotated_stiffness @ strain, rtol=1e-12)
    assert np.allclose(element.membrane_forces(local), THICKNESS * stress, rtol=1e-12)
    with pytest.raises(ValueError, match="eight local DOFs"):
        element.strain(np.zeros(6))


def test_material_and_element_reject_invalid_input():
    with pytest.raises(ValueError, match="reject_nonpositive_modulus"):
        PlaneStressMaterial(-1.0, 9e9, 0.3, 4.6e9)
    with pytest.raises(ValueError, match="reject_poisson_out_of_bounds"):
        PlaneStressMaterial(140e9, 9e9, 4.0, 4.6e9)
    with pytest.raises(ValueError, match="reject_nonfinite"):
        PlaneStressMaterial(math.inf, 9e9, 0.3, 4.6e9)
    with pytest.raises(ValueError, match="reject_nonfinite"):
        PlaneStressMaterial(140e9, 9e9, 0.3, math.inf)
    with pytest.raises(ValueError, match="reject_nonfinite_angle"):
        PlaneStressMaterial(140e9, 9e9, 0.3, 4.6e9, axis_angle=math.nan)
    with pytest.raises(ValueError, match="reject_nonpositive_modulus"):
        PlaneStressMaterial(140e9, 9e9, 0.3, 4.6e9, transverse_shear_modulus=0.0)
    with pytest.raises(ValueError, match="reject_poisson_out_of_bounds"):
        PlaneStressMaterial.isotropic(210e9, 1.0)
    with pytest.raises(ValueError, match="positive finite"):
        MembraneQ4(0.0, 0.25, THICKNESS, _material())
    with pytest.raises(ValueError, match="positive finite"):
        MembraneQ4(0.5, 0.25, 0.0, _material())


def test_a1_constant_strain_patch_on_the_membrane_only_assembly():
    lx, ly, nx, ny = 2.0, 1.0, 2, 2
    material = _material(math.radians(30.0))
    stiffness = _membrane_system(lx, ly, nx, ny, material)
    strain = (1.0e-4, 3.0e-4, -2.0e-4)
    coordinates = _node_coordinates(lx, ly, nx, ny)
    interior = {j * (nx + 1) + i for j in range(1, ny) for i in range(1, nx)}
    prescribed = {}
    for node, (x, y) in enumerate(coordinates):
        if node not in interior:
            prescribed[2 * node] = strain[0] * x + strain[2] / 2.0 * y
            prescribed[2 * node + 1] = strain[1] * y + strain[2] / 2.0 * x
    displacement, residual = _solve(stiffness, np.zeros(stiffness.shape[0]), prescribed)
    error = 0.0
    for node, (x, y) in enumerate(coordinates):
        error = max(error,
                    abs(displacement[2 * node] - (strain[0] * x + strain[2] / 2.0 * y)),
                    abs(displacement[2 * node + 1] - (strain[1] * y + strain[2] / 2.0 * x)))
    assert error <= 1e-12
    element = MembraneQ4(lx / nx, ly / ny, THICKNESS, material)
    local = _local(displacement, _element_nodes(nx, ny, nx // 2, ny // 2))
    reference_strain = np.array(strain)
    measured_strain = element.strain(local)
    assert np.max(np.abs(measured_strain - reference_strain)) <= 1e-10 * np.max(np.abs(reference_strain))
    reference_stress = material.rotated_stiffness @ reference_strain
    measured_stress = element.stress(local)
    assert np.max(np.abs(measured_stress - reference_stress)) <= 1e-10 * np.max(np.abs(reference_stress))
    assert residual <= MAX_RELATIVE_RESIDUAL


def declaration():
    """A schema 1.8 flat composite field declaration."""
    return {
        "schema_version": "1.8",
        "problem_type": "flat_plate_field",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {
            "lx": 2.0, "ly": 1.0, "nx": 8, "ny": 4, "thickness": 0.05,
            "material": {"kind": "orthotropic", "young_modulus_1": 140e9,
                         "young_modulus_2": 9e9, "poisson_ratio_12": 0.3,
                         "shear_modulus_12": 4.6e9, "axis_angle_deg": 20.0,
                         "transverse_shear_modulus": 4.6e9},
            "formulation": "mitc4_rectangle",
            "shear_factor": 0.8333333333333334,
            "orientation": {"origin": [0, 0, 0], "e1": [1, 0, 0], "e2": [0, 1, 0]},
        },
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                     "prescribed": {"5": {"u": 0.0005}}},
        "loads": {"nodal": {"18": {"force": [130.0, -75.0, 210.0]}}, "pressure": 800.0},
        "analysis": {"type": "static"},
    }


REJECTIONS = [
    ("schema", lambda d: d.update(schema_version="1.7"),
     "unsupported_schema", "/schema_version"),
    ("problem", lambda d: d.update(problem_type="rectangular_plate"),
     "unsupported_problem", "/problem_type"),
    ("unit", lambda d: d["units"].update(length="mm"), "unsupported_unit", "/units/length"),
    ("analysis", lambda d: d["analysis"].update(type="modal"),
     "unsupported_analysis", "/analysis/type"),
    ("missing-supports", lambda d: d.pop("supports"), "missing_field", "/supports"),
    ("model-field", lambda d: d["model"].update(extra=1), "unknown_field", "/model/extra"),
    ("material-field", lambda d: d["model"]["material"].update(extra=1),
     "unknown_field", "/model/material/extra"),
    ("material-kind", lambda d: d["model"]["material"].update(kind="laminate"),
     "unsupported_material", "/model/material/kind"),
    ("poisson-bound", lambda d: d["model"]["material"].update(poisson_ratio_12=3.95),
     "invalid_value", "/model/material/poisson_ratio_12"),
    ("modulus-inf", lambda d: d["model"]["material"].update(young_modulus_1=math.inf),
     "invalid_value", "/model/material/young_modulus_1"),
    ("shear-inf", lambda d: d["model"]["material"].update(shear_modulus_12=math.inf),
     "invalid_value", "/model/material/shear_modulus_12"),
    ("modulus-nan", lambda d: d["model"]["material"].update(young_modulus_2=math.nan),
     "invalid_value", "/model/material/young_modulus_2"),
    ("angle-range", lambda d: d["model"]["material"].update(axis_angle_deg=180.0),
     "invalid_value", "/model/material/axis_angle_deg"),
    ("mesh-size", lambda d: d["model"].update(nx=18, ny=18), "size_limit", "/model"),
    ("mesh-count", lambda d: d["model"].update(nx=1), "invalid_value", "/model/nx"),
    ("orientation-unit", lambda d: d["model"]["orientation"].update(e1=[1, 1, 0]),
     "invalid_value", "/model/orientation/e1"),
    ("orientation-orthogonal", lambda d: d["model"]["orientation"].update(e2=[1, 0, 0]),
     "invalid_value", "/model/orientation/e2"),
    ("orientation-zero", lambda d: d["model"]["orientation"].update(e1=[0, 0, 0]),
     "zero_length", "/model/orientation/e1"),
    ("prescribed-mount", lambda d: d["supports"]["prescribed"].update({"0": {"u": 0.0}}),
     "invalid_value", "/supports/prescribed/0/u"),
    ("prescribed-bending", lambda d: d["supports"]["prescribed"].update({"0": {"w": 0.0}}),
     "invalid_value", "/supports/prescribed/0/w"),
    ("prescribed-dof", lambda d: d["supports"]["prescribed"].update({"5": {"rz": 0.0}}),
     "unsupported_constraint", "/supports/prescribed/5/rz"),
    ("prescribed-node", lambda d: d["supports"]["prescribed"].update({"999": {"u": 0.0}}),
     "invalid_value", "/supports/prescribed/999"),
    ("prescribed-record", lambda d: d["supports"].update(
        prescribed={"node": "5", "dof": "u", "value": 0.0005}),
     "invalid_value", "/supports/prescribed/node"),
    ("mitc4-support", lambda d: d["supports"].update(bending="clamped"),
     "unsupported_support", "/supports/bending"),
    ("mount-choice", lambda d: d["supports"].update(inplane_mount="pinned"),
     "unsupported_constraint", "/supports/inplane_mount"),
    ("nodal-field", lambda d: d["loads"]["nodal"]["18"].update(moment=[0, 0, 0]),
     "unknown_field", "/loads/nodal/18/moment"),
    ("nodal-node", lambda d: d["loads"]["nodal"].update({"999": {"force": [0, 0, 0]}}),
     "invalid_value", "/loads/nodal/999"),
]


@pytest.mark.parametrize("label, mutate, code, path", REJECTIONS, ids=[row[0] for row in REJECTIONS])
def test_flat_field_rejections(label, mutate, code, path):
    doc = declaration()
    mutate(doc)
    with pytest.raises(ModelValidationError) as error:
        validate_flat_field_model(doc)
    assert error.value.code == code
    assert error.value.path == path


def test_flat_field_declaration_normalizes_and_hashes():
    doc = declaration()
    spec = validate_flat_field_model(doc)
    normalized = spec.to_dict()
    assert normalized["schema_version"] == "1.8"
    assert normalized["problem_type"] == "flat_plate_field"
    assert normalized["supports"] == {"bending": "hard_simply_supported",
                                     "inplane_mount": "minimal",
                                     "prescribed": {"5": {"u": 0.0005}}}
    assert normalized["model"]["material"]["transverse_shear_modulus"] == 4.6e9
    assert normalized["model"]["orientation"]["e3"] == [0.0, 0.0, 1.0]
    digest = canonical_flat_field_input_hash(doc)
    assert len(digest) == 64 and all(character in "0123456789abcdef" for character in digest)
    assert canonical_flat_field_input_hash(doc) == digest
    for mutate in (lambda d: d["supports"]["prescribed"].update({"5": {"u": 0.0006}}),
                   lambda d: d["loads"].update(pressure=801.0),
                   lambda d: d["model"]["material"].update(axis_angle_deg=21.0),
                   lambda d: d["supports"].update(inplane_mount="edge_fixed", prescribed={})):
        changed = declaration()
        mutate(changed)
        assert canonical_flat_field_input_hash(changed) != digest


def test_isotropic_declaration_defaults_the_transverse_shear_modulus():
    doc = declaration()
    doc["model"]["material"] = {"kind": "isotropic", "young_modulus": 210e9, "poisson_ratio": 0.3}
    material = validate_flat_field_model(doc).model["material"]
    assert material["kind"] == "isotropic"
    assert material["shear_modulus_12"] == pytest.approx(210e9 / (2.0 * 1.3), rel=1e-15)
    assert material["transverse_shear_modulus"] == material["shear_modulus_12"]
    assert material["axis_angle_deg"] == 0.0


def test_mesh_cap_is_the_1800_dof_total():
    accepted = declaration()
    accepted["model"].update(nx=19, ny=17)
    assert validate_flat_field_model(accepted).model["nx"] == 19
    rejected = declaration()
    rejected["model"].update(nx=18, ny=18)
    with pytest.raises(ModelValidationError) as error:
        validate_flat_field_model(rejected)
    assert error.value.code == "size_limit"


def test_prescribed_displacement_allows_interior_nodes():
    doc = declaration()
    doc["supports"]["prescribed"] = {"10": {"u": 1e-4, "v": -2e-4}}
    normalized = validate_flat_field_model(doc).to_dict()
    assert normalized["supports"]["prescribed"] == {"10": {"u": 1e-4, "v": -2e-4}}


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.8.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github" / "workflows" / "release-files.json"
    if not (schema_path.exists() and manifest_path.exists() and inventory_path.exists()):
        pytest.skip("schemas and packaging inventory ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.8"
    assert schema["properties"]["problem_type"]["const"] == "flat_plate_field"
    assert set(schema["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads", "analysis"}
    assert "include schemas/model-v1.8.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.8.json" in inventory["source_distribution"]
    assert "tests/test_membrane_fields.py" in inventory["source_distribution"]
    for entry in ("anf/elements/membrane.py", "anf/materials/__init__.py",
                  "anf/materials/plane_stress.py"):
        assert entry in inventory["package"]


# --------------------------------------------------------------------------- #
# PR C: flat composite field, assembly, solve and result contract
# --------------------------------------------------------------------------- #

from anf.fields import (  # noqa: E402
    _blocks,
    _material as _field_material,
    _normalized_hash,
    _scaled_residual,
    _solve_flat_field,
    solve_flat_field,
)
from anf.structures import StructureSolveError  # noqa: E402
from anf.structures import _residual as _structure_residual  # noqa: E402


def _composite_stiffness(parameters, material):
    """Assemble the composite field from the product element matrices."""
    width, height, _, _, membrane, plate, _ = _blocks(parameters, material)
    nx, ny = parameters["nx"], parameters["ny"]
    assembly = DenseAssembly(5 * (nx + 1) * (ny + 1))
    for j in range(ny):
        for i in range(nx):
            nodes = _element_nodes(nx, ny, i, j)
            assembly.add([5 * node + k for node in nodes for k in (0, 1)], membrane)
            assembly.add([5 * node + k for node in nodes for k in (2, 3, 4)], plate)
    return assembly.finish()


def _parameters(lx, ly, nx, ny, material, *, formulation="q4_full", shear_factor=5 / 6,
                orientation=None):
    return {"lx": lx, "ly": ly, "nx": nx, "ny": ny, "thickness": THICKNESS,
            "formulation": formulation, "shear_factor": shear_factor,
            "orientation": orientation, "material": material}


def _normalized_material(kind="orthotropic", **overrides):
    if kind == "isotropic":
        base = {"kind": "isotropic", "young_modulus_1": 210e9, "young_modulus_2": 210e9,
                "poisson_ratio_12": 0.3, "shear_modulus_12": 210e9 / 2.6,
                "axis_angle_deg": 0.0, "transverse_shear_modulus": 210e9 / 2.6}
    else:
        base = {"kind": "orthotropic", "young_modulus_1": 140e9, "young_modulus_2": 9e9,
                "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9,
                "axis_angle_deg": 0.0, "transverse_shear_modulus": 4.6e9}
    base.update(overrides)
    return base


def test_a1_patch_through_the_public_entry():
    ex, ey, gxy = 1.0e-4, 3.0e-4, -2.0e-4
    prescribed = {}
    for node, (x, y) in enumerate(_node_coordinates(2.0, 1.0, 2, 2)):
        if node in {0, 1, 2, 3, 5, 6, 7, 8}:
            prescribed[str(node)] = {"u": ex * x + gxy / 2.0 * y,
                                     "v": ey * y + gxy / 2.0 * x}
    doc = declaration()
    doc["model"].update(nx=2, ny=2, lx=2.0, ly=1.0, formulation="q4_full",
                        material={**doc["model"]["material"], "axis_angle_deg": 30.0})
    doc["supports"] = {"bending": "clamped", "inplane_mount": "prescribed_only",
                       "prescribed": prescribed}
    doc["loads"] = {}
    result = solve_flat_field(doc)
    error = max(abs(result.displacement[5 * 4] - (ex * 1.0 + gxy / 2.0 * 0.5)),
                abs(result.displacement[5 * 4 + 1] - (ey * 0.5 + gxy / 2.0 * 1.0)))
    assert error <= 1e-12
    strain, stress = result.element_strain_stress
    reference_strain = np.array([ex, ey, gxy])
    reference_stress = _field_material(_normalized_material(axis_angle_deg=30.0)).rotated_stiffness \
        @ reference_strain
    assert np.max(np.abs(strain[3] - reference_strain)) <= 1e-10 * np.max(np.abs(reference_strain))
    assert np.max(np.abs(stress[3] - reference_stress)) <= 1e-10 * np.max(np.abs(reference_stress))
    assert result.relative_residual <= MAX_RELATIVE_RESIDUAL


def test_a4_global_rotation_invariance():
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    seed = np.array([1.0, 0.0, 0.0])
    e1 = seed - (seed @ axis) * axis
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    angle = math.radians(37.0)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    rotation = (math.cos(angle) * np.eye(3) + math.sin(angle) * skew
                + (1.0 - math.cos(angle)) * np.outer(axis, axis))
    force = np.array([130.0, -75.0, 210.0])
    prescribed = {str(node): {"u": 0.0, "v": 0.0} for node in (0, 1, 2)}

    def declaration_with(basis, load):
        doc = declaration()
        doc["model"].update(nx=2, ny=2, lx=2.0, ly=1.0, formulation="q4_full",
                            orientation={"origin": [0.0, 0.0, 0.0],
                                         "e1": basis[0].tolist(), "e2": basis[1].tolist()})
        doc["supports"] = {"bending": "clamped", "inplane_mount": "prescribed_only",
                           "prescribed": prescribed}
        doc["loads"] = {"nodal": {"4": {"force": load.tolist()}}}
        return doc

    first = solve_flat_field(declaration_with((e1, e2), force))
    second = solve_flat_field(declaration_with((rotation @ e1, rotation @ e2), rotation @ force))
    basis_first = np.array([e1, e2, axis])
    basis_second = np.array([rotation @ e1, rotation @ e2, rotation @ axis])
    assert np.max(np.abs(basis_second @ (rotation @ force)
                         - basis_first @ force)) <= 1e-10 * np.linalg.norm(force)
    assert np.max(np.abs(basis_second @ basis_second.T - np.eye(3))) <= 1e-12
    assert abs(np.linalg.det(basis_second) - 1.0) <= 1e-12
    assert np.max(np.abs(first.displacement - second.displacement)) <= 1e-12
    field = first.displacement.reshape(-1, 5)[:, :3]
    assert np.max(np.abs((field @ basis_first) @ basis_first.T - field)) <= 1e-12


def test_a5_single_element_has_six_rigid_modes():
    parameters = _parameters(1.0, 1.0, 1, 1, _normalized_material())
    material = _field_material(_normalized_material(axis_angle_deg=math.degrees(0.2)))
    width, height, _, _, membrane, plate, _ = _blocks(parameters, material)
    single = np.zeros((20, 20))
    membrane_dofs = np.array([5 * node + k for node in _element_nodes(1, 1, 0, 0) for k in (0, 1)])
    plate_dofs = np.array([5 * node + k for node in _element_nodes(1, 1, 0, 0) for k in (2, 3, 4)])
    single[np.ix_(membrane_dofs, membrane_dofs)] = membrane
    single[np.ix_(plate_dofs, plate_dofs)] = plate
    eigenvalues = np.linalg.eigvalsh(single)
    largest = float(eigenvalues[-1])
    assert int(np.sum(np.abs(eigenvalues) <= 1e-12 * largest)) == 6
    assert eigenvalues[6] > 1e-12 * largest

    assembled = _composite_stiffness(_parameters(2.0, 1.0, 2, 2, _normalized_material()),
                                     _field_material(_normalized_material(axis_angle_deg=math.degrees(0.2))))
    rigid = np.zeros(assembled.shape[0])
    for node, (x, y) in enumerate(_node_coordinates(2.0, 1.0, 2, 2)):
        rigid[5 * node:5 * node + 5] = [0.7 - 0.3 * y, -0.4 + 0.3 * x,
                                       0.11 - 0.05 * x + 0.02 * y, -0.05, 0.02]
    assert float(np.linalg.norm(assembled @ rigid)
                 / (np.linalg.norm(assembled, 2) * np.linalg.norm(rigid))) <= 1e-12


def test_a6_parasitic_shear_convergence_stays_monotone():
    reference = (1000.0 * 1.0 ** 3 / (3.0 * 210e9 * (THICKNESS * 0.1 ** 3 / 12.0))
                 + 1000.0 * 1.0 / ((5.0 / 6.0) * (210e9 / 2.6) * THICKNESS * 0.1))
    ratios = {}
    for n, m in ((4, 1), (8, 2), (16, 4), (32, 8), (64, 16)):
        prescribed = {str(j * (n + 1)): {"u": 0.0, "v": 0.0} for j in range(m + 1)}
        nodal = {str(j * (n + 1) + n): [0.0, 1000.0 / (m + 1), 0.0] for j in range(m + 1)}
        result = _solve_flat_field(
            _parameters(1.0, 0.1, n, m, _normalized_material("isotropic")),
            {"bending": "clamped", "inplane_mount": "prescribed_only",
             "prescribed": prescribed},
            {"nodal": nodal, "pressure": 0.0})
        tip = result.displacement[5 * ((m // 2) * (n + 1) + n) + 1]
        ratios[f"{n}x{m}"] = tip / reference
        assert result.relative_residual <= MAX_RELATIVE_RESIDUAL
    values = [ratios[key] for key in ("4x1", "8x2", "16x4", "32x8", "64x16")]
    assert all(later >= earlier for earlier, later in zip(values, values[1:]))
    assert ratios["4x1"] <= 0.35
    assert ratios["64x16"] >= 0.98


def test_a8_superposition_and_energy_additivity():
    prescribed = {"0": {"u": 0.0, "v": 0.0}, "1": {"v": 0.0}, "5": {"v": 0.0},
                  "10": {"v": 0.0}, "15": {"v": 0.0}}
    base = declaration()
    base["model"].update(nx=4, ny=4, lx=2.0, ly=1.0, formulation="q4_full",
                         material=_normalized_material())
    base["supports"] = {"bending": "hard_simply_supported",
                        "inplane_mount": "prescribed_only", "prescribed": prescribed}

    def solve(nodal, pressure):
        doc = {**base, "loads": {"nodal": nodal, "pressure": pressure}}
        return solve_flat_field(doc)

    inplane = solve({"15": {"force": [300.0, 120.0, 0.0]}}, 0.0)
    pressure = solve({}, 800.0)
    combined = solve({"15": {"force": [300.0, 120.0, 0.0]}}, 800.0)
    assert np.max(np.abs(combined.displacement - inplane.displacement
                         - pressure.displacement)) <= 1e-12 * np.linalg.norm(combined.displacement)
    assert abs(combined.strain_energy - inplane.strain_energy - pressure.strain_energy) \
        / abs(combined.strain_energy) <= 1e-12


def test_a9_equilibrium_recovery_and_separated_labels():
    prescribed = {}
    for node, (x, _) in enumerate(_node_coordinates(2.0, 1.0, 4, 2)):
        if x == 0.0 or x == 2.0:
            prescribed.setdefault(str(node), {})["u"] = 4.0e-4 * x
    prescribed["0"]["v"] = 0.0
    doc = declaration()
    doc["model"].update(nx=4, ny=2, lx=2.0, ly=1.0, formulation="q4_full",
                        material=_normalized_material(axis_angle_deg=20.0))
    doc["supports"] = {"bending": "clamped", "inplane_mount": "prescribed_only",
                       "prescribed": prescribed}
    doc["loads"] = {}
    result = solve_flat_field(doc)
    left = sum(result.reactions[5 * node] for node in range(15) if node % 5 == 0)
    material = _field_material(_normalized_material(axis_angle_deg=20.0))
    reference = 4.0e-4 / material.compliance[0, 0]
    assert abs(left + reference * THICKNESS) / abs(reference * THICKNESS) <= 1e-10
    assert abs(result.element_strain_stress[1][6][0] - reference) / abs(reference) <= 1e-12
    assert np.max(np.abs(result.element_moments)) == 0.0

    pressure_doc = declaration()
    pressure_doc["model"].update(nx=4, ny=2, lx=2.0, ly=1.0, formulation="q4_full",
                                 material=_normalized_material(axis_angle_deg=20.0))
    pressure_doc["supports"] = {"bending": "hard_simply_supported",
                                "inplane_mount": "minimal", "prescribed": {}}
    pressure_doc["loads"] = {"pressure": 500.0}
    pressure = solve_flat_field(pressure_doc)
    assert np.max(np.abs(pressure.element_membrane_forces)) == 0.0
    assert pressure.element_moments[6][0] < 0.0


def test_a12_symmetry_and_energy():
    parameters = _parameters(2.0, 1.0, 8, 4, _normalized_material())
    material = _field_material(_normalized_material(axis_angle_deg=math.degrees(0.35)))
    stiffness = _composite_stiffness(parameters, material)
    assert float(np.max(np.abs(stiffness - stiffness.T)) / np.linalg.norm(stiffness, "fro")) <= 1e-12
    doc = declaration()
    doc["model"].update(nx=8, ny=4, lx=2.0, ly=1.0, formulation="q4_full",
                        material=_normalized_material(axis_angle_deg=math.degrees(0.35)))
    doc["supports"] = {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                       "prescribed": {}}
    doc["loads"] = {"nodal": {"27": {"force": [250.0, -80.0, 0.0]}}, "pressure": 600.0}
    result = solve_flat_field(doc)
    force = np.zeros(result.mesh.dof_count)
    force[5 * 27:5 * 27 + 2] = [250.0, -80.0]
    pressure_load = np.zeros(result.mesh.dof_count)
    for nodes in result.mesh.elements():
        width, height = 2.0 / 8, 1.0 / 4
        for local, node in enumerate(nodes):
            pressure_load[5 * node + 2] += 600.0 * (width * height / 4.0)
    work = float((force + pressure_load) @ result.displacement / 2.0)
    assert result.strain_energy > 0.0
    assert abs(result.strain_energy - work) / abs(work) <= 1e-10


def test_a13_prescribed_displacement_reactions_and_energy():
    material = _field_material(_normalized_material())
    ex = 3.0e-4
    ey = material.compliance[0, 1] / material.compliance[0, 0] * ex
    prescribed = {str(node): {"u": float(ex * x), "v": float(ey * y)}
                  for node, (x, y) in enumerate(_node_coordinates(2.0, 1.0, 3, 3))
                  if node % 4 in (0, 3) or node // 4 in (0, 3)}
    doc = declaration()
    doc["model"].update(nx=3, ny=3, lx=2.0, ly=1.0, formulation="q4_full",
                        material=_normalized_material())
    doc["supports"] = {"bending": "clamped", "inplane_mount": "prescribed_only",
                       "prescribed": prescribed}
    doc["loads"] = {}
    result = solve_flat_field(doc)
    right = sum(result.reactions[5 * node] for node in range(16) if node % 4 == 3)
    reference = ex / material.compliance[0, 0]
    assert abs(right - reference * THICKNESS * 1.0) / abs(reference * THICKNESS) <= 1e-10
    energy_reference = 0.5 * reference * ex * THICKNESS * 2.0 * 1.0
    assert abs(result.strain_energy - energy_reference) / abs(energy_reference) <= 1e-10


def test_prescribed_only_without_inplane_support_is_rejected_as_unstable():
    doc = declaration()
    doc["model"].update(nx=4, ny=4, lx=2.0, ly=1.0, formulation="q4_full",
                        material=_normalized_material())
    doc["supports"] = {"bending": "hard_simply_supported",
                       "inplane_mount": "prescribed_only", "prescribed": {}}
    doc["loads"] = {"pressure": 500.0}
    with pytest.raises(StructureSolveError) as error:
        solve_flat_field(doc)
    assert error.value.code == "unstable_or_ill_conditioned"


def test_result_contract_and_hash_agreement():
    doc = declaration()
    doc["model"]["material"]["axis_angle_deg"] = 0.0
    result = solve_flat_field(doc)
    assert result.verification_status == "solved_unverified"
    assert result.mesh.dof_count == 5 * 9 * 5
    assert len(result.dof_labels) == result.mesh.dof_count
    assert result.dof_labels[0] == "node0/u"
    assert set(result.versions) == {"anf", "python", "numpy"}
    assert result.input_hash == canonical_flat_field_input_hash(doc)
    spec = validate_flat_field_model(doc)
    assert _normalized_hash(spec.model, spec.supports, spec.loads) == result.input_hash
    assert result.element_membrane_forces.shape == (result.mesh.element_count, 3)
    assert result.element_moments.shape == (result.mesh.element_count, 3)
    assert result.element_centres.shape == (result.mesh.element_count, 2)
    assert np.allclose(result.element_stress_material_axes,
                       result.element_strain_stress[1], rtol=1e-12, atol=1e-6)
    assert result.backward_error <= 1e-12
    assert result.relative_residual <= MAX_RELATIVE_RESIDUAL


def test_scaled_residual_matches_the_planar_structure_helper():
    rng = np.random.default_rng(20261206)
    matrix = rng.standard_normal((12, 12))
    matrix = matrix @ matrix.T + 12.0 * np.eye(12)
    displacement = rng.standard_normal(12)
    rhs = rng.standard_normal(12)
    rotational = np.isin(np.arange(12) % 5, (3, 4))
    assert _scaled_residual(matrix, displacement, rhs, rotational, 2.0) == pytest.approx(
        _structure_residual(matrix, displacement, rhs, rotational, 2.0), rel=1e-12, abs=0.0)


def test_flat_field_example_runs():
    script = ROOT / "examples" / "flat-field" / "flat_field.py"
    if not script.exists():
        pytest.skip("examples ship in the sdist only")
    runpy.run_path(str(script), run_name="__main__")


def test_dense_and_sparse_paths_agree():
    scipy = pytest.importorskip("scipy.sparse")
    from anf.backends.scipy import SparseSolve

    doc = declaration()
    doc["model"].update(nx=8, ny=4, lx=2.0, ly=1.0, formulation="q4_full",
                        material=_normalized_material(axis_angle_deg=20.0))
    doc["supports"] = {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                       "prescribed": {}}
    doc["loads"] = {"nodal": {"27": {"force": [250.0, -80.0, 0.0]}}, "pressure": 600.0}
    dense = solve_flat_field(doc)
    sparse = solve_flat_field(doc, sparse=SparseSolve())
    assert np.max(np.abs(dense.displacement - sparse.displacement)) <= 1e-12
    assert sparse.relative_residual <= MAX_RELATIVE_RESIDUAL
    assert sparse.backward_error <= 1e-12
    assert abs(dense.strain_energy - sparse.strain_energy) <= 1e-12 * abs(dense.strain_energy)


# --------------------------------------------------------------------------- #
# PR D: plate parity, degeneration against the public solver, MITC4 and scale
# --------------------------------------------------------------------------- #


def test_generalized_plate_element_matches_the_public_plate_element():
    from anf.plate import Plate, plate_element

    for formulation in ("q4_full", "mitc4_rectangle"):
        model = Plate(lx=1.0, ly=1.0, thickness=THICKNESS, young_modulus=210e9,
                      poisson_ratio=0.3, nx=8, ny=8, support="hard_simply_supported",
                      formulation=formulation)
        public, public_load = plate_element(model, 1.0 / 8, 1.0 / 8)
        isotropic = PlaneStressMaterial.isotropic(210e9, 0.3)
        bending = THICKNESS ** 3 / 12.0 * isotropic.rotated_stiffness
        shear = model.shear_factor * isotropic.transverse_shear_modulus * THICKNESS
        mine, my_load = plate_q4_general(1.0 / 8, 1.0 / 8, bending, shear, formulation)
        # The generalized Db and shear coefficient agree with the public
        # isotropic expressions to one ulp, not bitwise (design record 3.2).
        assert np.max(np.abs(mine - public)) <= 1e-14 * np.max(np.abs(public))
        assert np.array_equal(my_load, public_load)


def test_a7_degeneration_against_the_public_solver():
    from anf.plate import Plate, solve_plate

    pressure = 1000.0
    for formulation in ("q4_full", "mitc4_rectangle"):
        model = Plate(lx=1.0, ly=1.0, thickness=THICKNESS, young_modulus=210e9,
                      poisson_ratio=0.3, nx=8, ny=8, support="hard_simply_supported",
                      formulation=formulation)
        reference = solve_plate(model, pressure=pressure)
        doc = declaration()
        doc["model"].update(lx=1.0, ly=1.0, nx=8, ny=8, formulation=formulation,
                            material={"kind": "isotropic", "young_modulus": 210e9, "poisson_ratio": 0.3})
        doc["supports"] = {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                           "prescribed": {}}
        doc["loads"] = {"pressure": pressure}
        result = solve_flat_field(doc)
        centre = 4 * 9 + 4
        assert abs(result.displacement[5 * centre + 2] - reference.deflection[4, 4]) \
            / abs(reference.deflection[4, 4]) <= 1e-10
        assert abs(result.strain_energy - reference.strain_energy) \
            / abs(reference.strain_energy) <= 1e-10
        reactions = result.reactions.reshape(-1, 5)[:, 2].sum()
        assert abs(reactions + pressure) <= 1e-9 * pressure
        assert result.relative_residual <= MAX_RELATIVE_RESIDUAL
        assert np.max(np.abs(result.element_membrane_forces)) == 0.0


@pytest.mark.parametrize("formulation", ["q4_full", "mitc4_rectangle"])
def test_a5_zero_modes_for_both_formulations(formulation):
    parameters = _parameters(1.0, 1.0, 1, 1, _normalized_material(), formulation=formulation)
    material = _field_material(_normalized_material(axis_angle_deg=math.degrees(0.2)))
    _, _, _, _, membrane, plate, _ = _blocks(parameters, material)
    single = np.zeros((20, 20))
    nodes = _element_nodes(1, 1, 0, 0)
    membrane_dofs = np.array([5 * node + k for node in nodes for k in (0, 1)])
    plate_dofs = np.array([5 * node + k for node in nodes for k in (2, 3, 4)])
    single[np.ix_(membrane_dofs, membrane_dofs)] = membrane
    single[np.ix_(plate_dofs, plate_dofs)] = plate
    eigenvalues = np.linalg.eigvalsh(single)
    largest = float(eigenvalues[-1])
    assert int(np.sum(np.abs(eigenvalues) <= 1e-12 * largest)) == 6
    assert eigenvalues[6] > 1e-12 * largest


def test_a11_max_size_dense_and_sparse():
    pytest.importorskip("scipy.sparse")
    from anf.backends.scipy import SparseSolve

    prescribed = {str(j * 20): {"u": 0.0, "v": 0.0} for j in range(18)}
    nodal = {str(j * 20 + 19): {"force": [120.0, -45.0, 0.0]}
             for j in (17 // 3, 2 * 17 // 3, 17)}
    doc = declaration()
    doc["model"].update(lx=2.0, ly=1.0, nx=19, ny=17, formulation="q4_full",
                        material={"kind": "isotropic", "young_modulus": 210e9, "poisson_ratio": 0.3})
    doc["supports"] = {"bending": "hard_simply_supported",
                       "inplane_mount": "prescribed_only", "prescribed": prescribed}
    doc["loads"] = {"nodal": nodal, "pressure": 1000.0}
    dense = solve_flat_field(doc)
    sparse = solve_flat_field(doc, sparse=SparseSolve())
    assert dense.mesh.dof_count == 1800
    assert dense.relative_residual <= MAX_RELATIVE_RESIDUAL
    assert dense.backward_error <= 1e-12
    assert sparse.relative_residual <= MAX_RELATIVE_RESIDUAL
    assert np.max(np.abs(dense.displacement - sparse.displacement)) <= 1e-12
    assert math.isfinite(sparse.scaled_residual) and sparse.scaled_residual <= 1e-8
