"""ANF-017 PR B: Hex8 element mathematics and schema 1.11 validation.

The anchors follow the accepted design record with the thresholds frozen in
its section 10: h0 shape-function identities, the distorted-element strain
and centre-stress components of the h2 patch, and the h3a geometry, material
and strain-guard rejection battery. The input negative battery mirrors the
design probe's 35 frozen cases; where the product's rule families report a
more precise category than the probe mirror, the test asserts the product
code and notes the difference inline.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from anf.elements.hex8 import (
    ElementGeometryError,
    Hex8Full,
    MaterialRangeError,
    hex8_shape,
    hex8_stiffness,
    hex8_strain,
    isotropic_d,
)
from anf.model import (
    ModelValidationError,
    canonical_solid_input_hash,
    validate_solid_model,
)

ROOT = Path(__file__).resolve().parents[1]

GAUSS = np.polynomial.legendre.leggauss(2)[0]
MMS_FROZEN_HASH = "4637333687e70f694c691639f05ed2f447ca5c3a6e04c028906af2bd98a92a47"

# Independent corner table: bottom face counter-clockwise seen from +z, then
# the top face with the same (xi, eta) signs (node 5 above node 1).
CORNERS = np.array([
    [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0],
])


def _boundary_prescribed(lx, ly, lz, nx, ny, nz, value):
    """Dirichlet values on every boundary node, keyed 1-based like the schema."""
    prescribed = {}
    width, plane = nx + 1, (nx + 1) * (ny + 1)
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                if i in (0, nx) or j in (0, ny) or k in (0, nz):
                    x = i * lx / nx
                    prescribed[str(i + j * width + k * plane + 1)] = {
                        "ux": value(x), "uy": 0.0, "uz": 0.0}
    return prescribed


def _mms_doc(n=5, c=1e-3, young=210e9, poisson=0.3):
    """Quadratic manufactured solution u = c x^2, v = w = 0 on the unit cube."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    bx = -2.0 * c * (lame + 2.0 * shear)
    return {
        "schema_version": "1.11",
        "problem_type": "solid_block",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": n, "ny": n, "nz": n,
                  "material": {"kind": "isotropic", "young_modulus": young,
                               "poisson_ratio": poisson}},
        "supports": {"faces": [],
                     "prescribed": _boundary_prescribed(
                         1.0, 1.0, 1.0, n, n, n, lambda x: c * x ** 2)},
        "loads": {"nodal": {}, "pressure": [], "body": [bx, 0.0, 0.0]},
        "analysis": {"type": "static"},
    }


def test_h0_shape_function_identities():
    rng = np.random.default_rng(20261207)
    unity_err = delta_err = deriv_sum_err = 0.0
    for _ in range(200):
        point = rng.uniform(-1, 1, 3)
        values, derivs = hex8_shape(*point)
        unity_err = max(unity_err, abs(values.sum() - 1.0))
        deriv_sum_err = max(deriv_sum_err, float(np.abs(derivs.sum(axis=0)).max()))
    corner_keys = [tuple(corner) for corner in CORNERS]
    for corner in CORNERS:
        values, _ = hex8_shape(*corner)
        expected = np.zeros(8)
        expected[corner_keys.index(tuple(corner))] = 1.0
        delta_err = max(delta_err, float(np.abs(values - expected).max()))
    fd_err = 0.0
    step = 1e-6
    for point in ((0.3, -0.2, 0.5), (-0.7, 0.1, -0.4)):
        _, derivs = hex8_shape(*point)
        for axis in range(3):
            plus = list(point)
            minus = list(point)
            plus[axis] += step
            minus[axis] -= step
            fd = (hex8_shape(*plus)[0] - hex8_shape(*minus)[0]) / (2 * step)
            fd_err = max(fd_err, float(np.abs(fd - derivs[:, axis]).max()))
    assert unity_err <= 1e-15          # frozen: 2.2e-16
    assert delta_err == 0.0            # frozen: exact Kronecker delta
    assert deriv_sum_err <= 1e-15      # frozen: 1.1e-16
    assert fd_err <= 1e-9              # frozen: 3.8e-11


def test_h2_distorted_patch_strain_and_centre_stress():
    d = isotropic_d(210e9, 0.3)
    twisted = np.array([
        [0.0, 0.0, 0.0], [0.4, 0.02, 0.0], [0.38, 0.3, 0.05], [-0.01, 0.28, 0.02],
        [0.03, 0.0, 0.2], [0.41, 0.03, 0.18], [0.4, 0.29, 0.24], [0.0, 0.3, 0.19]])
    grad = np.array([[1.2e-3, -0.4e-3, 0.2e-3],
                     [0.5e-3, 0.9e-3, -0.1e-3],
                     [-0.3e-3, 0.1e-3, 0.7e-3]])
    strain_exact = np.array([grad[0, 0], grad[1, 1], grad[2, 2],
                             grad[0, 1] + grad[1, 0],
                             grad[1, 2] + grad[2, 1],
                             grad[0, 2] + grad[2, 0]])
    displacement = np.zeros(24)
    for node in range(8):
        displacement[3 * node:3 * node + 3] = twisted[node] @ grad
    errors = []
    for xi in GAUSS:
        for eta in GAUSS:
            for zeta in GAUSS:
                strain = hex8_strain(twisted, displacement, xi, eta, zeta)
                errors.append(float(np.abs(strain - strain_exact).max()))
    stress_exact = d @ strain_exact
    stress_err = float(np.abs(
        d @ hex8_strain(twisted, displacement, 0.0, 0.0, 0.0) - stress_exact).max())
    assert max(errors) <= 1e-15        # frozen: 4.3e-19
    assert stress_err <= 1e-6          # frozen: 6.0e-8 Pa


def test_h2_hex8_full_class_delegates_identically():
    twisted = np.array([
        [0.0, 0.0, 0.0], [0.4, 0.02, 0.0], [0.38, 0.3, 0.05], [-0.01, 0.28, 0.02],
        [0.03, 0.0, 0.2], [0.41, 0.03, 0.18], [0.4, 0.29, 0.24], [0.0, 0.3, 0.19]])
    element = Hex8Full(twisted, 210e9, 0.3)
    np.testing.assert_array_equal(element.stiffness(),
                                  hex8_stiffness(twisted, isotropic_d(210e9, 0.3)))
    displacement = np.zeros(24)
    np.testing.assert_array_equal(element.strain(displacement),
                                  hex8_strain(twisted, displacement, 0.0, 0.0, 0.0))


def _cube():
    return np.array([
        [0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.4, 0.4, 0.0], [0.0, 0.4, 0.0],
        [0.0, 0.0, 0.4], [0.4, 0.0, 0.4], [0.4, 0.4, 0.4], [0.0, 0.4, 0.4]])


@pytest.mark.parametrize("name, marker", [
    ("inverted", "jacobian determinant"),
    ("collapsed", "nodes 1 and 5 coincide"),
    ("collapsed_shifted", "jacobian determinant"),
    ("wedge_duplicate", "nodes 6 and 7 coincide"),
    ("non_finite", "must all be finite"),
    ("wrong_count", r"shape \(8, 3\)"),
])
def test_h3a_geometry_battery(name, marker):
    cube = _cube()
    if name == "inverted":
        cube[[1, 3]] = cube[[3, 1]]                # swapped bottom nodes, detJ < 0
    elif name == "collapsed":
        cube[:, 2] = 0.0                            # coplanar via coincidence
    elif name == "collapsed_shifted":
        cube[4:, 2] = 0.0                           # coplanar, all nodes distinct
        cube[4:, 0] += 0.05
    elif name == "wedge_duplicate":
        cube[6] = cube[5]
    elif name == "non_finite":
        cube[4, 1] = float("nan")
    else:
        cube = cube[:7]
    with pytest.raises(ElementGeometryError, match=marker):
        hex8_stiffness(cube, isotropic_d(210e9, 0.3))


@pytest.mark.parametrize("young, poisson, marker", [
    (210e9, 0.5, "must satisfy -1 < nu < 0.5"),
    (210e9, -1.0, "must satisfy -1 < nu < 0.5"),
    (-1.0, 0.3, "must be positive"),
])
def test_h3a_material_battery(young, poisson, marker):
    with pytest.raises(MaterialRangeError, match=marker):
        isotropic_d(young, poisson)


def test_h3a_strain_length_guard():
    with pytest.raises(ValueError, match="24 local DOFs"):
        hex8_strain(_cube(), np.zeros(23), 0.0, 0.0, 0.0)


def _battery_cases():
    """The 35 frozen input negatives; product codes, mirror notes inline."""
    good = _mms_doc(4)
    cases = []

    def add(expected, mutate):
        doc = copy.deepcopy(good)
        mutate(doc)
        cases.append((expected, doc))

    add("unsupported_schema", lambda d: d.update(schema_version="1.10"))
    add("unsupported_problem", lambda d: d.update(problem_type="flat_plate_field"))
    add("unsupported_analysis", lambda d: d["analysis"].update(type="modal"))
    add("unsupported_unit",
        lambda d: d.update(units={"length": "mm", "force": "N", "stress": "Pa"}))
    add("unknown_field",
        lambda d: d["model"].update(orientation={"origin": [0.0, 0.0, 0.0]}))
    add("missing_field", lambda d: d.pop("supports"))
    add("invalid_value", lambda d: d["model"].update(lx=-1.0))
    add("invalid_value", lambda d: d["model"].update(nx=0))
    add("invalid_value", lambda d: d["model"]["material"].update(poisson_ratio=0.5))
    add("invalid_value", lambda d: d["model"]["material"].update(poisson_ratio=-1.0))
    add("invalid_value", lambda d: d["model"]["material"].update(young_modulus=-5.0))
    add("unsupported_material",
        lambda d: d["model"]["material"].update(kind="orthotropic"))
    add("invalid_value",
        lambda d: d["supports"].update(faces=[{"face": "top", "components": ["ux"]}]))
    add("invalid_value",
        lambda d: d["supports"].update(faces=[{"face": "x_min", "components": []}]))
    add("unsupported_constraint",
        lambda d: d["supports"].update(faces=[{"face": "x_min", "components": ["vx"]}]))
    add("invalid_value", lambda d: d["supports"].update(faces=[
        {"face": "x_min", "components": ["ux"]},
        {"face": "x_min", "components": ["uy"]}]))
    # node 1 sits on every face via the all-boundary prescribed MMS: overlap
    add("invalid_value",
        lambda d: d["supports"].update(faces=[{"face": "x_min", "components": ["ux"]}]))
    add("invalid_value", lambda d: d["supports"].update(prescribed={"01": {"ux": 0.0}}))
    add("invalid_value",
        lambda d: d["loads"].update(nodal={"999": {"force": [1.0, 0.0, 0.0]}}))
    add("invalid_value", lambda d: d["loads"].update(nodal={"5": [1.0, 0.0, 0.0]}))
    # probe mirror froze invalid_value; the product _number family reports the
    # non-numeric value as invalid_type (schema 1.8 precedent)
    add("invalid_type",
        lambda d: d["loads"].update(pressure=[{"face": "z_max", "value": "high"}]))
    add("invalid_value", lambda d: d["loads"].update(pressure=[
        {"face": "z_max", "value": 1.0}, {"face": "z_max", "value": 2.0}]))
    add("invalid_value", lambda d: d["loads"].update(body=[0.0, 0.0]))
    add("size_limit", lambda d: d["model"].update(nx=12, ny=12, nz=5))
    add("unknown_field", lambda d: d["loads"].update(temperature=20.0))
    add("invalid_type", lambda d: d["model"].update(nx=2.5))
    add("invalid_value", lambda d: d["model"].update(nx=100))
    add("missing_field", lambda d: d["model"].pop("ly"))
    # probe mirror froze invalid_value; absent required fields report the
    # product's precise missing_field category through _fields
    add("missing_field", lambda d: d["loads"].update(pressure=[{"face": "z_max"}]))
    add("invalid_type", lambda d: d["model"].update(nx=True))
    add("invalid_value",
        lambda d: d["loads"].update(nodal={"5.0": {"force": [1.0, 0.0, 0.0]}}))
    add("invalid_value",
        lambda d: d["loads"].update(nodal={"٥": {"force": [1.0, 0.0, 0.0]}}))
    add("invalid_type", lambda d: d["supports"].update(faces={"face": "x_min"}))
    add("invalid_value", lambda d: d["supports"].update(
        faces=[{"face": "x_min", "components": ["ux", "ux"]}]))

    def nan_prescribed(d):
        first_boundary = next(iter(d["supports"]["prescribed"]))
        d["supports"]["prescribed"][first_boundary] = {"ux": float("nan")}
    add("invalid_value", nan_prescribed)
    return cases


@pytest.mark.parametrize("expected, doc",
                         _battery_cases(),
                         ids=[f"case_{index:02d}" for index in range(35)])
def test_negative_battery(expected, doc):
    with pytest.raises(ModelValidationError) as raised:
        validate_solid_model(doc)
    assert raised.value.code == expected


def test_validate_solid_model_accepts_expressible_positive():
    spec = validate_solid_model(_mms_doc())
    assert spec.schema_version == "1.11"
    assert spec.problem_type == "solid_block"
    assert spec.analysis_type == "static"
    # normalized prescribed keys are zero-based (canonical projection shape):
    # every boundary node of the n=5 cube, 216 total minus the 64 interior
    normalized = spec.to_dict()
    assert set(normalized["supports"]["prescribed"]) == {
        str(node) for node in range(216)
        if node in _boundary_indices(5, 5, 5)}


def _boundary_indices(nx, ny, nz):
    """Zero-based ids of the nodes on any block face."""
    width, plane = nx + 1, (nx + 1) * (ny + 1)
    boundary = set()
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                if i in (0, nx) or j in (0, ny) or k in (0, nz):
                    boundary.add(i + j * width + k * plane)
    return boundary


def test_canonical_solid_input_hash_matches_frozen_projection():
    # frozen design vector: mms_input_hash of the n=5 positive case
    assert canonical_solid_input_hash(_mms_doc()) == MMS_FROZEN_HASH


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.11.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github" / "workflows" / "release-files.json"
    if not (schema_path.exists() and manifest_path.exists()
            and inventory_path.exists()):
        pytest.skip("schemas and packaging inventory ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.11"
    assert schema["properties"]["problem_type"]["const"] == "solid_block"
    assert set(schema["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads",
        "analysis"}
    assert "include schemas/model-v1.11.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.11.json" in inventory["source_distribution"]
    assert "tests/test_hex8.py" in inventory["source_distribution"]
    assert "anf/elements/hex8.py" in inventory["package"]
