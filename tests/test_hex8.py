"""ANF-017 PR B + PR C: Hex8 element, schema 1.11 validation and the solid solve.

The anchors follow the accepted design record with the thresholds frozen in
its section 10: h0 shape-function identities, the distorted-element strain
and centre-stress components of the h2 patch, and the h3a geometry, material
and strain-guard rejection battery. The input negative battery mirrors the
design probe's 35 frozen cases; where the product's rule families report a
more precise category than the probe mirror, the test asserts the product
code and notes the difference inline. The PR C solve anchors (h1 rigid modes
and conservation, h1d energy and equilibrium, h2 block displacement, h2a
uniaxial closed forms, h2b quadratic exactness and trigonometric convergence,
h4 scale, h5 sparse parity, h6 axis permutation, h7 degenerate and h8 failure
codes) rebuild the applied loads and the stiffness in the test from the
declaration, so the solver's own assembly is never the extraction path.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf.elements.hex8 import (
    ElementGeometryError,
    Hex8Full,
    MaterialRangeError,
    hex8_body_load,
    hex8_face_load,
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
from anf.solid import (
    SolidBox,
    _element_dofs,
    _solve_solid,
    recover_solid_field,
    solve_solid,
)
from anf.structures import StructureSolveError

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
    assert "docs/hex8.md" in inventory["source_distribution"]
    assert "examples/solids/pressure_body_block.py" in inventory["source_distribution"]
    for entry in ("anf/elements/hex8.py", "anf/solid.py"):
        assert entry in inventory["package"]


# ---------------------------------------------------------------------------
# PR C: solve-level anchors (schema 1.11 solid block solve)
# ---------------------------------------------------------------------------

def _schema_doc(model, supports, loads):
    return {
        "schema_version": "1.11",
        "problem_type": "solid_block",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": model, "supports": supports, "loads": loads,
        "analysis": {"type": "static"},
    }


def _solid_material(young=210e9, poisson=0.3):
    return {"kind": "isotropic", "young_modulus": young, "poisson_ratio": poisson}


def _uniaxial_doc(nx=4, ny=3, nz=2, eps=1e-4, young=210e9, poisson=0.3):
    """Linear exact patch: u = eps*x prescribed on every boundary node."""
    lx, ly, lz = 0.6, 0.4, 0.2
    prescribed = _boundary_prescribed(lx, ly, lz, nx, ny, nz, lambda x: eps * x)
    return _schema_doc(
        {"lx": lx, "ly": ly, "lz": lz, "nx": nx, "ny": ny, "nz": nz,
         "material": _solid_material(young, poisson)},
        {"faces": [], "prescribed": prescribed},
        {"nodal": {}, "pressure": [], "body": [0.0, 0.0, 0.0]})


def _cantilever_doc(nx=10, nz=2, young=210e9, poisson=0.3, tip=1000.0):
    """Slender cantilever, L/h = 10, tip load spread over the x_max face."""
    lx, ly, lz = 1.0, 0.1, 0.1
    box = SolidBox(lx, ly, lz, nx, nz, nz)
    tip_nodes = box.face_nodes("x_max")
    per_node = tip / len(tip_nodes)
    nodal = {str(node + 1): {"force": [0.0, 0.0, -per_node]}
             for node in tip_nodes}
    return _schema_doc(
        {"lx": lx, "ly": ly, "lz": lz, "nx": nx, "ny": nz, "nz": nz,
         "material": _solid_material(young, poisson)},
        {"faces": [{"face": "x_min", "components": ["ux", "uy", "uz"]}],
         "prescribed": {}},
        {"nodal": nodal, "pressure": [], "body": [0.0, 0.0, 0.0]})


def _normalized(doc):
    """Project a schema document to the normalized solver input (0-based ids)."""
    prescribed = {str(int(key) - 1): dict(row)
                  for key, row in doc["supports"]["prescribed"].items()}
    nodal = {str(int(key) - 1): dict(row)
             for key, row in doc["loads"]["nodal"].items()}
    return {
        "model": dict(doc["model"]),
        "supports": {"faces": doc["supports"]["faces"], "prescribed": prescribed},
        "loads": {"nodal": nodal, "pressure": doc["loads"]["pressure"],
                  "body": doc["loads"]["body"]},
    }


def _box_stiffness(box, young=210e9, poisson=0.3):
    """Independent dense assembly of the block stiffness."""
    d = isotropic_d(young, poisson)
    coordinates = box.coordinates()
    stiffness = np.zeros((box.dof_count, box.dof_count))
    for nodes in box.elements():
        dofs = _element_dofs(nodes)
        stiffness[np.ix_(dofs, dofs)] += hex8_stiffness(coordinates[nodes], d)
    return stiffness


def _applied_force(normalized, box):
    """Applied load vector rebuilt from the declaration, not the solver."""
    coordinates = box.coordinates()
    cells = box.elements()
    force = np.zeros(box.dof_count)
    for entry in normalized["loads"]["pressure"]:
        for index in box.face_elements(entry["face"]):
            dofs = _element_dofs(cells[index])
            force[dofs] += hex8_face_load(coordinates[cells[index]],
                                          entry["face"], entry["value"])
    body = normalized["loads"]["body"]
    if body:
        body = np.asarray(body, dtype=float)
        for nodes in cells:
            force[_element_dofs(nodes)] += hex8_body_load(coordinates[nodes], body)
    for key, entry in normalized["loads"]["nodal"].items():
        node = int(key)
        force[3 * node:3 * node + 3] += np.asarray(entry["force"], dtype=float)
    return force


def _equilibrium_rel(result, applied):
    """Global force equilibrium |sum(f + r)| / |sum(f)| from an independent f."""
    equilibrium = np.abs((result.reactions.reshape(-1, 3)
                          + applied.reshape(-1, 3)).sum(axis=0))
    applied_abs = np.abs(applied.reshape(-1, 3)).sum(axis=0)
    return float(np.linalg.norm(equilibrium) / np.linalg.norm(applied_abs))


def _work_equilibrium(result, applied):
    """Clapeyron residual and global force equilibrium from an independent f."""
    displacement = result.displacement
    work = float(displacement @ (applied + result.reactions))
    return {
        # u.(f + r) against 2U with f + r = K u: zero to solve accuracy. A
        # metric that halves either side first carries a structural 0.5 offset.
        "work_vs_2u": abs(work - 2.0 * result.strain_energy)
                      / (2.0 * result.strain_energy),
        "equilibrium_rel": _equilibrium_rel(result, applied),
    }


def _element_gauss_and_corner_stress(result):
    """Per-element Gauss-point and corner stresses evaluated inline."""
    d = isotropic_d(result.material["young_modulus"],
                    result.material["poisson_ratio"])
    coordinates = result.mesh.coordinates()
    gauss, corner = [], []
    for nodes in result.elements:
        local = result.displacement[_element_dofs(nodes)]
        element_coordinates = coordinates[nodes]
        for xi in GAUSS:
            for eta in GAUSS:
                for zeta in GAUSS:
                    gauss.append(d @ hex8_strain(element_coordinates, local,
                                                 xi, eta, zeta))
        for natural in CORNERS:
            corner.append(d @ hex8_strain(element_coordinates, local, *natural))
    return np.array(gauss), np.array(corner)


def _trig_normalized(n, amplitude=1e-4, young=210e9, poisson=0.3):
    """Manufactured u = A sin(px) sin(py) sin(pz), v = w = 0 on the unit cube.

    All six faces are fixed (the exact solution vanishes on the boundary).
    The full equilibrium body force has three components: with
    S = sin(px) sin(py) sin(pz),

        b_x = +(lambda + 4 mu) A pi^2 S
        b_y = -(lambda + mu) A pi^2 cos(px) cos(py) sin(pz)
        b_z = -(lambda + mu) A pi^2 cos(px) sin(py) cos(pz)

    (v = w = 0 does not satisfy the transverse equilibrium rows for free;
    omitting b_y/b_z solves a different BVP). The force is integrated into
    consistent nodal loads with the element quadrature. It is not
    schema-expressible, so this family runs through the internal entry.
    """
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2.0 * (1.0 + poisson))
    factor = (lame + 4.0 * shear) * amplitude * math.pi ** 2
    transverse = (lame + shear) * amplitude * math.pi ** 2
    box = SolidBox(1.0, 1.0, 1.0, n, n, n)
    coordinates = box.coordinates()
    nodal = {}
    for nodes in box.elements():
        element_coordinates = coordinates[nodes]
        accumulated = np.zeros((8, 3))
        for xi in GAUSS:
            for eta in GAUSS:
                for zeta in GAUSS:
                    values, natural = hex8_shape(xi, eta, zeta)
                    jacobian = element_coordinates.T @ natural
                    determinant = float(np.linalg.det(jacobian))
                    point = values @ element_coordinates
                    px, py, pz = (math.pi * value for value in point)
                    force = np.array([
                        factor * math.sin(px) * math.sin(py) * math.sin(pz),
                        -transverse * math.cos(px) * math.cos(py) * math.sin(pz),
                        -transverse * math.cos(px) * math.sin(py) * math.cos(pz),
                    ])
                    accumulated += (determinant * values)[:, None] * force
        for node, load in zip(nodes, accumulated):
            entry = nodal.setdefault(str(int(node)), {"force": [0.0, 0.0, 0.0]})
            entry["force"] = [entry["force"][k] + float(load[k]) for k in range(3)]
    faces = [{"face": face, "components": ["ux", "uy", "uz"]}
             for face in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")]
    return {
        "model": {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": n, "ny": n, "nz": n,
                  "material": _solid_material(young, poisson)},
        "supports": {"faces": faces, "prescribed": {}},
        "loads": {"nodal": nodal, "pressure": [], "body": [0.0, 0.0, 0.0]},
    }


def _trig_exact(amplitude, positions, young, poisson):
    """Analytic solution/stress of the trig MMS at Cartesian positions."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2 * (1 + poisson))
    sx = np.sin(np.pi * positions[:, 0])
    sy = np.sin(np.pi * positions[:, 1])
    sz = np.sin(np.pi * positions[:, 2])
    cx = np.cos(np.pi * positions[:, 0])
    cy = np.cos(np.pi * positions[:, 1])
    cz = np.cos(np.pi * positions[:, 2])
    displacement = amplitude * sx * sy * sz
    eps_x = amplitude * math.pi * cx * sy * sz
    gamma_xy = amplitude * math.pi * sx * cy * sz
    gamma_xz = amplitude * math.pi * sx * sy * cz
    stress = np.zeros((positions.shape[0], 6))
    stress[:, 0] = (lame + 2 * shear) * eps_x
    stress[:, 1] = lame * eps_x
    stress[:, 2] = lame * eps_x
    stress[:, 3] = shear * gamma_xy
    stress[:, 5] = shear * gamma_xz
    return displacement, stress


def _trig_fd_equilibrium(amplitude=1e-4, young=210e9, poisson=0.3):
    """Row-by-row central-difference check of the analytic trig field."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = young / (2 * (1 + poisson))
    step = 1e-6

    def sigma(x, y, z):
        px, py, pz = math.pi * x, math.pi * y, math.pi * z
        eps_x = amplitude * math.pi * math.cos(px) * math.sin(py) * math.sin(pz)
        gamma_xy = amplitude * math.pi * math.sin(px) * math.cos(py) * math.sin(pz)
        gamma_xz = amplitude * math.pi * math.sin(px) * math.sin(py) * math.cos(pz)
        return ((lame + 2 * shear) * eps_x, lame * eps_x, lame * eps_x,
                shear * gamma_xy, shear * gamma_xz)

    def derivative(function, point, axis):
        plus, minus = list(point), list(point)
        plus[axis] += step
        minus[axis] -= step
        return (function(*plus) - function(*minus)) / (2 * step)

    worst = 0.0
    for point in ((0.3, 0.35, 0.4), (0.55, 0.25, 0.65), (0.7, 0.6, 0.3)):
        x, y, z = point
        bx = (lame + 4 * shear) * amplitude * math.pi ** 2 \
            * math.sin(math.pi * x) * math.sin(math.pi * y) * math.sin(math.pi * z)
        by = -(lame + shear) * amplitude * math.pi ** 2 \
            * math.cos(math.pi * x) * math.cos(math.pi * y) * math.sin(math.pi * z)
        bz = -(lame + shear) * amplitude * math.pi ** 2 \
            * math.cos(math.pi * x) * math.sin(math.pi * y) * math.cos(math.pi * z)
        rows = (
            derivative(lambda a, b, c: sigma(a, b, c)[0], point, 0)
            + derivative(lambda a, b, c: sigma(a, b, c)[3], point, 1)
            + derivative(lambda a, b, c: sigma(a, b, c)[4], point, 2) + bx,
            derivative(lambda a, b, c: sigma(a, b, c)[3], point, 0)
            + derivative(lambda a, b, c: sigma(a, b, c)[1], point, 1) + by,
            derivative(lambda a, b, c: sigma(a, b, c)[4], point, 0)
            + derivative(lambda a, b, c: sigma(a, b, c)[2], point, 2) + bz,
        )
        scale = max(abs(bx), abs(by), abs(bz))
        worst = max(worst, max(abs(row) for row in rows) / scale)
    return worst


def _zero_mode_count(matrix):
    diagonal = np.diag(matrix)
    scales = 1 / np.sqrt(diagonal)
    symmetric = (scales[:, None] * matrix) * scales
    eigenvalues = np.linalg.eigvalsh(symmetric)
    limit = 64 * np.finfo(float).eps * matrix.shape[0] * eigenvalues[-1]
    zero = int(np.sum(eigenvalues <= limit))
    first = eigenvalues[zero] if zero < len(eigenvalues) else math.inf
    return zero, float(first / eigenvalues[-1])


def test_h1_rigid_modes():
    coordinates = np.array([
        [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 0.25, 0.0], [0.0, 0.25, 0.0],
        [0.0, 0.0, 0.12], [0.3, 0.0, 0.12], [0.3, 0.25, 0.12], [0.0, 0.25, 0.12]])
    element = hex8_stiffness(coordinates, isotropic_d(210e9, 0.3))
    zero_single, first_single = _zero_mode_count(element)
    box = SolidBox(0.6, 0.4, 0.2, 3, 2, 2)
    zero_box, first_box = _zero_mode_count(_box_stiffness(box))
    translation = np.tile([0.3, -0.2, 0.5], 8)
    omega = np.array([0.2, -0.4, 0.7])
    rotation = np.zeros(24)
    for node in range(8):
        rotation[3 * node:3 * node + 3] = np.cross(omega, coordinates[node])
    scale = float(np.linalg.norm(element))
    rigid_residual = float(max(
        np.linalg.norm(element @ translation),
        np.linalg.norm(element @ rotation)) / scale)
    assert zero_single == 6                    # frozen: exactly six
    assert zero_box == 6                       # frozen: exactly six
    assert first_single >= 1e-8                # frozen: 7.4e-3
    assert first_box >= 1e-8                   # frozen: 7.6e-3
    assert rigid_residual <= 1e-12             # frozen: 6.1e-17


def test_h1c_load_conservation():
    coordinates = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.4, 0.0], [0.0, 0.4, 0.0],
        [0.0, 0.0, 0.3], [0.5, 0.0, 0.3], [0.5, 0.4, 0.3], [0.0, 0.4, 0.3]])
    pressure = 2500.0
    normals = {"x_min": (-1, 0, 0), "x_max": (1, 0, 0), "y_min": (0, -1, 0),
               "y_max": (0, 1, 0), "z_min": (0, 0, -1), "z_max": (0, 0, 1)}
    areas = {"x_min": 0.12, "x_max": 0.12, "y_min": 0.15, "y_max": 0.15,
             "z_min": 0.2, "z_max": 0.2}
    face_errors = []
    for face in normals:
        loads = hex8_face_load(coordinates, face, pressure)
        total = loads.reshape(8, 3).sum(axis=0)
        expected = -pressure * np.array(normals[face], dtype=float) * areas[face]
        face_errors.append(float(np.linalg.norm(total - expected)
                                 / np.linalg.norm(expected)))
    body = np.array([0.0, 0.0, -9.8e4])
    total = hex8_body_load(coordinates, body).reshape(8, 3).sum(axis=0)
    volume = 0.5 * 0.4 * 0.3
    body_err = float(np.linalg.norm(total - body * volume)
                     / np.linalg.norm(body * volume))
    assert max(face_errors) <= 1e-12           # frozen: 2.3e-16
    assert body_err <= 1e-12                   # frozen: 3.1e-16


@pytest.mark.parametrize("doc_builder", [
    lambda: _mms_doc(), lambda: _cantilever_doc(10, 2)],
    ids=["mms", "cantilever"])
def test_h1d_energy_and_equilibrium(doc_builder):
    doc = doc_builder()
    normalized = _normalized(doc)
    result = solve_solid(doc)
    applied = _applied_force(normalized, result.mesh)
    identity = _work_equilibrium(result, applied)
    stiffness = _box_stiffness(result.mesh)
    symmetry = float(np.abs(stiffness - stiffness.T).max()
                     / np.abs(stiffness).max())
    assert identity["work_vs_2u"] <= 1e-10      # frozen: 3.1e-16 / 2.4e-12
    assert identity["equilibrium_rel"] <= 1e-10  # frozen: 1.7e-16 / 1.2e-12
    assert symmetry <= 1e-12                    # frozen: 9.7e-17 / 1.1e-16


def test_h2_block_linear_displacement():
    eps = 1e-4
    result = solve_solid(_uniaxial_doc(4, 3, 2, eps=eps))
    analytic = eps * result.mesh.coordinates()[:, 0]
    error = float(np.linalg.norm(result.displacement[0::3] - analytic)
                  / np.linalg.norm(analytic))
    assert error <= 1e-15                       # frozen: 6.8e-21


def test_h2a_uniaxial_closed_forms():
    eps = 1e-4
    young, poisson = 210e9, 0.3
    result = solve_solid(_uniaxial_doc(4, 3, 2, eps=eps))
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    sigma_x = (lame + 2 * shear) * eps
    reactions = result.reactions.reshape(-1, 3)
    total_rx = float(sum(reactions[node, 0]
                         for node in result.mesh.face_nodes("x_max")))
    area = result.mesh.ly * result.mesh.lz
    reaction_err = abs(total_rx - sigma_x * area) / (sigma_x * area)
    gauss, corner = _element_gauss_and_corner_stress(result)
    stress_err = float(max(np.abs(gauss[:, 0] - sigma_x).max(),
                           np.abs(gauss[:, 1] - lame * eps).max(),
                           np.abs(gauss[:, 3:]).max()))
    corner_err = float(max(np.abs(corner[:, 0] - sigma_x).max(),
                           np.abs(corner[:, 1] - lame * eps).max()))
    assert reaction_err <= 1e-12                # frozen: 2.1e-16
    assert stress_err <= 1e-6                   # frozen: 2.6e-8 Pa
    assert corner_err <= 1e-6                   # frozen: 1.9e-8 Pa


def test_h2b_quadratic_exactness():
    # 1D nodal superconvergence on u = c x^2: roundoff, not convergence
    c = 1e-3
    for n in (2, 3, 4, 5, 6, 7):
        result = solve_solid(_mms_doc(n, c=c))
        exact = c * result.mesh.coordinates()[:, 0] ** 2
        got = result.displacement[0::3]
        error = float(np.linalg.norm(got - exact) / np.linalg.norm(exact))
        assert error <= 1e-12                   # frozen: <= 2.7e-16


def test_h2b_trig_mms_convergence():
    amplitude = 1e-4
    young, poisson = 210e9, 0.3
    disp_errors, stress_errors = {}, {}
    for n in (2, 3, 4, 6, 8):
        result = _solve_solid(**_trig_normalized(n, amplitude=amplitude))
        exact_u, _ = _trig_exact(amplitude, result.mesh.coordinates(),
                                 young, poisson)
        got = result.displacement[0::3]
        disp_errors[n] = float(np.linalg.norm(got - exact_u)
                               / np.linalg.norm(exact_u))
        if n in (2, 4, 8):
            stress, positions = _trig_gauss_stress(result)
            _, exact_s = _trig_exact(amplitude, positions, young, poisson)
            stress_errors[n] = float(np.linalg.norm(stress - exact_s)
                                     / np.linalg.norm(exact_s))
    ns = (2, 3, 4, 6, 8)
    orders = [math.log(disp_errors[a] / disp_errors[b]) / math.log(b / a)
              for a, b in zip(ns[:-1], ns[1:])]
    assert all(disp_errors[b] <= disp_errors[a]
               for a, b in zip(ns[:-1], ns[1:]))       # monotone non-increasing
    assert disp_errors[8] <= 3.2e-2            # frozen: 2.5e-2 (1.27x margin)
    assert all(order >= 1.7 for order in orders)  # frozen: 2.05..2.29 (1.20x)
    assert all(stress_errors[b] <= stress_errors[a]
               for a, b in zip((2, 4), (4, 8)))
    assert stress_errors[8] <= 1.3e-1          # frozen: 0.113 (1.15x margin)
    assert _trig_fd_equilibrium() <= 1e-9      # frozen: 2.6e-11


def _trig_gauss_stress(result):
    """Gauss-point stresses and their global positions, inline recovery."""
    d = isotropic_d(result.material["young_modulus"],
                    result.material["poisson_ratio"])
    coordinates = result.mesh.coordinates()
    positions, stresses = [], []
    for nodes in result.elements:
        local = result.displacement[_element_dofs(nodes)]
        element_coordinates = coordinates[nodes]
        for xi in GAUSS:
            for eta in GAUSS:
                for zeta in GAUSS:
                    values, _ = hex8_shape(xi, eta, zeta)
                    positions.append(values @ element_coordinates)
                    stresses.append(d @ hex8_strain(element_coordinates, local,
                                                    xi, eta, zeta))
    return np.array(stresses), np.array(positions)


def test_h4_scale_dense_internal_entry():
    model = {"lx": 1.2, "ly": 1.0, "lz": 0.8, "nx": 12, "ny": 10, "nz": 8,
             "material": _solid_material()}
    box = SolidBox(**{key: model[key]
                      for key in ("lx", "ly", "lz", "nx", "ny", "nz")})
    normalized = {
        "model": model,
        "supports": {"faces": [{"face": "x_min",
                                "components": ["ux", "uy", "uz"]}],
                     "prescribed": {}},
        "loads": {"nodal": {}, "pressure": [{"face": "z_max", "value": 5.0e4}],
                  "body": [0.0, 0.0, -7.7e4]},
    }
    result = _solve_solid(**normalized)
    assert box.dof_count == 3861 and box.node_count == 1287
    assert result.elements.shape[0] == 960
    assert result.relative_residual <= 1e-8        # frozen: 2.3e-13
    applied = _applied_force(normalized, box)
    identity = _work_equilibrium(result, applied)
    total_pressure = -5.0e4 * box.lx * box.ly
    total_body = -7.7e4 * box.lx * box.ly * box.lz
    applied_fz = float(applied.reshape(-1, 3)[:, 2].sum())
    conservation = abs(applied_fz - (total_pressure + total_body)) \
        / abs(total_pressure + total_body)
    assert identity["work_vs_2u"] <= 1e-10         # frozen: 6.3e-15
    assert identity["equilibrium_rel"] <= 1e-10    # frozen: 1.1e-14
    assert conservation <= 1e-10                   # frozen: 4.3e-16


def test_h5_sparse_parity():
    pytest.importorskip("scipy.sparse")
    from anf.backends.scipy import SparseSolve

    dense = solve_solid(_mms_doc())
    sparse = solve_solid(_mms_doc(), sparse=SparseSolve())
    difference = float(np.linalg.norm(dense.displacement - sparse.displacement)
                       / np.linalg.norm(dense.displacement))
    assert difference <= 1e-12                   # frozen (raw splu): 1.7e-16


def test_h6_axis_permutation():
    result = solve_solid(_mms_doc())
    doc = _mms_doc()
    box = SolidBox(1.0, 1.0, 1.0, 5, 5, 5)
    permuted = {}
    for key, row in doc["supports"]["prescribed"].items():
        node = int(key) - 1
        x, y, z = box.coordinates()[node]
        new_key = str(box.node_id(int(round(y * 5)), int(round(x * 5)),
                                  int(round(z * 5))) + 1)
        permuted[new_key] = {"ux": 0.0, "uy": row["ux"], "uz": 0.0}
    doc["supports"]["prescribed"] = permuted
    doc["loads"]["body"] = [0.0, doc["loads"]["body"][0], 0.0]
    result_swapped = solve_solid(doc)
    centre = box.node_id(2, 2, 2)
    a = result.displacement[3 * centre]
    b = result_swapped.displacement[3 * centre + 1]
    assert abs(a - b) / abs(a) <= 1e-12          # frozen: 1.7e-16


def test_h7_degenerate_all_fixed():
    body = [0.0, 0.0, -1.0e4]
    doc = _schema_doc(
        {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": 1, "ny": 1, "nz": 1,
         "material": _solid_material()},
        {"faces": [{"face": face, "components": ["ux", "uy", "uz"]}
                   for face in ("x_min", "x_max", "y_min", "y_max",
                                "z_min", "z_max")],
         "prescribed": {}},
        {"nodal": {}, "pressure": [], "body": body})
    result = solve_solid(doc)
    applied = _applied_force(_normalized(doc), result.mesh)
    assert result.relative_residual == 0.0
    assert _equilibrium_rel(result, applied) == 0.0
    assert result.strain_energy == 0.0
    assert float(np.abs(result.displacement).max()) == 0.0


def test_h8_solve_failure_codes():
    model = {"lx": 1.0, "ly": 1.0, "lz": 1.0, "nx": 2, "ny": 2, "nz": 2,
             "material": _solid_material()}
    unconstrained = {
        "model": model,
        "supports": {"faces": [], "prescribed": {}},
        "loads": {"nodal": {}, "pressure": [], "body": [0.0, 0.0, 0.0]},
    }
    with pytest.raises(StructureSolveError) as raised:
        _solve_solid(**unconstrained)
    assert raised.value.code == "unstable_or_ill_conditioned"
    nonfinite = {
        "model": model,
        "supports": {"faces": [{"face": "x_min",
                                "components": ["ux", "uy", "uz"]}],
                     "prescribed": {}},
        "loads": {"nodal": {}, "pressure": [], "body": [math.inf, 0.0, 0.0]},
    }
    with pytest.raises(StructureSolveError) as raised:
        _solve_solid(**nonfinite)
    assert raised.value.code == "non_finite_result"


def test_expressibility_four_positives():
    docs = {
        "uniaxial": _uniaxial_doc(),
        "mms": _mms_doc(),
        "cantilever": _cantilever_doc(),
    }
    doc = _cantilever_doc(6, 2)
    doc["loads"]["pressure"] = [{"face": "z_max", "value": 2500.0}]
    doc["loads"]["body"] = [0.0, 0.0, -9.8e4]
    docs["pressure_body"] = doc
    for name, declaration in docs.items():
        spec = validate_solid_model(declaration)
        assert spec.problem_type == "solid_block"


def test_input_hash_trinity():
    frozen = MMS_FROZEN_HASH
    doc = _mms_doc()
    normalized = _normalized(doc)
    assert solve_solid(doc).input_hash == frozen            # public path
    assert canonical_solid_input_hash(doc) == frozen        # projection
    assert _solve_solid(**normalized).input_hash == frozen  # internal entry


# ---------------------------------------------------------------------------
# PR D: stress recovery, locking record rows and the example
# ---------------------------------------------------------------------------

def test_h3c_stress_labels_no_averaging():
    result = solve_solid(_mms_doc(4))
    field = recover_solid_field(result)
    assert field.element_count == result.elements.shape[0] == 64
    assert field.points_per_element == 8
    assert field.gauss_stress.shape == (8 * 64, 6)
    assert field.corner_stress.shape == (8 * 64, 6)
    interior = result.mesh.node_id(2, 2, 2)
    values = []
    for index, nodes in enumerate(result.elements):
        if interior in nodes:
            corner = list(nodes).index(interior)
            values.append(field.corner_stress[8 * index + corner, 0])
    # eight elements share the interior node; corner values legitimately
    # differ because no cross-element averaging is performed (frozen spread
    # 1.41346e8 Pa is the recorded non-uniqueness evidence)
    assert len(values) == 8                       # frozen element count
    spread = float(max(values) - min(values))
    assert spread == pytest.approx(1.4134615384615391e8, rel=1e-9)


def test_h2c_slender_locking_record_rows():
    young, poisson = 210e9, 0.3
    lx, ly, lz, tip = 1.0, 0.1, 0.1, 1000.0
    inertia = ly * lz ** 3 / 12.0
    delta_eb = tip * lx ** 3 / (3.0 * young * inertia)
    shear_modulus = young / (2 * (1 + poisson))
    delta_tim = delta_eb + tip * lx / ((5.0 / 6.0) * shear_modulus * ly * lz)
    assert delta_eb == 1.9047619047619046e-4     # frozen analytic reference
    assert delta_tim == 1.9196190476190473e-4     # frozen Timoshenko record
    rows = {}
    for nx, nz in ((10, 1), (10, 2), (10, 4), (20, 4)):
        result = solve_solid(_cantilever_doc(nx, nz, tip=tip))
        tip_nodes = result.mesh.face_nodes("x_max")
        deflection = -min(result.displacement.reshape(-1, 3)[node, 2]
                          for node in tip_nodes)
        rows[(nx, nz)] = abs(deflection - delta_eb) / delta_eb
    # visibility gate: shear locking stays visible at the coarse end
    assert rows[(10, 1)] >= 2e-1                   # frozen 35.2% (1.76x margin)
    assert rows[(10, 2)] <= rows[(10, 1)]          # monotone under refinement
    assert rows[(10, 4)] <= rows[(10, 2)]
    assert rows[(20, 4)] <= rows[(10, 4)]
    assert rows[(20, 4)] <= 1.2e-1                 # frozen 10.1% (1.18x margin)


def test_h2d_near_incompressible_locking():
    young = 210e9
    amplitude = 1e-4
    # (a) displacement-dominated trig MMS: the error stays flat across the
    # swept range, documenting the boundary of the locking observation
    trig = {}
    for poisson in (0.3, 0.45, 0.49, 0.495):
        result = _solve_solid(**_trig_normalized(6, amplitude=amplitude,
                                                 poisson=poisson))
        exact_u, _ = _trig_exact(amplitude, result.mesh.coordinates(),
                                 young, poisson)
        got = result.displacement[0::3]
        trig[poisson] = float(np.linalg.norm(got - exact_u)
                              / np.linalg.norm(exact_u))
    flatness = max(abs(trig[p] - trig[0.3]) / trig[0.3]
                   for p in (0.45, 0.49, 0.495))
    assert flatness <= 2e-1                        # frozen 0.144 (~1.4x margin)
    # (b) bending-dominated cantilever: the error amplifies toward nu = 0.5
    inertia = 0.1 * 0.1 ** 3 / 12.0
    delta_eb = 1000.0 * 1.0 ** 3 / (3.0 * young * inertia)
    errors = []
    for poisson in (0.3, 0.45, 0.49, 0.499, 0.4999):
        result = solve_solid(_cantilever_doc(10, 2, young=young,
                                             poisson=poisson))
        tip_nodes = result.mesh.face_nodes("x_max")
        deflection = -min(result.displacement.reshape(-1, 3)[node, 2]
                          for node in tip_nodes)
        errors.append(abs(deflection - delta_eb) / delta_eb)
    assert errors[3] >= 5e-1                       # frozen 74.1% (1.48x margin)
    assert all(b >= a for a, b in zip(errors, errors[1:]))  # amplification
    # measured failure boundary: the residual gate trips on the fine mesh
    with pytest.raises(StructureSolveError) as raised:
        solve_solid(_cantilever_doc(20, 4, young=young, poisson=0.4999))
    assert raised.value.code == "relative_residual_exceeded"


def test_solid_example_runs():
    import runpy

    runpy.run_path(str(ROOT / "examples" / "solids" / "pressure_body_block.py"),
                   run_name="__main__")
