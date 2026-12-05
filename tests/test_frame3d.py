"""Element-level checks and schema 1.7 validation for spatial frames."""

from copy import deepcopy
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf.elements import Frame3D
from anf.elements.frame3d import (DOF, REFERENCE_TOLERANCE, _assemble,
                                  _assemble_mass, _condense_local, _mesh,
                                  _nodal_force, _rod_displacement,
                                  _solve_frame3d, frame3d_local, frame3d_mass,
                                  local_basis, solve_frame3d)
from anf.model import (ModelValidationError, canonical_frame3d_input_hash,
                       validate_frame3d_model)
from anf.sections import Section
from anf.structures import StructureSolveError

ROOT = Path(__file__).resolve().parents[1]
E = 210_000_000_000.0
NU = 0.3
G = E / (2.0 * (1.0 + NU))
AREA = 0.02
IY = 1.6666666666666667e-5
IZ = 6.666666666666667e-5
J = 4.58e-5
IP = 8.333333333333333e-5
LENGTH = 2.0
SECTION = Section(AREA, IY, IZ, J, IP)
SECTION_JSON = {"area": AREA, "iy": IY, "iz": IZ, "j": J, "ip": IP}


def member(i="root", j="tip", *, elements=4, **overrides):
    row = {"kind": "frame3d", "i": i, "j": j, "elements": elements,
           "young_modulus": E, "poisson_ratio": NU, "section": dict(SECTION_JSON),
           "theory": "euler", "reference_vector": [0, 0, 1]}
    row.update(overrides)
    return row


def declaration():
    return {
        "schema_version": "1.7",
        "problem_type": "spatial_structure",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {
            "nodes": {"root": [0, 0, 0], "tip": [2, 0, 0]},
            "members": {"beam": member()},
            "supports": {"root": {"ux": 0, "uy": 0, "uz": 0,
                                  "rx": 0, "ry": 0, "rz": 0}},
        },
        "loads": {"nodal": {"tip": {"fz": 1000, "mx": 100}}},
        "analysis": {"type": "static"},
    }


def chain(count):
    nodes = {f"n{index}": [float(index), 0.0, 0.0] for index in range(count)}
    members = {f"m{index}": member(f"n{index}", f"n{index + 1}", elements=1)
               for index in range(count - 1)}
    doc = declaration()
    doc["model"] = {"nodes": nodes, "members": members, "supports": {}}
    doc["loads"] = {"nodal": {}}
    return doc


def error(doc, code, path=None):
    with pytest.raises(ModelValidationError) as excinfo:
        validate_frame3d_model(doc)
    assert excinfo.value.code == code
    if path is not None:
        assert excinfo.value.path == path
    return excinfo.value


def test_section_accepts_explicit_constants():
    assert SECTION.area == AREA
    assert SECTION.j != SECTION.ip


def test_section_from_circle():
    section = Section.from_circle(0.1)
    assert section.area == pytest.approx(math.pi * 0.1**2 / 4)
    assert section.iy == section.iz == pytest.approx(math.pi * 0.1**4 / 64)
    assert section.j == section.ip == pytest.approx(math.pi * 0.1**4 / 32)


@pytest.mark.parametrize("field", ["area", "iy", "iz", "j", "ip"])
def test_section_rejects_non_positive(field):
    values = dict(SECTION_JSON)
    values[field] = 0.0
    with pytest.raises(ValueError):
        Section(**values)
    values[field] = -1.0
    with pytest.raises(ValueError):
        Section(**values)


def test_section_rejects_bad_circle():
    for diameter in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            Section.from_circle(diameter)


AXIS_CASES = [
    ("exact_vertical", (0, 0, 0), (0, 0, 2), (0, 0, 1), True,
     (0, 0, 1), (0, 1, 0), 0.0, 90.0),
    ("near_vertical_1e-9", (0, 0, 0), (1e-9, 0, 2), (0, 0, 1), True,
     (0, 0, 1), (0, 1, 0), 0.0, 90.0),
    ("near_vertical_1e-7", (0, 0, 0), (1e-7, 0, 2), (0, 0, 1), False,
     (0, 0, 1), (0, 0, 1), 2.699869328381916e-06, 2.699869328381916e-06),
    ("reverse_vertical", (0, 0, 0), (0, 0, 2), (0, 0, -1), True,
     (0, 0, -1), (0, 1, 0), 180.0, 90.0),
    ("skew", (0, 0, 0), (1, 2, 3), (0, 0, 1), False,
     (0, 0, 1), (0, 0, 1), 36.69922520048988, 36.69922520048988),
]


@pytest.mark.parametrize(
    "start,end,reference,fallback,original,actual,angle_original,angle_actual",
    [case[1:] for case in AXIS_CASES],
    ids=[case[0] for case in AXIS_CASES],
)
def test_local_axis_anchor(start, end, reference, fallback, original, actual,
                           angle_original, angle_actual):
    axes, diagnostic = local_basis(start, end, reference)
    assert diagnostic["fallback"] is fallback
    assert diagnostic["original_reference"] == pytest.approx(original, abs=1e-12)
    assert diagnostic["actual_reference"] == pytest.approx(actual, abs=1e-12)
    assert diagnostic["angle_to_original_deg"] == pytest.approx(angle_original, abs=1e-9)
    assert diagnostic["angle_to_actual_deg"] == pytest.approx(angle_actual, abs=1e-9)
    assert np.max(np.abs(axes @ axes.T - np.eye(3))) <= 1e-12
    assert abs(diagnostic["determinant"] - 1.0) <= 1e-12
    assert diagnostic["determinant"] == pytest.approx(np.linalg.det(axes), abs=1e-15)


def test_default_reference_for_horizontal_member():
    axes, diagnostic = local_basis((0, 0, 0), (2, 0, 0))
    assert not diagnostic["fallback"]
    assert np.allclose(axes, [[1, 0, 0], [0, 0, 1], [0, -1, 0]], atol=1e-15)


def test_reversed_member_flips_ex_and_ez():
    forward, _ = local_basis((0, 0, 0), (1, 2, 3))
    backward, _ = local_basis((1, 2, 3), (0, 0, 0))
    assert np.allclose(backward[0], -forward[0])
    assert np.allclose(backward[1], forward[1])
    assert np.allclose(backward[2], -forward[2])


def test_local_basis_rejects_degenerate_input():
    for start, end in (((0, 0, 0), (0, 0, 0)), ((0, 0, 0), (0, 0, float("nan")))):
        with pytest.raises(ValueError):
            local_basis(start, end)
    with pytest.raises(ValueError):
        local_basis((0, 0, 0), (1, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        local_basis((0, 0, 0), (1, 0, 0), (0, 0))
    with pytest.raises(ValueError):
        local_basis((0, 0, 0), (1, 0, 0), (0, 0, 1), tolerance=0.0)


def test_local_stiffness_blocks_and_symmetry():
    stiffness = frame3d_local(E, G, AREA, IY, IZ, J, LENGTH)
    assert np.array_equal(stiffness, stiffness.T)
    assert stiffness[0, 0] == pytest.approx(E * AREA / LENGTH)
    assert stiffness[0, 6] == pytest.approx(-E * AREA / LENGTH)
    assert stiffness[3, 3] == pytest.approx(G * J / LENGTH)
    assert stiffness[3, 9] == pytest.approx(-G * J / LENGTH)
    assert stiffness[1, 1] == pytest.approx(12.0 * E * IZ / LENGTH**3)
    assert stiffness[1, 5] == pytest.approx(6.0 * E * IZ / LENGTH**2)
    assert stiffness[5, 5] == pytest.approx(4.0 * E * IZ / LENGTH)
    assert stiffness[2, 2] == pytest.approx(12.0 * E * IY / LENGTH**3)
    assert stiffness[2, 4] == pytest.approx(-6.0 * E * IY / LENGTH**2)
    assert stiffness[4, 4] == pytest.approx(4.0 * E * IY / LENGTH)


def test_local_stiffness_has_six_zero_modes():
    stiffness = frame3d_local(E, G, AREA, IY, IZ, J, LENGTH)
    eigenvalues = np.linalg.eigvalsh(stiffness)
    assert np.linalg.matrix_rank(
        stiffness, tol=1e-9 * float(np.abs(eigenvalues).max())) == 6


def rigid_body_modes():
    modes = []
    for axis in range(3):
        mode = np.zeros(12)
        mode[axis] = mode[6 + axis] = 1.0
        modes.append(mode)
    for omega in np.eye(3):
        mode = np.zeros(12)
        mode[3:6] = mode[9:12] = omega
        mode[6:9] = np.cross(omega, [LENGTH, 0.0, 0.0])
        modes.append(mode)
    return modes


def test_local_stiffness_carries_rigid_body_modes():
    stiffness = frame3d_local(E, G, AREA, IY, IZ, J, LENGTH)
    scale = float(np.linalg.norm(stiffness))
    for mode in rigid_body_modes():
        residual = float(np.linalg.norm(stiffness @ mode))
        assert residual <= 1e-9 * scale * float(np.linalg.norm(mode)) + 1e-12


def test_frame_member_transforms_energy():
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    start = np.array([0.3, -0.4, 0.5])
    member3d, diagnostic = Frame3D.from_nodes(
        start, start + LENGTH * axis, young_modulus=E, poisson_ratio=NU,
        section=SECTION)
    assert not diagnostic["fallback"]
    local = member3d.local_stiffness()
    global_stiffness = member3d.stiffness()
    assert np.allclose(global_stiffness, global_stiffness.T,
                       atol=1e-9 * np.linalg.norm(global_stiffness))
    local_dofs = np.arange(1.0, 13.0) / 10.0
    global_dofs = member3d.transformation().T @ local_dofs
    assert (local_dofs @ local @ local_dofs) == pytest.approx(
        global_dofs @ global_stiffness @ global_dofs, rel=1e-12)


def test_frame_member_rejects_bad_geometry_and_axes():
    with pytest.raises(ValueError):
        Frame3D(LENGTH, E, 0.5, SECTION, np.eye(3))
    with pytest.raises(ValueError):
        Frame3D(LENGTH, E, NU, SECTION, np.eye(3) * 2.0)
    with pytest.raises(ValueError):
        Frame3D(LENGTH, E, NU, SECTION, np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(ValueError):
        Frame3D(0.0, E, NU, SECTION, np.eye(3))
    with pytest.raises(TypeError):
        Frame3D(LENGTH, E, NU, SECTION_JSON, np.eye(3))


def test_timoshenko_block_degrades_to_euler():
    slender = frame3d_local(E, G, AREA, IY, IZ, J, 1.0e6, theory="timoshenko")
    euler = frame3d_local(E, G, AREA, IY, IZ, J, 1.0e6)
    assert np.max(np.abs(slender - euler)) <= 1e-9 * np.max(np.abs(euler))
    thick = frame3d_local(E, G, AREA, IY, IZ, J, 1.0, theory="timoshenko")
    phi_z = 12.0 * E * IZ / ((5.0 / 6.0) * G * AREA)
    phi_y = 12.0 * E * IY / ((5.0 / 6.0) * G * AREA)
    assert thick[1, 1] == pytest.approx(12.0 * E * IZ / (1.0 + phi_z))
    assert thick[2, 2] == pytest.approx(12.0 * E * IY / (1.0 + phi_y))
    assert np.array_equal(thick, thick.T)
    with pytest.raises(ValueError):
        frame3d_local(E, G, AREA, IY, IZ, J, LENGTH, theory="spectral")


def test_mass_matrix_blocks_and_symmetry():
    mass = frame3d_mass(7850.0, AREA, LENGTH, IP)
    axial = 7850.0 * AREA * LENGTH
    twist = 7850.0 * IP * LENGTH
    bending = 7850.0 * AREA * LENGTH
    assert np.array_equal(mass, mass.T)
    assert mass[0, 0] == pytest.approx(2.0 * axial / 6.0)
    assert mass[0, 6] == pytest.approx(axial / 6.0)
    assert mass[3, 3] == pytest.approx(2.0 * twist / 6.0)
    assert mass[3, 9] == pytest.approx(twist / 6.0)
    assert mass[1, 1] == pytest.approx(156.0 * bending / 420.0)
    assert mass[1, 5] == pytest.approx(22.0 * LENGTH * bending / 420.0)
    assert mass[2, 2] == pytest.approx(156.0 * bending / 420.0)
    assert mass[2, 4] == pytest.approx(-22.0 * LENGTH * bending / 420.0)
    assert np.all(np.linalg.eigvalsh(mass) > 0)


def test_mass_matrix_accepts_no_torsion_constant():
    local_parameters = inspect.signature(frame3d_local).parameters
    mass_parameters = inspect.signature(frame3d_mass).parameters
    assert "torsion" in local_parameters
    assert not {"polar", "ip", "j"} & set(local_parameters)
    assert "polar" in mass_parameters
    assert not {"torsion", "j"} & set(mass_parameters)


def test_frame_member_mass_transforms():
    member3d, _ = Frame3D.from_nodes(
        (0, 0, 0), (0, 2, 0), young_modulus=E, poisson_ratio=NU, section=SECTION)
    local = member3d.local_mass(7850.0)
    global_mass = member3d.mass(7850.0)
    assert np.allclose(global_mass, global_mass.T, atol=1e-9 * np.linalg.norm(global_mass))
    local_dofs = np.arange(1.0, 13.0) / 10.0
    global_dofs = member3d.transformation().T @ local_dofs
    assert (local_dofs @ local @ local_dofs) == pytest.approx(
        global_dofs @ global_mass @ global_dofs, rel=1e-12)


def test_declaration_validates_and_normalizes():
    spec = validate_frame3d_model(declaration())
    assert spec.schema_version == "1.7"
    assert spec.problem_type == "spatial_structure"
    assert spec.analysis_type == "static"
    assert spec.mesh is None
    assert validate_frame3d_model(spec) is spec
    document = spec.to_dict()
    beam = document["model"]["members"]["beam"]
    assert beam["section"]["j"] == J
    assert beam["section"]["ip"] == IP
    assert beam["theory"] == "euler"
    assert beam["reference_vector"] == [0.0, 0.0, 1.0]
    assert document["model"]["supports"]["root"] == {
        "ux": 0.0, "uy": 0.0, "uz": 0.0, "rx": 0.0, "ry": 0.0, "rz": 0.0}
    assert document["loads"] == {"nodal": {"tip": {"fz": 1000.0, "mx": 100.0}}}
    assert document["analysis"] == {"type": "static"}


def test_declaration_accepts_density_only_for_mass():
    doc = declaration()
    doc["model"]["members"]["beam"]["density"] = 7850.0
    spec = validate_frame3d_model(doc)
    assert spec.to_dict()["model"]["members"]["beam"]["density"] == 7850.0


def test_declaration_rejects_unsupported_schema():
    doc = declaration()
    doc["schema_version"] = "1.6"
    error(doc, "unsupported_schema", "/schema_version")


def test_declaration_rejects_unsupported_problem():
    doc = declaration()
    doc["problem_type"] = "planar_structure"
    error(doc, "unsupported_problem", "/problem_type")


def test_declaration_rejects_unsupported_analysis():
    doc = declaration()
    doc["analysis"] = {"type": "modal"}
    error(doc, "unsupported_analysis", "/analysis/type")


def test_declaration_rejects_unsupported_unit():
    doc = declaration()
    doc["units"]["length"] = "mm"
    error(doc, "unsupported_unit", "/units/length")


def test_declaration_rejects_unknown_fields():
    doc = declaration()
    doc["extra"] = 1
    error(doc, "unknown_field", "/extra")
    doc = declaration()
    doc["model"]["members"]["beam"]["extra"] = 1
    error(doc, "unknown_field", "/model/members/beam/extra")


def test_declaration_rejects_two_dimensional_members():
    doc = declaration()
    doc["model"]["members"]["beam"]["kind"] = "frame2d"
    error(doc, "unsupported_member", "/model/members/beam/kind")
    doc["model"]["members"]["beam"]["kind"] = "beam"
    error(doc, "unsupported_element", "/model/members/beam/kind")


def test_declaration_accepts_timoshenko_and_shear_correction():
    doc = declaration()
    doc["model"]["members"]["beam"]["theory"] = "timoshenko"
    member = validate_frame3d_model(doc).to_dict()["model"]["members"]["beam"]
    assert member["theory"] == "timoshenko"
    assert member["shear_correction"] == pytest.approx(5.0 / 6.0)
    doc["model"]["members"]["beam"]["shear_correction"] = 0.5
    member = validate_frame3d_model(doc).to_dict()["model"]["members"]["beam"]
    assert member["shear_correction"] == 0.5
    doc["model"]["members"]["beam"]["theory"] = "spectral"
    error(doc, "unsupported_theory", "/model/members/beam/theory")
    doc = declaration()
    doc["model"]["members"]["beam"]["shear_correction"] = 0.5
    error(doc, "invalid_value", "/model/members/beam/shear_correction")


def test_declaration_rejects_unsupported_loads():
    for key in ("uniform_transverse", "member_line", "self_weight"):
        doc = declaration()
        doc["loads"][key] = {}
        error(doc, "unsupported_load", f"/loads/{key}")


def test_declaration_accepts_rotational_end_connections():
    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "i": {"rx": {"kind": "release"}},
        "j": {"ry": {"kind": "rotational_spring", "stiffness": 1.0e6}},
    }
    connections = validate_frame3d_model(doc).to_dict()[
        "model"]["members"]["beam"]["end_connections"]
    assert connections["i"]["rx"] == {"kind": "release"}
    assert connections["j"]["ry"]["stiffness"] == 1.0e6

    for component in ("ux", "tx"):
        doc = declaration()
        doc["model"]["members"]["beam"]["end_connections"] = {
            "i": {component: {"kind": "release"}}}
        error(doc, "unsupported_connection",
              f"/model/members/beam/end_connections/i/{component}")

    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "k": {"rx": {"kind": "release"}}}
    error(doc, "unsupported_connection",
          "/model/members/beam/end_connections/k")

    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "i": {"rx": {"kind": "elastic"}}}
    error(doc, "unsupported_connection",
          "/model/members/beam/end_connections/i/rx")

    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "i": {"rx": {"kind": "rotational_spring"}}}
    error(doc, "missing_field",
          "/model/members/beam/end_connections/i/rx/stiffness")

    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "i": {"rx": {"kind": "rotational_spring", "stiffness": 0}}}
    error(doc, "invalid_value",
          "/model/members/beam/end_connections/i/rx/stiffness")


def test_declaration_rejects_unknown_support_component():
    doc = declaration()
    doc["model"]["supports"]["root"]["tx"] = 0
    error(doc, "unsupported_constraint", "/model/supports/root/tx")


@pytest.mark.parametrize("field", ["area", "iy", "iz", "j", "ip"])
def test_declaration_rejects_non_positive_section(field):
    doc = declaration()
    doc["model"]["members"]["beam"]["section"][field] = 0
    error(doc, "invalid_value", f"/model/members/beam/section/{field}")


@pytest.mark.parametrize("value", [-0.1, 0.5, 1.0])
def test_declaration_rejects_poisson_outside_range(value):
    doc = declaration()
    doc["model"]["members"]["beam"]["poisson_ratio"] = value
    error(doc, "invalid_value", "/model/members/beam/poisson_ratio")


@pytest.mark.parametrize("value", [0, 100, 1.5])
def test_declaration_rejects_bad_element_count(value):
    doc = declaration()
    doc["model"]["members"]["beam"]["elements"] = value
    error(doc, "invalid_value", "/model/members/beam/elements")


def test_declaration_rejects_zero_reference():
    doc = declaration()
    doc["model"]["members"]["beam"]["reference_vector"] = [0, 0, 0]
    error(doc, "invalid_value", "/model/members/beam/reference_vector")
    doc["model"]["members"]["beam"]["reference_vector"] = [0, 0]
    error(doc, "invalid_type", "/model/members/beam/reference_vector")


def test_declaration_rejects_shear_correction_with_euler():
    doc = declaration()
    doc["model"]["members"]["beam"]["shear_correction"] = 0.833
    error(doc, "invalid_value", "/model/members/beam/shear_correction")


def test_declaration_rejects_non_positive_density():
    doc = declaration()
    doc["model"]["members"]["beam"]["density"] = 0
    error(doc, "invalid_value", "/model/members/beam/density")


def test_declaration_rejects_bad_topology():
    doc = declaration()
    doc["model"]["members"]["beam"]["j"] = "root"
    error(doc, "zero_length", "/model/members/beam/j")

    doc = declaration()
    doc["model"]["nodes"]["tip"] = [0, 0, 0]
    error(doc, "duplicate_node", "/model/nodes/tip")

    doc = declaration()
    doc["model"]["members"]["beam2"] = member()
    error(doc, "duplicate_member", "/model/members/beam2")

    doc = declaration()
    doc["model"]["nodes"]["free"] = [5, 5, 5]
    error(doc, "isolated_node", "/model/nodes/free")


def test_declaration_requires_declared_fields():
    doc = declaration()
    del doc["model"]["supports"]
    error(doc, "missing_field", "/model/supports")


def test_declaration_rejects_duplicate_json_field():
    text = json.dumps(declaration())[:-1] + ', "schema_version": "1.7"}'
    error(text, "duplicate_field", "/schema_version")


def test_declaration_rejects_invalid_json():
    error("{", "invalid_json", "")


def test_mesh_node_limit_boundary():
    spec = validate_frame3d_model(chain(100))
    assert spec.to_dict()["model"]["members"]
    error(chain(101), "size_limit", "/model/nodes")


def test_mesh_node_limit_counts_generated_nodes():
    doc = declaration()
    doc["model"]["nodes"] = {"a": [0, 0, 0], "b": [1, 0, 0], "c": [2, 0, 0]}
    doc["model"]["members"] = {
        "left": member("a", "b", elements=99),
        "right": member("b", "c", elements=99),
    }
    doc["model"]["supports"] = {}
    error(doc, "size_limit", "/model")


def test_example_declarations_solve():
    directory = ROOT / "examples" / "frame3d"
    if not directory.exists():
        pytest.skip("examples ship in the sdist only")
    for name in ("cantilever", "l-frame"):
        doc = json.loads((directory / f"{name}.json").read_text())
        result = solve_document(doc)
        assert np.all(np.isfinite(result.displacement))
        assert result.relative_residual <= 1e-8


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.7.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github" / "workflows" / "release-files.json"
    if not (schema_path.exists() and manifest_path.exists()
            and inventory_path.exists()):
        pytest.skip("schemas and packaging inventory ship in the sdist only")
    schema = json.loads(schema_path.read_text())
    assert schema["properties"]["schema_version"]["const"] == "1.7"
    assert schema["properties"]["problem_type"]["const"] == "spatial_structure"
    assert set(schema["required"]) == {
        "schema_version", "problem_type", "units", "analysis", "model", "loads"}
    assert "include schemas/model-v1.7.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.7.json" in inventory["source_distribution"]
    for entry in ("docs/frame3d.md", "examples/frame3d/cantilever.json",
                  "examples/frame3d/l-frame.json"):
        assert entry in inventory["source_distribution"]


def test_validated_spec_is_immutable():
    spec = validate_frame3d_model(declaration())
    with pytest.raises(TypeError):
        spec.model["nodes"]["root"] = (9.0, 9.0, 9.0)
    assert deepcopy(spec.to_dict())["problem_type"] == "spatial_structure"


def test_doflabel_order_is_the_element_order():
    assert DOF == ("ux", "uy", "uz", "rx", "ry", "rz")
    assert REFERENCE_TOLERANCE == 1e-8


FIXED = dict.fromkeys(DOF, 0.0)


def single_member(nodes, member_row, supports, loads):
    doc = declaration()
    doc["model"] = {"nodes": nodes, "members": {"m": member_row},
                    "supports": supports}
    doc["loads"] = {"nodal": loads}
    return doc


def solve_document(doc):
    return solve_frame3d(validate_frame3d_model(doc))


def cantilever(elements=4, *, length=2.0, loads=None, reverse=False):
    i, j = ("tip", "root") if reverse else ("root", "tip")
    return single_member({"root": [0, 0, 0], "tip": [length, 0, 0]},
                         member(i, j, elements=elements),
                         {"root": dict(FIXED)}, loads or {})


def test_a1_cantilever_closed_form():
    loads = {"fx": 1000.0, "fy": 500.0, "fz": 700.0, "mx": 100.0}
    expected = (1000 * 2 / (E * AREA), 500 * 8 / (3 * E * IY),
                700 * 8 / (3 * E * IZ), 100 * 2 / (G * J))
    for elements in (1, 2, 4, 8):
        result = solve_document(cantilever(elements, loads={"tip": loads}))
        tip = result.displacement[6:12]
        actual = (tip[0], tip[1], tip[2], tip[3])
        error = max(abs(value - reference) / abs(reference)
                    for value, reference in zip(actual, expected, strict=True))
        assert error <= 1e-9
        assert result.relative_residual <= 1e-8


def test_a1_99_elements_stays_inside_the_gate():
    result = solve_document(cantilever(99, loads={"tip": {"fz": 700.0}}))
    expected = 700 * 8 / (3 * E * IZ)
    assert abs(result.displacement[8] - expected) / expected <= 1e-8
    assert result.relative_residual <= 1e-8
    assert result.backward_error <= 1e-12


def test_a2_superposition():
    parts = ({"fx": 1000.0}, {"fy": 500.0}, {"fz": 700.0}, {"mx": 100.0})
    combined = {"fx": 1000.0, "fy": 500.0, "fz": 700.0, "mx": 100.0}
    full = solve_document(cantilever(4, loads={"tip": combined}))
    total = np.zeros(6)
    for part in parts:
        total += solve_document(
            cantilever(4, loads={"tip": dict(part)})).displacement[6:12]
    scale = float(np.linalg.norm(full.displacement, np.inf))
    assert float(np.max(np.abs(full.displacement[6:12] - total))) <= 1e-12 * scale


def test_a2_axis_reversal():
    forward = solve_document(cantilever(4, loads={"tip": {"fz": 700.0}}))
    backward = solve_document(
        cantilever(4, loads={"tip": {"fz": 700.0}}, reverse=True))
    difference = np.max(np.abs(forward.displacement[6:12]
                               - backward.displacement[6:12]))
    assert float(difference) <= 1e-15


def test_a2_rigid_body_and_six_zero_modes():
    doc = cantilever(4)
    doc["model"]["supports"] = {}
    spec = validate_frame3d_model(doc)
    mesh, axes = _mesh(spec)
    stiffness = _assemble(spec, mesh, axes)
    values = np.linalg.eigvalsh(stiffness)
    assert int(np.sum(values <= 1e-9 * values[-1])) == 6
    assert float(np.max(np.abs(values[:6])) / values[-1]) <= 1e-9
    omega = 1e-3 * np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    translation = np.array([0.1, -0.2, 0.3])
    mode = np.zeros(6 * len(mesh.coordinates))
    for index, coordinate in enumerate(mesh.coordinates):
        mode[6 * index:6 * index + 3] = translation + np.cross(omega, coordinate)
        mode[6 * index + 3:6 * index + 6] = omega
    relative = (np.linalg.norm(stiffness @ mode)
                / (np.linalg.norm(stiffness) * np.linalg.norm(mode)))
    assert float(relative) <= 1e-9


def test_a4_skew_torsion():
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    start = np.array([0.3, -0.4, 0.5])
    end = start + 2.0 * axis
    torque = 100.0
    load = {name: float(torque * value)
            for name, value in zip(("mx", "my", "mz"), axis, strict=True)}
    nodes = {"A": [float(value) for value in start],
             "B": [float(value) for value in end]}
    result = solve_document(single_member(
        nodes, member("A", "B", elements=4), {"A": dict(FIXED)}, {"B": load}))
    tip = result.displacement[6:12]
    expected = torque * 2.0 / (G * J)
    twist = float(tip[3:6] @ axis)
    assert abs(twist - expected) / expected <= 1e-9
    assert float(np.linalg.norm(tip[:3])) <= 1e-12
    assert float(np.linalg.norm(result.reactions[3:6] + torque * axis)) <= 1e-8 * torque


def l_frame(elements):
    doc = declaration()
    doc["model"] = {
        "nodes": {"A": [0, 0, 0], "B": [1.5, 0, 0], "C": [1.5, 1.5, 0]},
        "members": {"m1": member("A", "B", elements=elements),
                    "m2": member("B", "C", elements=elements)},
        "supports": {"A": dict(FIXED)},
    }
    doc["loads"] = {"nodal": {"C": {"fz": 1000.0}}}
    return doc


def test_a5_l_frame_coupling():
    length = 1.5
    force = 1000.0
    expected = force * (length**3 / (3 * E * IZ) + length**3 / (3 * E * IZ)
                        + length * length**2 / (G * J))
    for elements, threshold in ((1, 1e-9), (2, 1e-9), (4, 1e-9), (49, 1e-8)):
        doc = l_frame(elements)
        spec = validate_frame3d_model(doc)
        result = solve_frame3d(spec)
        assert abs(result.displacement[14] - expected) / expected <= threshold
        mesh, axes = _mesh(spec)
        stiffness = _assemble(spec, mesh, axes)
        imbalance = stiffness @ result.displacement - _nodal_force(spec, mesh)
        assert float(np.linalg.norm(imbalance[9:12])) <= 1e-8 * force * length
        assert result.relative_residual <= 1e-8


def skew_beam():
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    start = np.array([0.1, 0.2, 0.3])
    end = start + 2.0 * axis
    doc = declaration()
    doc["model"] = {
        "nodes": {"A": [float(value) for value in start],
                  "B": [float(value) for value in end]},
        "members": {"m": member("A", "B", elements=8)},
        "supports": {"A": {"ux": 0, "uy": 0, "uz": 0, "rx": 0},
                     "B": {"ux": 0, "uy": 0, "uz": 0}},
    }
    doc["loads"] = {"nodal": {}}
    return doc, axis, start


def consistent_transverse_force(spec, load):
    mesh, axes = _mesh(spec)
    force = np.zeros(mesh.dof_count)
    for name, _, left, right, length in mesh.segments:
        transform = np.kron(np.eye(4), np.asarray(axes[name][0]))
        shear = load * length / 2.0
        moment = load * length**2 / 12.0
        local = np.array([0.0, shear, 0.0, 0.0, 0.0, moment,
                          0.0, shear, 0.0, 0.0, 0.0, -moment])
        force[list(mesh.node_dofs[left]) + list(mesh.node_dofs[right])] += (
            transform.T @ local)
    return force


def test_a6_simply_supported_skew_beam():
    doc, axis, start = skew_beam()
    spec = validate_frame3d_model(doc)
    force = consistent_transverse_force(spec, 1000.0)
    result = _solve_frame3d(spec, nodal_force=force)
    mesh, _ = _mesh(spec)
    midpoint = start + axis
    mid = min(range(len(mesh.coordinates)),
              key=lambda index: float(np.linalg.norm(
                  np.asarray(mesh.coordinates[index]) - midpoint)))
    reference = np.array([0.0, 0.0, 1.0])
    ey = reference - float(reference @ axis) * axis
    ey = ey / np.linalg.norm(ey)
    measured = float(result.displacement[6 * mid:6 * mid + 3] @ ey)
    exact = 5.0 * 1000.0 * 2.0**4 / (384.0 * E * IZ)
    assert abs(measured - exact) / exact <= 1e-9
    assert result.relative_residual <= 1e-8


def test_a6_sine_series_reference():
    exact = 5.0 * 1000.0 * 2.0**4 / (384.0 * E * IZ)
    errors = []
    for terms in (1, 3, 5, 11):
        value = sum(4.0 * 1000.0 * 2.0**4
                    / (E * IZ * n**5 * math.pi**5) * math.sin(n * math.pi / 2.0)
                    for n in range(1, terms + 1, 2))
        errors.append(abs(value - exact) / exact)
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] <= 1e-4
    assert errors[0] == pytest.approx(3.86e-3, rel=1e-2)


def residual_model(kind):
    if kind in ("force", "moment"):
        nodes = {"A": [0, 0, 0], "B": [20, 0, 0]}
        members = {"m": member("A", "B", elements=99)}
        loads = {"B": {"fz": 1000.0} if kind == "force" else {"mz": 1000.0}}
    else:
        height = 10.0 if kind == "two_member" else 1.0
        nodes = {"A": [0, 0, 0], "B": [10, 0, 0], "C": [10, height, 0]}
        members = {"m1": member("A", "B", elements=49),
                   "m2": member("B", "C", elements=50)}
        loads = {"C": {"fz": 1000.0}}
    doc = declaration()
    doc["model"] = {"nodes": nodes, "members": members,
                    "supports": {"A": dict(FIXED)}}
    doc["loads"] = {"nodal": loads}
    return doc


@pytest.mark.parametrize("kind", ["force", "moment", "two_member"])
def test_a10_dense_residual_range(kind):
    result = solve_document(residual_model(kind))
    assert result.mesh.dof_count == 600
    assert result.relative_residual <= 1e-8
    assert result.backward_error <= 1e-12


def test_a10_extreme_length_ratio_is_rejected():
    with pytest.raises(StructureSolveError) as excinfo:
        solve_document(residual_model("ratio"))
    assert excinfo.value.code == "unstable_or_ill_conditioned"


def test_a10_sparse_backend_remeasures_the_gate():
    pytest.importorskip("scipy")
    from anf.backends.scipy import SparseSolve

    spec = validate_frame3d_model(residual_model("two_member"))
    dense = solve_frame3d(spec)
    backend = SparseSolve()
    sparse = _solve_frame3d(spec, sparse=backend)
    assert backend.metrics["backend"] == "scipy"
    assert sparse.relative_residual <= 1e-8
    assert sparse.backward_error <= 1e-12
    np.testing.assert_allclose(sparse.displacement, dense.displacement,
                               rtol=1e-8, atol=1e-10)


def test_a5_sparse_backend_remeasures_the_thin_margin():
    pytest.importorskip("scipy")
    from anf.backends.scipy import SparseSolve

    spec = validate_frame3d_model(l_frame(49))
    dense = solve_frame3d(spec)
    backend = SparseSolve()
    sparse = _solve_frame3d(spec, sparse=backend)
    assert sparse.relative_residual <= 1e-8
    assert backend.metrics["stiffness_nnz"] <= backend.metrics["dofs"] ** 2
    assert abs(sparse.displacement[14] - dense.displacement[14]) <= (
        1e-8 * abs(dense.displacement[14]))


def test_a12_symmetry_and_strain_energy():
    loads = {"fx": 1000.0, "fy": 500.0, "fz": 700.0, "mx": 100.0}
    doc = cantilever(4, loads={"tip": loads})
    spec = validate_frame3d_model(doc)
    result = solve_frame3d(spec)
    mesh, axes = _mesh(spec)
    stiffness = _assemble(spec, mesh, axes)
    assert np.array_equal(stiffness, stiffness.T)
    work = 0.5 * float(result.displacement @ _nodal_force(spec, mesh))
    assert result.strain_energy == pytest.approx(0.1448461218548571, rel=1e-12)
    assert abs(result.strain_energy - work) <= 1e-12 * work
    assert result.strain_energy > 0


def test_a13_prescribed_displacement_and_reactions():
    doc = single_member({"A": [0, 0, 0], "B": [2, 0, 0]},
                        member("A", "B", elements=1),
                        {"A": dict(FIXED), "B": {"ux": 1e-3}}, {})
    result = solve_document(doc)
    assert result.reactions[0] == pytest.approx(-2.1e6, rel=1e-12)
    assert result.reactions[6] == pytest.approx(2.1e6, rel=1e-12)
    assert result.strain_energy == pytest.approx(1050.0, rel=1e-12)
    assert np.allclose(result.displacement[7:12], 0.0, atol=1e-15)


def test_result_contract_and_context():
    spec = validate_frame3d_model(cantilever(4, loads={"tip": {"fz": 700.0}}))
    result = solve_frame3d(spec)
    assert result.mesh.dof_count == 30
    assert len(result.mesh.coordinates) == 5
    assert len(result.mesh.segments) == 4
    assert result.displacement.shape == (30,)
    assert result.reactions.shape == (30,)
    assert result.member_end_actions.shape == (1, 2, 6)
    assert result.member_end_rotations.shape == (1, 2, 3)
    assert len(result.dof_labels) == 30
    assert result.dof_labels[0] == ("input", "root", "ux")
    assert result.dof_labels[-1] == ("generated", "m", 3, "rz")
    assert result.input_hash == canonical_frame3d_input_hash(spec)
    assert set(result.versions) >= {"anf", "python", "numpy", "scipy"}
    assert np.all(result.reactions[6:] == 0.0)
    assert result.local_axes[0][0] == "m"
    assert result.local_axes[0][2]["fallback"] is False
    assert result.diagnostics == ()
    assert 0.0 <= result.relative_residual <= 1e-8
    assert 0.0 <= result.backward_error <= 1e-12


def test_input_hash_is_deterministic_and_load_sensitive():
    first = validate_frame3d_model(cantilever(4, loads={"tip": {"fz": 700.0}}))
    second = validate_frame3d_model(cantilever(4, loads={"tip": {"fz": 700.0}}))
    changed = validate_frame3d_model(cantilever(4, loads={"tip": {"fz": 701.0}}))
    assert canonical_frame3d_input_hash(first) == canonical_frame3d_input_hash(second)
    assert canonical_frame3d_input_hash(first) != canonical_frame3d_input_hash(changed)


def test_vertical_member_reports_axis_fallback():
    doc = single_member({"root": [0, 0, 0], "tip": [0, 0, 2]},
                        member("root", "tip", elements=4),
                        {"root": dict(FIXED)}, {"tip": {"fx": 100.0}})
    result = solve_document(doc)
    _, _, diagnostic = result.local_axes[0]
    assert diagnostic["fallback"] is True
    assert diagnostic["actual_reference"] == [0.0, 1.0, 0.0]
    assert np.all(np.isfinite(result.displacement))


def test_solve_requires_schema_1_7():
    with pytest.raises(ValueError):
        solve_frame3d(object())


def test_free_free_member_reports_mechanism():
    doc = cantilever(1)
    doc["model"]["supports"] = {}
    with pytest.raises(StructureSolveError) as excinfo:
        solve_document(doc)
    assert excinfo.value.code == "unstable_or_ill_conditioned"


def timoshenko_cantilever(length, elements):
    return single_member({"root": [0, 0, 0], "tip": [length, 0, 0]},
                         member("root", "tip", elements=elements,
                                theory="timoshenko"),
                         {"root": dict(FIXED)}, {"tip": {"fz": 1000.0}})


def test_a7_timoshenko_thick_and_slender():
    shear = 5.0 / 6.0
    for length in (1.0, 2.0, 20.0):
        euler = 1000.0 * length**3 / (3.0 * E * IZ)
        exact = euler * (1.0 + 3.0 * E * IZ / (shear * G * AREA * length**2))
        for elements in (1, 2, 4):
            result = solve_document(timoshenko_cantilever(length, elements))
            assert abs(result.displacement[8] - exact) / exact <= 1e-9
            assert result.relative_residual <= 1e-8
        ratio = exact / euler
        if length == 20.0:
            assert abs(ratio - 1.0) <= 1e-3
        if length == 1.0:
            assert ratio >= 1.02


def torsion_shaft(connection):
    diameter = 0.1
    area = math.pi * diameter**2 / 4.0
    inertia = math.pi * diameter**4 / 64.0
    torsion = 2.0 * inertia
    row = member("A", "B", elements=2)
    row["section"] = {"area": area, "iy": inertia, "iz": inertia,
                      "j": torsion, "ip": torsion}
    if connection is not None:
        row["end_connections"] = {"i": {"rx": connection}}
    return single_member({"A": [0, 0, 0], "B": [2, 0, 0]}, row,
                         {"A": dict(FIXED)}, {"B": {"mx": 100.0}}), torsion


def test_a9_torsion_spring_and_release():
    _, torsion = torsion_shaft(None)
    shaft = G * torsion / 2.0
    for ratio in (0.1, 1.0, 10.0, 1.0e6):
        spring = ratio * shaft
        doc, _ = torsion_shaft({"kind": "rotational_spring",
                                "stiffness": spring})
        result = solve_document(doc)
        expected = 100.0 * (1.0 / spring + 1.0 / shaft)
        assert abs(result.displacement[9] - expected) / expected <= 1e-9
        rod = float(result.member_end_rotations[0, 0, 0])
        node = float(result.displacement[3])
        moment = spring * (node - rod)
        assert abs(moment) == pytest.approx(100.0, rel=1e-9)
        assert abs(result.member_end_actions[0, 0, 3]) == pytest.approx(
            100.0, rel=1e-9)
        assert result.diagnostics == ()
    doc, _ = torsion_shaft({"kind": "release"})
    with pytest.raises(StructureSolveError) as excinfo:
        solve_document(doc)
    assert excinfo.value.code == "unstable_or_ill_conditioned"


def test_bending_spring_at_fixed_end():
    spring = 1.0e8
    doc = cantilever(4, loads={"tip": {"fz": 700.0}})
    doc["model"]["members"]["m"]["end_connections"] = {
        "i": {"rz": {"kind": "rotational_spring", "stiffness": spring}}}
    result = solve_document(doc)
    expected = 700.0 * 8.0 / (3.0 * E * IZ) + 700.0 * 4.0 / spring
    assert abs(result.displacement[8] - expected) / expected <= 1e-9
    rod = float(result.member_end_rotations[0, 0, 2])
    node = float(result.displacement[5])
    assert abs(spring * (node - rod)) == pytest.approx(1400.0, rel=1e-9)
    assert abs(result.member_end_actions[0, 0, 5]) == pytest.approx(
        1400.0, rel=1e-9)
    assert result.diagnostics == ()


def test_release_at_shared_node_keeps_moment_balance():
    doc = declaration()
    doc["model"] = {
        "nodes": {"A": [0, 0, 0], "B": [1, 0, 0], "C": [2, 0, 0]},
        "members": {
            "m1": member("A", "B", elements=4,
                         end_connections={"j": {"rz": {"kind": "release"}}}),
            "m2": member("B", "C", elements=4),
        },
        "supports": {"A": {"ux": 0, "uy": 0, "uz": 0, "rx": 0},
                     "B": {"uz": 0},
                     "C": {"uy": 0, "uz": 0}},
    }
    doc["loads"] = {"nodal": {"B": {"fz": -1000.0}}}
    result = solve_document(doc)
    assert result.diagnostics == ("released_dof:m1:j:rz",)
    assert abs(result.member_end_actions[0, 1, 5]) <= 1e-8 * 1000.0
    assert abs(result.member_end_actions[1, 0, 5]) <= 1e-8 * 1000.0
    assert result.relative_residual <= 1e-8


def torsion_frequency(section, elements):
    scipy_linalg = pytest.importorskip("scipy.linalg")
    row = member("A", "B", elements=elements)
    row["section"] = dict(section)
    row["density"] = 7850.0
    doc = single_member({"A": [0, 0, 0], "B": [1, 0, 0]}, row,
                        {"A": dict(FIXED)}, {})
    spec = validate_frame3d_model(doc)
    mesh, axes = _mesh(spec)
    stiffness = _assemble(spec, mesh, axes)
    mass = _assemble_mass(spec, mesh, axes)
    free = [6 * index + 3 for index in range(1, len(mesh.coordinates))]
    values = scipy_linalg.eigh(stiffness[np.ix_(free, free)],
                               mass[np.ix_(free, free)], eigvals_only=True)
    return math.sqrt(float(values[0])) / (2.0 * math.pi)


def test_a8_torsion_frequency_and_j_ip_separation():
    diameter = 0.1
    circle = {"area": math.pi * diameter**2 / 4.0,
              "iy": math.pi * diameter**4 / 64.0,
              "iz": math.pi * diameter**4 / 64.0,
              "j": math.pi * diameter**4 / 32.0,
              "ip": math.pi * diameter**4 / 32.0}
    exact = math.sqrt(G * circle["j"] / (7850.0 * circle["ip"])) / 4.0
    circle_errors = []
    for elements in (1, 2, 4, 8, 16):
        error = abs(torsion_frequency(circle, elements) - exact) / exact
        circle_errors.append(error)
    assert circle_errors == sorted(circle_errors, reverse=True)
    assert circle_errors[-1] <= 1e-3

    rectangle = {"area": AREA, "iy": IY, "iz": IZ, "j": J, "ip": IP}
    expected = math.sqrt(G * J / (7850.0 * IP)) / 4.0
    assert expected == pytest.approx(594.499530, rel=1e-9)
    assert abs(torsion_frequency(rectangle, 8) - expected) / expected == pytest.approx(
        1.607e-3, rel=1e-2)
    assert abs(torsion_frequency(rectangle, 16) - expected) / expected <= 1e-3

    stiffness = frame3d_local(E, G, AREA, IY, IZ, J, 1.0)
    stiffness_j = frame3d_local(E, G, AREA, IY, IZ, 1.1 * J, 1.0)
    mass = frame3d_mass(7850.0, AREA, 1.0, IP)
    mass_ip = frame3d_mass(7850.0, AREA, 1.0, 1.1 * IP)
    assert (np.linalg.norm(stiffness_j - stiffness)
            / np.linalg.norm(stiffness)) == pytest.approx(8.796e-5, rel=1e-2)
    assert (np.linalg.norm(mass_ip - mass)
            / np.linalg.norm(mass)) == pytest.approx(2.282e-4, rel=1e-2)
    assert "polar" not in inspect.signature(frame3d_local).parameters
    assert "torsion" not in inspect.signature(frame3d_mass).parameters


def test_a11_schur_condensation_algebra():
    rng = np.random.default_rng(20261204)
    basis = rng.normal(size=(12, 12))
    stiffness = basis @ basis.T + 12.0 * np.eye(12)
    cases = (("spring", (3, 5, 9), (2.0e6, 5.0e6, 1.0e6), True),
             ("release", (3, 5, 9), (0.0, 0.0, 0.0), False),
             ("rigid", (), (), False))
    for name, connected, springs, use_node_load in cases:
        connected = tuple(sorted(connected))
        springs = tuple(springs)
        member_force = rng.normal(size=12)
        node_force = (rng.normal(size=len(connected)) if use_node_load
                      else np.zeros(len(connected)))
        matrix, force = _condense_local(stiffness, connected, springs,
                                        member_force, node_force)
        if not connected:
            assert np.array_equal(matrix, stiffness)
            assert np.array_equal(force, member_force)
            continue
        rigid = [index for index in range(12) if index not in connected]
        order = rigid + list(connected)
        spring = np.diag(springs)
        size = 12 + len(connected)
        augmented = np.zeros((size, size))
        augmented[:12, :12] = stiffness
        for index, dof in enumerate(connected):
            value = springs[index]
            augmented[dof, dof] += value
            augmented[12 + index, 12 + index] += value
            augmented[dof, 12 + index] -= value
            augmented[12 + index, dof] -= value
        retained = rigid + [12 + index for index in range(len(connected))]
        direct = augmented[np.ix_(retained, retained)] - (
            augmented[np.ix_(retained, list(connected))]
            @ np.linalg.solve(augmented[np.ix_(list(connected), list(connected))],
                              augmented[np.ix_(list(connected), retained)]))
        assert (np.linalg.norm(matrix[np.ix_(order, order)] - direct)
                / np.linalg.norm(direct)) <= 1e-12
        assert (np.linalg.norm(matrix - matrix.T)
                / np.linalg.norm(matrix)) <= 1e-12
        assert np.linalg.matrix_rank(matrix) == (9 if name == "release" else 12)
        if name == "release":
            continue
        solution = np.linalg.solve(augmented,
                                   np.concatenate((member_force, node_force)))
        condensed = np.linalg.solve(matrix, force)
        assert (np.linalg.norm(condensed[order] - solution[retained])
                / np.linalg.norm(solution[retained])) <= 1e-9
        node_local = np.zeros(12)
        node_local[rigid] = solution[retained][:len(rigid)]
        node_local[list(connected)] = solution[retained][len(rigid):]
        rod, _, _ = _rod_displacement(stiffness, connected, springs, node_local,
                                      member_force)
        assert (np.linalg.norm(rod[list(connected)] - solution[list(connected)])
                / np.linalg.norm(solution[list(connected)])) <= 1e-9
