"""Element-level checks and schema 1.7 validation for spatial frames."""

from copy import deepcopy
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf.elements import Frame3D
from anf.elements.frame3d import (DOF, REFERENCE_TOLERANCE, frame3d_local,
                                  frame3d_mass, local_basis)
from anf.model import ModelValidationError, validate_frame3d_model
from anf.sections import Section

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


def test_local_stiffness_rejects_timoshenko_until_enabled():
    with pytest.raises(ValueError):
        frame3d_local(E, G, AREA, IY, IZ, J, LENGTH, theory="timoshenko")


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


def test_declaration_rejects_unenabled_timoshenko():
    doc = declaration()
    doc["model"]["members"]["beam"]["theory"] = "timoshenko"
    error(doc, "unsupported_theory", "/model/members/beam/theory")
    doc["model"]["members"]["beam"]["theory"] = "spectral"
    error(doc, "unsupported_theory", "/model/members/beam/theory")


def test_declaration_rejects_unsupported_loads():
    for key in ("uniform_transverse", "member_line", "self_weight"):
        doc = declaration()
        doc["loads"][key] = {}
        error(doc, "unsupported_load", f"/loads/{key}")


def test_declaration_rejects_end_connections_until_enabled():
    doc = declaration()
    doc["model"]["members"]["beam"]["end_connections"] = {
        "i": {"rx": {"kind": "release"}}}
    error(doc, "unsupported_connection",
          "/model/members/beam/end_connections")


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


def test_validated_spec_is_immutable():
    spec = validate_frame3d_model(declaration())
    with pytest.raises(TypeError):
        spec.model["nodes"]["root"] = (9.0, 9.0, 9.0)
    assert deepcopy(spec.to_dict())["problem_type"] == "spatial_structure"


def test_doflabel_order_is_the_element_order():
    assert DOF == ("ux", "uy", "uz", "rx", "ry", "rz")
    assert REFERENCE_TOLERANCE == 1e-8
