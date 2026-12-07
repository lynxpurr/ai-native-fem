"""ANF-015 PR B: the constraint layer, condensation and schema 1.10.

The anchors follow the accepted design record with the thresholds frozen in
its section 10 and the frozen design vectors: S1 the six tie rows (binary
exact), S3 the free tied system's exactly six rigid modes, S4 the
condensation against an explicit Lagrange saddle point, S5 the interface
identities, S6 the zero-rib degeneration against the released schema 1.8
path, plus the expressibility family, the 28-case negative battery, the
input hash and the construction-time layout rejection (CP4). PR C adds the
public entry and the Ritz reference anchors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from anf.assembly import DenseAssembly
from anf.constraints import BEAM_DOFS_PER_NODE, MPCConstraint, RigidOffset
from anf.coupling import (
    InterfaceReport,
    StiffenedPlate,
    _beam_global,
    _rib_geometry,
    _rib_members,
    _solve_stiffened,
    _stiffened_layout,
    assemble_coupled_structure,
)
from anf.fields import (
    DOFS,
    DOFS_PER_NODE,
    MEMBRANE_DOFS,
    PLATE_DOFS,
    _blocks,
    _material,
    solve_flat_field,
)
from anf.materials import PlaneStressMaterial
from anf.model import (
    ModelValidationError,
    canonical_stiffened_plate_input_hash,
    validate_stiffened_plate_model,
)

ROOT = Path(__file__).resolve().parents[1]

# The frozen numerical case of the design record: a 60 mm x 10 mm rectangular
# rib section whose iy is a user-given value about 200x the rectangle's own
# lateral inertia - a numerical case, not a material promise.
PLATE_LX = PLATE_LY = 1.0
PLATE_T = 0.01
PRESSURE = 1000.0
SHEAR_FACTOR = 5.0 / 6.0
E_ISO, NU_ISO = 210.0e9, 0.3
RIB_SECTION = {"area": 6.0e-4, "iy": 1.0e-9, "iz": 1.8e-7, "j": 1.8e-8,
               "ip": 1.85e-7}
RIB_E, RIB_NU = 210.0e9, 0.3
ECC = 0.02
ORTHO_MATERIAL = {"kind": "orthotropic", "young_modulus_1": 140.0e9,
                  "young_modulus_2": 9.0e9, "poisson_ratio_12": 0.3,
                  "shear_modulus_12": 4.6e9}


def stiffener(axis="x", line=6, **overrides):
    row = {"axis": axis, "line": line, "eccentricity": ECC,
           "section": dict(RIB_SECTION), "young_modulus": RIB_E,
           "poisson_ratio": RIB_NU, "theory": "timoshenko"}
    row.update(overrides)
    return row


def declaration(nx=12, ny=12, ribs=(("x", 6),), formulation="mitc4_rectangle",
                material=None, pressure=PRESSURE, stiffener_override=None):
    doc = {
        "schema_version": "1.10",
        "problem_type": "stiffened_plate",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {
            "lx": PLATE_LX, "ly": PLATE_LY, "nx": nx, "ny": ny,
            "thickness": PLATE_T,
            "material": material or {"kind": "isotropic", "young_modulus": E_ISO,
                                      "poisson_ratio": NU_ISO},
            "formulation": formulation,
            "shear_factor": SHEAR_FACTOR,
            "stiffeners": [stiffener(axis, line) for axis, line in ribs],
        },
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
                     "prescribed": {}},
        "loads": {"nodal": {}, "pressure": pressure},
        "analysis": {"type": "static"},
    }
    if stiffener_override is not None:
        doc["model"]["stiffeners"][0].update(stiffener_override)
    return doc


# ---------------------------------------------------------------------------
# MPCConstraint: the generic block
# ---------------------------------------------------------------------------

def test_mpc_constraint_applies_and_condenses_the_slave_block():
    constraint = MPCConstraint((0, 1), np.array([[1.0, -2.0], [0.5, 1.0]]))
    assert constraint.slave_count == 2
    beam = np.array([[4.0, 0.0], [0.0, 9.0]])
    assert np.array_equal(constraint.apply([3.0, 7.0]),
                          constraint.rows @ np.array([3.0, 7.0]))
    assert np.array_equal(constraint.condense(beam),
                          constraint.rows.T @ beam @ constraint.rows)


@pytest.mark.parametrize("masters,rows", [
    ((0,), np.ones((2, 3))),
    ((0, 0), np.eye(2)),
    ((0, 1), np.array([[1.0], [float("nan")]])),
])
def test_mpc_constraint_rejects_malformed_blocks(masters, rows):
    with pytest.raises(ValueError):
        MPCConstraint(masters, rows)


# ---------------------------------------------------------------------------
# S1: the six tie rows are exact (binary-exact analytic inputs)
# ---------------------------------------------------------------------------

def _s1_plate_field(nx, ny, line, e):
    """The frozen S1 binary-exact plate field of the design vectors."""
    width = nx + 1
    field = np.zeros(DOFS_PER_NODE * (nx + 1) * (ny + 1))
    p_dof = lambda i, j, name: DOFS_PER_NODE * (j * width + i) + DOFS.index(name)
    # beam node k=0 sits at the plate node (i=0, j=line); the stitch at k=0
    # uses the forward pair (i=1, j=line) - (i=0, j=line)
    p0, p1 = (0, line), (1, line)
    field[p_dof(*p0, "u")] = 0.125
    field[p_dof(*p0, "v")] = 0.25
    field[p_dof(*p0, "w")] = 0.0625
    field[p_dof(*p0, "beta_x")] = 0.5
    field[p_dof(*p0, "beta_y")] = -0.5
    field[p_dof(*p1, "v")] = 0.75
    field[p_dof(*p1, "beta_y")] = 0.5
    return field


def test_s1_x_rib_rows_are_binary_exact():
    nx = ny = 8
    line, e = 4, 0.03125
    offset = RigidOffset(nx, ny, PLATE_LX, PLATE_LY, "x", line, e)
    beam = offset.constraint.apply(_s1_plate_field(nx, ny, line, e))
    expected = np.array([0.125 - e * 0.5, 0.25 - e * (-0.5), 0.0625, -0.5, -0.5,
                         ((0.75 - e * 0.5) - (0.25 - e * (-0.5))) / (PLATE_LX / nx)])
    assert np.array_equal(beam[:6], expected)
    # the last node's stitch partners carry zeros: its whole block vanishes
    assert float(np.max(np.abs(
        beam[BEAM_DOFS_PER_NODE * (offset.beam_node_count - 1):]))) == 0.0


def test_s1_y_rib_stitch_is_minus_the_eccentric_line_slope():
    nx = ny = 8
    e = 0.03125
    offset = RigidOffset(nx, ny, PLATE_LX, PLATE_LY, "y", 3, e)
    width = nx + 1
    field = np.zeros(DOFS_PER_NODE * (nx + 1) * (ny + 1))
    q_dof = lambda i, j, name: DOFS_PER_NODE * (j * width + i) + DOFS.index(name)
    # y-rib column i=3: the stitch at k=0 pairs the mesh rows j=1 and j=0
    field[q_dof(3, 0, "u")] = 0.125
    field[q_dof(3, 0, "beta_x")] = 0.5
    field[q_dof(3, 1, "u")] = 0.625
    field[q_dof(3, 1, "beta_x")] = -0.5
    beam = offset.constraint.apply(field)
    expected = -((0.625 - e * (-0.5)) - (0.125 - e * 0.5)) / (PLATE_LY / ny)
    assert float(np.max(np.abs(beam[5] - expected))) == 0.0


def test_s1_zero_eccentricity_is_the_identity_pattern():
    offset = RigidOffset(8, 8, PLATE_LX, PLATE_LY, "x", 4, 0.0)
    rows = offset.constraint.rows
    # frozen 7: the arm and rotation rows carry five unit entries and the
    # stitch the two outer slopes; the +-e*outer entries are +-0.0
    assert int(np.count_nonzero(rows[:6])) == 7


# ---------------------------------------------------------------------------
# S3: the free tied system has exactly the six plate rigid modes
# ---------------------------------------------------------------------------

def test_s3_free_tied_system_has_exactly_six_rigid_modes():
    spec = validate_stiffened_plate_model(declaration(8, 8))
    parameters = spec.model
    material = _material(parameters["material"])
    layout = _stiffened_layout(parameters)
    _, _, _, _, membrane, plate, _ = _blocks(parameters, material)
    assembly = DenseAssembly(layout.dof_count)
    for nodes in layout.elements():
        membrane_dofs = np.array([DOFS_PER_NODE * node + k
                                  for node in nodes for k in MEMBRANE_DOFS])
        plate_dofs = np.array([DOFS_PER_NODE * node + k
                               for node in nodes for k in PLATE_DOFS])
        assembly.add(membrane_dofs, membrane)
        assembly.add(plate_dofs, plate)
    geometry = _rib_geometry(parameters, parameters["stiffeners"][0])
    assembly.add(geometry.offset.constraint.master_indices(),
                 geometry.offset.constraint.condense(geometry.beam_global))
    eigenvalues = np.linalg.eigvalsh(assembly.finish())
    limit = 64 * np.finfo(float).eps * eigenvalues[-1]
    assert int(np.sum(eigenvalues <= limit)) == 6
    assert eigenvalues[6] / eigenvalues[-1] >= 1.0e-8      # frozen 1.42e-7


# ---------------------------------------------------------------------------
# S4: the condensation against an explicit Lagrange saddle point
# ---------------------------------------------------------------------------

def test_s4_condensed_solve_matches_the_lagrange_saddle_point():
    spec = validate_stiffened_plate_model(declaration(6, 6, ribs=(("x", 3),)))
    result = _solve_stiffened(spec.model, spec.supports, spec.loads)
    pure = _solve_stiffened({**spec.model, "stiffeners": []}, spec.supports, spec.loads)
    geometry = _rib_geometry(spec.model, spec.model["stiffeners"][0])
    tie = geometry.offset.constraint
    nb = geometry.offset.beam_node_count
    free, fixed = result.free, result.fixed
    n_free, n_beam = len(free), BEAM_DOFS_PER_NODE * nb
    masters = tie.master_indices()
    free_mask = np.isin(masters, free)
    fixed_mask = np.isin(masters, fixed)
    # scatter the compact tie into the full free plate layout (both ascend)
    positions = np.nonzero(np.isin(free, masters))[0]
    tie_free = np.zeros((n_beam, n_free))
    tie_free[:, positions] = tie.rows[:, free_mask]
    saddle = np.zeros((n_free + 2 * n_beam,) * 2)
    saddle[:n_free, :n_free] = pure.matrix[np.ix_(free, free)]
    saddle[n_free:n_free + n_beam, n_free:n_free + n_beam] = geometry.beam_global
    saddle[:n_free, n_free + n_beam:] = -tie_free.T
    saddle[n_free:n_free + n_beam, n_free + n_beam:] = np.eye(n_beam)
    saddle[n_free + n_beam:, :n_free] = -tie_free
    saddle[n_free + n_beam:, n_free:n_free + n_beam] = np.eye(n_beam)
    rhs = np.zeros(n_free + 2 * n_beam)
    rhs[:n_free] = result.force[free]
    rhs[n_free + n_beam:] = (tie.rows[:, fixed_mask]
                            @ result.prescribed[masters[fixed_mask]])
    saddle_solution = np.linalg.solve(saddle, rhs)
    condensed = result.displacement[free]
    gap = saddle_solution[:n_free] - condensed
    assert float(np.max(np.abs(gap)) / np.max(np.abs(condensed))) <= 1.0e-10
    assert result.relative_residual <= 1e-8


# ---------------------------------------------------------------------------
# S5: the interface identities of the tie
# ---------------------------------------------------------------------------

def test_s5_interface_identities_of_the_tie():
    spec = validate_stiffened_plate_model(declaration(12, 12))
    result = _solve_stiffened(spec.model, spec.supports, spec.loads)
    geometry = _rib_geometry(spec.model, spec.model["stiffeners"][0])
    nb = geometry.offset.beam_node_count
    report = result.recovery[0]
    assert isinstance(report, InterfaceReport)
    assert report.member_count == nb - 1

    # reconstruction from masters is the exact identity (the same expression)
    reconstructed = geometry.offset.constraint.apply(result.displacement)
    assert np.array_equal(reconstructed, report.beam_displacement.reshape(-1))

    # tie force rows equal the attached members' end-action rows on the dofs
    node = nb // 2
    beam_u = report.beam_displacement
    force_rows = geometry.beam_global[BEAM_DOFS_PER_NODE * node:
                                       BEAM_DOFS_PER_NODE * node + 6] @ beam_u.reshape(-1)
    independent = np.zeros(6)
    for member_index, member in enumerate(geometry.members):
        if member_index == node:
            end = 0
        elif member_index == node - 1:
            end = 1
        else:
            continue
        vector = beam_u[member_index:member_index + 2].reshape(-1)
        independent += member.stiffness()[
            BEAM_DOFS_PER_NODE * end:BEAM_DOFS_PER_NODE * end + 6] @ vector
    assert float(np.max(np.abs(force_rows - independent))) <= 1.0e-10   # frozen 3.64e-12 N
    assert float(np.linalg.norm(force_rows)) >= 1.0                       # frozen 15.33 N
    assert float(np.max(np.abs(report.end_actions))) >= 1.0e2             # frozen 1426 N

    # drilling of the symmetric anchor case is a structural zero (rad)
    assert float(np.max(np.abs(beam_u[:, 5]))) <= 1.0e-14                # frozen 6.78e-17
    assert result.relative_residual <= 1e-8


# ---------------------------------------------------------------------------
# S6: the zero-rib degeneration is bit-identical to the schema 1.8 path
# ---------------------------------------------------------------------------

def _flat_document(nx, ny):
    return {
        "schema_version": "1.8",
        "problem_type": "flat_plate_field",
        "units": {"length": "m", "force": "N", "stress": "Pa"},
        "model": {"lx": PLATE_LX, "ly": PLATE_LY, "nx": nx, "ny": ny,
                  "thickness": PLATE_T,
                  "material": {"kind": "isotropic", "young_modulus": E_ISO,
                               "poisson_ratio": NU_ISO},
                  "formulation": "mitc4_rectangle", "shear_factor": SHEAR_FACTOR},
        "supports": {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
                     "prescribed": {}},
        "loads": {"nodal": {}, "pressure": PRESSURE},
        "analysis": {"type": "static"},
    }


def test_s6_zero_rib_degeneration_is_bitwise_against_the_1_8_path():
    spec = validate_stiffened_plate_model(declaration(8, 8))
    stiffened = _solve_stiffened({**spec.model, "stiffeners": []}, spec.supports,
                                 spec.loads)
    public = solve_flat_field(_flat_document(8, 8))
    assert np.array_equal(stiffened.displacement, public.displacement)
    assert np.array_equal(stiffened.reactions, public.reactions)
    assert stiffened.strain_energy == public.strain_energy
    assert stiffened.relative_residual == public.relative_residual
    assert stiffened.recovery == ()
    assert stiffened.relative_residual <= 1e-8


# ---------------------------------------------------------------------------
# Schema 1.10: normalization, defaults, the input hash and CP4
# ---------------------------------------------------------------------------

def test_stiffened_declaration_normalizes_and_hashes():
    doc = declaration()
    spec = validate_stiffened_plate_model(doc)
    assert spec.schema_version == "1.10"
    assert spec.problem_type == "stiffened_plate"
    rib = spec.model["stiffeners"][0]
    assert rib["axis"] == "x"
    assert rib["line"] == 6
    assert rib["eccentricity"] == ECC
    assert rib["section"]["iy"] == RIB_SECTION["iy"]
    assert rib["theory"] == "timoshenko"
    assert rib["shear_correction"] is None
    assert spec.model["material"]["kind"] == "isotropic"
    assert spec.model["nx"] * spec.model["ny"] == 144
    digest = canonical_stiffened_plate_input_hash(doc)
    assert digest == canonical_stiffened_plate_input_hash(doc)
    assert len(digest) == 64


def test_stiffened_hash_is_sensitive_to_every_rib_parameter():
    base = canonical_stiffened_plate_input_hash(declaration())
    variants = [
        declaration(ribs=(("x", 5),)),
        declaration(ribs=(("y", 6),)),
        declaration(stiffener_override={"eccentricity": -ECC}),
        declaration(stiffener_override={"young_modulus": 211.0e9}),
        declaration(stiffener_override={"poisson_ratio": 0.29}),
        declaration(stiffener_override={"theory": "euler"}),
        declaration(stiffener_override={"shear_correction": 0.9}),
        declaration(stiffener_override={"section": {**RIB_SECTION, "iy": 2.0e-9}}),
    ]
    assert all(canonical_stiffened_plate_input_hash(doc) != base for doc in variants)


def test_stiffened_defaults_the_formulation_shear_factor_and_theory():
    doc = declaration()
    del doc["model"]["formulation"]
    del doc["model"]["shear_factor"]
    del doc["model"]["stiffeners"][0]["theory"]
    spec = validate_stiffened_plate_model(doc)
    assert spec.model["formulation"] == "q4_full"
    assert spec.model["shear_factor"] == 5.0 / 6.0
    assert spec.model["stiffeners"][0]["theory"] == "timoshenko"


def test_s15_anchor_declarations_are_expressible():
    # the frozen expressibility family of the design vectors: three-e,
    # off-centre, orthotropic and the 1800-DOF two-rib scale case
    docs = {
        "three_e": declaration(12, 12, (("x", 6),)),
        "offcentre": declaration(12, 12, (("x", 4),)),
        "orthotropic": declaration(12, 12, (("x", 6),), material=ORTHO_MATERIAL),
        "scale": declaration(19, 17, (("x", 6), ("x", 12)), formulation="q4_full"),
    }
    specs = {label: validate_stiffened_plate_model(doc) for label, doc in docs.items()}
    assert DOFS_PER_NODE * 20 * 18 == 1800
    assert specs["scale"].model["nx"] == 19
    assert [rib["line"] for rib in specs["scale"].model["stiffeners"]] == [6, 12]
    assert specs["orthotropic"].model["material"]["kind"] == "orthotropic"


@pytest.mark.parametrize("label,mutate,code,path", [
    ("unknown_model_field", lambda d: d["model"].update(bad_field=1),
     "unknown_field", "/model/bad_field"),
    ("schema_1_9", lambda d: d.update(schema_version="1.9"),
     "unsupported_schema", "/schema_version"),
    ("problem_type", lambda d: d.update(problem_type="flat_plate_field"),
     "unsupported_problem", "/problem_type"),
    ("laminate_material", lambda d: d["model"]["material"].update(kind="laminate"),
     "unsupported_material", "/model/material/kind"),
    ("negative_lx", lambda d: d["model"].update(lx=-1.0),
     "invalid_value", "/model/lx"),
    ("nx_below_two", lambda d: d["model"].update(nx=1),
     "invalid_value", "/model/nx"),
    ("mesh_size_limit", lambda d: d["model"].update(nx=18, ny=20),
     "size_limit", "/model"),
    ("stiffener_cap", lambda d: d["model"].update(
        stiffeners=[dict(d["model"]["stiffeners"][0], line=index) for index in range(17)]),
     "size_limit", "/model/stiffeners"),
    ("axis", lambda d: d["model"]["stiffeners"][0].update(axis="z"),
     "invalid_value", "/model/stiffeners/0/axis"),
    ("line_out_of_mesh", lambda d: d["model"]["stiffeners"][0].update(line=13),
     "invalid_value", "/model/stiffeners/0/line"),
    ("duplicate_line", lambda d: d["model"]["stiffeners"].append(
        dict(d["model"]["stiffeners"][0])), "invalid_value", "/model/stiffeners"),
    ("crossing_direction", lambda d: d["model"]["stiffeners"].append(
        dict(d["model"]["stiffeners"][0], axis="y", line=6)),
     "unsupported_constraint", "/model/stiffeners"),
    ("eccentricity_nan", lambda d: d["model"]["stiffeners"][0].update(
        eccentricity=float("nan")), "invalid_value", "/model/stiffeners/0/eccentricity"),
    ("section_iy_negative", lambda d: d["model"]["stiffeners"][0]["section"].update(
        iy=-1.0e-9), "invalid_value", "/model/stiffeners/0/section/iy"),
    ("section_ip_missing",
     lambda d: d["model"]["stiffeners"][0]["section"].pop("ip"),
     "missing_field", "/model/stiffeners/0/section/ip"),
    ("poisson_half", lambda d: d["model"]["stiffeners"][0].update(poisson_ratio=0.5),
     "invalid_value", "/model/stiffeners/0/poisson_ratio"),
    ("shear_with_euler",
     lambda d: d["model"]["stiffeners"][0].update(shear_correction=0.5, theory="euler"),
     "invalid_value", "/model/stiffeners/0/shear_correction"),
    ("formulation", lambda d: d["model"].update(formulation="mitc4_general"),
     "unsupported_formulation", "/model/formulation"),
    ("axis_angle_180", lambda d: d["model"]["material"].update(axis_angle_deg=180.0),
     "invalid_value", "/model/material/axis_angle_deg"),
    ("mitc4_clamped", lambda d: d["supports"].update(bending="clamped"),
     "unsupported_support", "/supports/bending"),
    ("prescribed_overlap", lambda d: d["supports"].update(
        prescribed={"39": {"u": 0.5}}), "invalid_value", "/supports/prescribed/39/u"),
    ("nodal_out_of_mesh", lambda d: d["loads"].update(
        nodal={"999": {"force": [1.0, 0.0, 0.0]}}), "invalid_value", "/loads/nodal/999"),
    # the mirror battery expected invalid_value here; the product _number
    # helper reports the more precise invalid_type for a non-numeric payload
    ("pressure_string", lambda d: d["loads"].update(pressure="high"),
     "invalid_type", "/loads/pressure"),
    ("analysis_modal", lambda d: d["analysis"].update(type="modal"),
     "unsupported_analysis", "/analysis/type"),
    ("non_si_units", lambda d: d.update(units={"length": "mm", "force": "N",
                                               "stress": "Pa"}),
     "unsupported_unit", "/units/length"),
    ("stiffeners_missing", lambda d: d["model"].pop("stiffeners"),
     "missing_field", "/model/stiffeners"),
    ("stiffeners_empty", lambda d: d["model"].update(stiffeners=[]),
     "invalid_value", "/model/stiffeners"),
    ("orientation_not_a_1_10_field", lambda d: d["model"].update(
        orientation={"origin": [0.0, 0.0, 0.0]}), "unknown_field", "/model/orientation"),
])
def test_s15_negative_battery(label, mutate, code, path):
    doc = declaration()
    mutate(doc)
    with pytest.raises(ModelValidationError) as info:
        validate_stiffened_plate_model(doc)
    assert info.value.code == code, label
    assert info.value.path == path, label


def test_rigid_offset_rejects_offmesh_and_nonfinite_input():
    # CP4: the product constructs the interface in the identity field basis
    # and rejects an off-mesh line at construction time
    with pytest.raises(ValueError):
        RigidOffset(8, 8, PLATE_LX, PLATE_LY, "x", 9, ECC)    # x-rib line limited to ny
    with pytest.raises(ValueError):
        RigidOffset(8, 8, PLATE_LX, PLATE_LY, "y", 9, ECC)    # y-rib line limited to nx
    with pytest.raises(ValueError):
        RigidOffset(8, 8, PLATE_LX, PLATE_LY, "x", 4, float("nan"))
    with pytest.raises(ValueError):
        RigidOffset(8, 8, PLATE_LX, PLATE_LY, "z", 4, ECC)
    with pytest.raises(ValueError):
        RigidOffset(1, 8, PLATE_LX, PLATE_LY, "x", 4, ECC)


def test_internal_entry_rejects_conflicting_prescriptions():
    # node 39 = (i=0, j=3) of the 12x12 mesh: u is fixed by edge_fixed
    spec = validate_stiffened_plate_model(declaration(12, 12))
    supports = {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
                "prescribed": {"39": {"u": 0.5}}}
    with pytest.raises(ModelValidationError) as info:
        _solve_stiffened(spec.model, supports, spec.loads)
    assert info.value.code == "invalid_value"


def test_schema_file_and_packaging_inventory():
    schema_path = ROOT / "schemas" / "model-v1.10.json"
    manifest_path = ROOT / "MANIFEST.in"
    inventory_path = ROOT / ".github" / "workflows" / "release-files.json"
    if not (schema_path.exists() and manifest_path.exists()
            and inventory_path.exists()):
        pytest.skip("schemas and packaging inventory ship in the sdist only")
    payload = json.loads(schema_path.read_text())
    assert payload["properties"]["schema_version"]["const"] == "1.10"
    assert payload["properties"]["problem_type"]["const"] == "stiffened_plate"
    assert set(payload["required"]) == {
        "schema_version", "problem_type", "units", "model", "supports", "loads",
        "analysis"}
    assert payload["properties"]["model"]["required"] == [
        "lx", "ly", "thickness", "nx", "ny", "material", "stiffeners"]
    assert "orientation" not in payload["properties"]["model"]["properties"]
    assert "include schemas/model-v1.10.json" in manifest_path.read_text()
    inventory = json.loads(inventory_path.read_text())
    assert "schemas/model-v1.10.json" in inventory["source_distribution"]
    assert "tests/test_coupling.py" in inventory["source_distribution"]
    assert "anf/constraints.py" in inventory["package"]
    assert "anf/coupling.py" in inventory["package"]


# ---------------------------------------------------------------------------
# PR C: the public entry, the result contract and the parity
# ---------------------------------------------------------------------------

def test_result_contract_and_residual_helpers():
    doc = declaration()
    result = assemble_coupled_structure(doc)
    assert isinstance(result, StiffenedPlate)
    assert result.mesh.node_count == 169
    assert result.size == result.mesh.dof_count == 845
    assert result.dof_labels[5 * 84 + 3] == "node84/beta_x"
    assert result.verification_status == "solved_unverified"
    assert result.versions["anf"] and result.versions["numpy"]
    assert result.input_hash == canonical_stiffened_plate_input_hash(doc)
    assert len(result.recovery) == 1
    assert result.recovery[0].tie_force.shape == (13, 6)
    assert result.matrix.shape == (result.size,) * 2
    assert result.elements.shape == (144, 4)
    assert result.relative_residual <= 1e-8
    assert result.backward_error <= 1e-14        # frozen 1.27e-18
    assert result.scaled_residual <= 1e-8       # frozen 2.98e-12


def test_public_and_internal_entries_agree_and_hash_identically():
    doc = declaration()
    spec = validate_stiffened_plate_model(doc)
    internal = _solve_stiffened(spec.model, spec.supports, spec.loads)
    public = assemble_coupled_structure(doc)
    assert internal.input_hash == public.input_hash
    assert internal.input_hash == canonical_stiffened_plate_input_hash(spec)
    assert np.array_equal(internal.displacement, public.displacement)


def test_unstable_input_is_rejected_as_ill_conditioned():
    from anf.structures import StructureSolveError

    # prescribed_only leaves the membrane field unpinned: rigid modes remain
    doc = declaration()
    doc["supports"] = {"bending": "hard_simply_supported", "inplane_mount":
                       "prescribed_only", "prescribed": {}}
    with pytest.raises(StructureSolveError) as info:
        assemble_coupled_structure(doc)
    assert info.value.code == "unstable_or_ill_conditioned"


def test_the_coupled_assembly_is_bitwise_the_public_element_path():
    # the coupled matrix assembles the public membrane/plate blocks and the
    # public Frame3D member stiffness through the tie in the product's own
    # accumulation order: no element is reimplemented
    doc = declaration()
    spec = validate_stiffened_plate_model(doc)
    parameters = spec.model
    material = _material(parameters["material"])
    layout = _stiffened_layout(parameters)
    _, _, _, _, membrane, plate, _ = _blocks(parameters, material)
    matrix = np.zeros((layout.dof_count,) * 2)
    for nodes in layout.elements():
        membrane_dofs = np.array([DOFS_PER_NODE * node + k
                                  for node in nodes for k in MEMBRANE_DOFS])
        plate_dofs = np.array([DOFS_PER_NODE * node + k
                               for node in nodes for k in PLATE_DOFS])
        matrix[np.ix_(membrane_dofs, membrane_dofs)] += membrane
        matrix[np.ix_(plate_dofs, plate_dofs)] += plate
    for rib in parameters["stiffeners"]:
        offset = RigidOffset(parameters["nx"], parameters["ny"], parameters["lx"],
                             parameters["ly"], rib["axis"], rib["line"],
                             rib["eccentricity"])
        beam_global = _beam_global(_rib_members(parameters, rib),
                                   offset.beam_node_count)
        masters = offset.constraint.master_indices()
        matrix[np.ix_(masters, masters)] += offset.constraint.condense(beam_global)
    result = assemble_coupled_structure(doc)
    assert np.array_equal(matrix, result.matrix)


# ---------------------------------------------------------------------------
# PR C: the coupled Navier-Galerkin (Ritz) reference and the FE anchors
# ---------------------------------------------------------------------------
#
# The reference is a coupled FSDT Navier-Galerkin series with analytic 1D
# integral tables, derived in the design record and validated against the
# classic Kirchhoff SS-UDL centre coefficient BEFORE any FE anchor: it
# shares no discretisation code with the element path. Anchor meshes past
# the envelope caps (24x24 = 3125 DOFs) reach the solver through the
# internal entry with hand-built normalized inputs, exactly as the record
# requires.

RITZ_M = RITZ_N = 29


def _fundamental(k1, k2, length, st1, st2):
    """Analytic 1D integral of basis products over [0, L]; arrays broadcast."""
    if st1 == "s" and st2 == "s":
        return length / 2.0 * (k1 == k2)
    if st1 == "c" and st2 == "c":
        both_zero = (k1 == 0) & (k2 == 0)
        same_nonzero = (k1 == k2) & (k1 != 0)
        return np.where(both_zero, length, np.where(same_nonzero, length / 2.0, 0.0))
    ks = k1 if st1 == "s" else k2
    kc = k2 if st1 == "s" else k1
    first = (1.0 - np.cos((ks + kc) * math.pi)) / np.where(ks - kc != 0, ks + kc, 1)
    diff = ks - kc
    second = np.where(diff != 0, (1.0 - np.cos(diff * math.pi)) / np.where(
        diff != 0, diff, 1), 0.0)
    return length / (2.0 * math.pi) * (first + second)


def _tab(raw1, kmax1, raw2, kmax2, d1, d2, length):
    """Analytic 1D table of int b1^(d1)(k) b2^(d2)(k') dx over [0, L].

    Raw basis 's' = sin(k pi x/L) for k = 1..kmax; 'c' = cos for k = 0..kmax.
    Derivative amplitudes are analytic: s' = +(k pi/L) c, c' = -(k pi/L) s,
    s'' = -(k pi/L)^2 s, c'' = -(k pi/L)^2 c (so k = 0 rows vanish).
    """
    def basis_ks(raw, kmax):
        return np.arange(0, kmax + 1) if raw == "c" else np.arange(1, kmax + 1)

    k1 = basis_ks(raw1, kmax1).reshape(-1, 1).astype(float)
    k2 = basis_ks(raw2, kmax2).reshape(1, -1).astype(float)

    def amp(k, d, raw):
        if d == 0:
            return np.ones_like(k)
        if d == 1:
            return (k * math.pi / length) * (1.0 if raw == "s" else -1.0)
        return -(k * math.pi / length) ** 2 * np.ones_like(k)

    a1 = amp(k1, d1, raw1)
    a2 = amp(k2, d2, raw2)
    st1 = raw1 if d1 % 2 == 0 else ("c" if raw1 == "s" else "s")
    st2 = raw2 if d2 % 2 == 0 else ("c" if raw2 == "s" else "s")
    table = _fundamental(np.broadcast_to(k1, (k1.shape[0], k2.shape[1])),
                         np.broadcast_to(k2, (k1.shape[0], k2.shape[1])),
                         length, st1, st2)
    return a1 * table * a2


def _ritz_solve(a, b, t, qbar, g_trans, shear_factor, y0, e, rib, pressure,
                m_max, n_max, smeared=None):
    """Coupled FSDT Navier-Galerkin solve with one eccentric x-line rib.

    Series (essential BCs = the hard-simple + edge_fixed pattern):
        w, u, v = sin(m pi x/a) sin(n pi y/b),   m, n >= 1
        beta_x   = cos(m pi x/a) sin(n pi y/b), m >= 0, n >= 1
        beta_y   = sin(m pi x/a) cos(n pi y/b), m >= 1, n >= 0
    Rib terms (the continuum limit of the tie): axial EA*(d/dx (u - e
    beta_x))^2, vertical EI_z*(d/dx beta_x)^2, torsion GJ*(d/dx beta_y)^2,
    lateral EI_y*(d2/dx2 (v - e beta_y))^2 and rib shear kGA*(d/dx w -
    beta_x)^2 on the line y0. ``smeared`` = 0.0 gives the pure no-rib plate
    (the S0 classic anchor).
    """
    A3 = t * qbar
    D3 = t ** 3 / 12.0 * qbar
    if smeared is not None:
        D3 = D3.copy()
        D3[1, 1] += smeared
    As = shear_factor * g_trans * t

    nu_ = m_max * n_max
    nbx = (m_max + 1) * n_max
    nby = m_max * (n_max + 1)
    size = 3 * nu_ + nbx + nby
    iu, iv, iw = 0, nu_, 2 * nu_
    ibx, iby = 3 * nu_, 3 * nu_ + nbx
    K = np.zeros((size, size))
    kron = np.kron
    TX = lambda r1, d1, r2, d2: _tab(r1, m_max, r2, m_max, d1, d2, a)
    TY = lambda r1, d1, r2, d2: _tab(r1, n_max, r2, n_max, d1, d2, b)
    TXC = lambda d1, d2: _tab("c", m_max, "c", m_max, d1, d2, a)
    TYC = lambda d1, d2: _tab("c", n_max, "c", n_max, d1, d2, b)
    TXSC = lambda d1, d2: _tab("s", m_max, "c", m_max, d1, d2, a)
    TXCS = lambda d1, d2: _tab("c", m_max, "s", m_max, d1, d2, a)
    TYSC = lambda d1, d2: _tab("s", n_max, "c", n_max, d1, d2, b)
    TYCS = lambda d1, d2: _tab("c", n_max, "s", n_max, d1, d2, b)

    # ---- membrane: eps = [u,x, v,y, u,y + v,x] ----
    K[iu:iu + nu_, iu:iu + nu_] += A3[0, 0] * kron(TX("s", 1, "s", 1), TY("s", 0, "s", 0)) \
        + A3[2, 2] * kron(TX("s", 0, "s", 0), TY("s", 1, "s", 1))
    K[iv:iv + nu_, iv:iv + nu_] += A3[1, 1] * kron(TX("s", 0, "s", 0), TY("s", 1, "s", 1)) \
        + A3[2, 2] * kron(TX("s", 1, "s", 1), TY("s", 0, "s", 0))
    cross_uv = A3[0, 1] * kron(TX("s", 1, "s", 0), TY("s", 0, "s", 1)) \
        + A3[2, 2] * kron(TX("s", 0, "s", 1), TY("s", 1, "s", 0))
    K[iu:iu + nu_, iv:iv + nu_] += cross_uv
    K[iv:iv + nu_, iu:iu + nu_] += cross_uv.T

    # ---- bending: kappa = [bx,x, by,y, bx,y + by,x] ----
    K[ibx:ibx + nbx, ibx:ibx + nbx] += D3[0, 0] * kron(TXC(1, 1), TY("s", 0, "s", 0)) \
        + D3[2, 2] * kron(TXC(0, 0), TY("s", 1, "s", 1))
    K[iby:iby + nby, iby:iby + nby] += D3[1, 1] * kron(TX("s", 0, "s", 0), TYC(1, 1)) \
        + D3[2, 2] * kron(TX("s", 1, "s", 1), TYC(0, 0))
    cross_bxby = D3[0, 1] * kron(TXCS(1, 0), TYSC(0, 1)) \
        + D3[2, 2] * kron(TXCS(0, 1), TYSC(1, 0))
    K[ibx:ibx + nbx, iby:iby + nby] += cross_bxby
    K[iby:iby + nby, ibx:ibx + nbx] += cross_bxby.T

    # ---- transverse shear: gamma = [w,x - bx, w,y - by] ----
    K[iw:iw + nu_, iw:iw + nu_] += As * (kron(TX("s", 1, "s", 1), TY("s", 0, "s", 0))
                                         + kron(TX("s", 0, "s", 0), TY("s", 1, "s", 1)))
    K[iw:iw + nu_, ibx:ibx + nbx] += -As * kron(TXSC(1, 0), TY("s", 0, "s", 0))
    K[iw:iw + nu_, iby:iby + nby] += -As * kron(TX("s", 0, "s", 0), TYSC(1, 0))
    K[ibx:ibx + nbx, iw:iw + nu_] += -As * kron(TXCS(0, 1), TY("s", 0, "s", 0))
    K[iby:iby + nby, iw:iw + nu_] += -As * kron(TX("s", 0, "s", 0), TYCS(0, 1))
    K[ibx:ibx + nbx, ibx:ibx + nbx] += As * kron(TXC(0, 0), TY("s", 0, "s", 0))
    K[iby:iby + nby, iby:iby + nby] += As * kron(TX("s", 0, "s", 0), TYC(0, 0))

    # ---- pressure load ----
    f = np.zeros(size)
    ms = np.arange(1, m_max + 1)
    ns = np.arange(1, n_max + 1)
    int_x = a / (ms * math.pi) * (1.0 - np.cos(ms * math.pi))
    int_y = b / (ns * math.pi) * (1.0 - np.cos(ns * math.pi))
    f[iw:iw + nu_] = pressure * np.outer(int_x, int_y).reshape(-1)

    if smeared is None:
        # ---- rib line terms at y0 (x-rib) ----
        s_n = np.sin(ns * math.pi * y0 / b)                        # y of u, v, w, bx
        c_n = np.cos(np.arange(0, n_max + 1) * math.pi * y0 / b)   # y of by
        EA = rib["young_modulus"] * rib["area"]
        EIz = rib["young_modulus"] * rib["iz"]
        EIy = rib["young_modulus"] * rib["iy"]
        GJ = rib["young_modulus"] / (2.0 * (1.0 + rib["poisson_ratio"])) * rib["j"]
        outer_ss = np.outer(s_n, s_n)
        outer_cc = np.outer(c_n, c_n)
        outer_sc = np.outer(s_n, c_n)
        # axial: EA * (d/dx (u - e*bx))^2 on the line
        K[iu:iu + nu_, iu:iu + nu_] += EA * kron(TX("s", 1, "s", 1), outer_ss)
        cross_ua = -e * EA * kron(TXSC(1, 1), outer_ss)
        K[iu:iu + nu_, ibx:ibx + nbx] += cross_ua
        K[ibx:ibx + nbx, iu:iu + nu_] += cross_ua.T
        K[ibx:ibx + nbx, ibx:ibx + nbx] += (
            e * e * EA * kron(TXC(1, 1), outer_ss)
            + EIz * kron(TXC(1, 1), outer_ss))
        # torsion: GJ * (d/dx by)^2 on the line
        K[iby:iby + nby, iby:iby + nby] += GJ * kron(TX("s", 1, "s", 1), outer_cc)
        # lateral: EIy * (d2/dx2 (v - e*by))^2 on the line
        t22 = TX("s", 2, "s", 2)
        K[iv:iv + nu_, iv:iv + nu_] += EIy * kron(t22, outer_ss)
        cross_vl = -e * EIy * kron(t22, outer_sc)
        K[iv:iv + nu_, iby:iby + nby] += cross_vl
        K[iby:iby + nby, iv:iv + nu_] += cross_vl.T
        K[iby:iby + nby, iby:iby + nby] += e * e * EIy * kron(t22, outer_cc)
        # rib shear (the reference rib is timoshenko-only): k GA
        kga = rib["shear_correction"] * (
            rib["young_modulus"] / (2.0 * (1.0 + rib["poisson_ratio"]))) * rib["area"]
        K[iw:iw + nu_, iw:iw + nu_] += kga * kron(TX("s", 1, "s", 1), outer_ss)
        cross_wb = -kga * kron(TXSC(1, 0), outer_ss)
        K[iw:iw + nu_, ibx:ibx + nbx] += cross_wb
        K[ibx:ibx + nbx, iw:iw + nu_] += cross_wb.T
        K[ibx:ibx + nbx, ibx:ibx + nbx] += kga * kron(TXC(0, 0), outer_ss)

    coefficients = np.linalg.solve(K, f)
    w_coeff = coefficients[iw:iw + nu_].reshape(m_max, n_max)
    centre = float(sum(w_coeff[m - 1, n - 1] * math.sin(m * math.pi / 2.0)
                       * math.sin(n * math.pi / 2.0)
                       for m in ms for n in ns))
    return {"coefficients": coefficients, "centre_deflection": centre, "size": size}


def _ritz_for(line, ny, e, material=None, m_max=RITZ_M, n_max=RITZ_N, smeared=None):
    """The Ritz reference centre deflection of the x-rib anchor family."""
    material = material or PlaneStressMaterial.isotropic(E_ISO, NU_ISO)
    y0 = line * (PLATE_LY / ny)
    rib = {"area": RIB_SECTION["area"], "iz": RIB_SECTION["iz"],
           "iy": RIB_SECTION["iy"], "j": RIB_SECTION["j"],
           "young_modulus": RIB_E, "poisson_ratio": RIB_NU,
           "shear_correction": SHEAR_FACTOR}
    return _ritz_solve(PLATE_LX, PLATE_LY, PLATE_T, material.rotated_stiffness,
                       material.transverse_shear_modulus, SHEAR_FACTOR,
                       y0, e, rib, PRESSURE, m_max, n_max, smeared=smeared)


def _anchor_material(kind="isotropic"):
    """Normalized material block of the internal entry."""
    if kind == "isotropic":
        shear = E_ISO / (2.0 * (1.0 + NU_ISO))
        return {"kind": "isotropic", "young_modulus_1": E_ISO,
                "young_modulus_2": E_ISO, "poisson_ratio_12": NU_ISO,
                "shear_modulus_12": shear, "axis_angle_deg": 0.0,
                "transverse_shear_modulus": shear}
    return {"kind": "orthotropic", "young_modulus_1": ORTHO_MATERIAL["young_modulus_1"],
            "young_modulus_2": ORTHO_MATERIAL["young_modulus_2"],
            "poisson_ratio_12": ORTHO_MATERIAL["poisson_ratio_12"],
            "shear_modulus_12": ORTHO_MATERIAL["shear_modulus_12"],
            "axis_angle_deg": 0.0,
            "transverse_shear_modulus": ORTHO_MATERIAL["shear_modulus_12"]}


def _anchor_solve(nx, ny, axis, line, e, *, ortho=False,
                  formulation="mitc4_rectangle", theory="timoshenko"):
    """Solve one anchor case through the internal entry (hand-built inputs)."""
    parameters = {"lx": PLATE_LX, "ly": PLATE_LY, "nx": nx, "ny": ny,
                  "thickness": PLATE_T,
                  "material": _anchor_material("orthotropic" if ortho else "isotropic"),
                  "formulation": formulation, "shear_factor": SHEAR_FACTOR,
                  "stiffeners": [{"axis": axis, "line": line, "eccentricity": e,
                                  "section": dict(RIB_SECTION),
                                  "young_modulus": RIB_E, "poisson_ratio": RIB_NU,
                                  "theory": theory, "shear_correction": None}]}
    supports = {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
                "prescribed": {}}
    return _solve_stiffened(parameters, supports, {"nodal": {}, "pressure": PRESSURE})


def _anchor_centre(result, nx, ny):
    node = (ny // 2) * (nx + 1) + (nx // 2)
    return float(result.displacement[DOFS_PER_NODE * node + 2])


def _relative(value, reference):
    return abs(float(value) - float(reference)) / abs(float(reference))


def test_s0_classic_coefficient_of_the_ritz_machinery():
    # the closed Navier value 0.00406235*q*a^4/D; textbooks quote 0.00406.
    # This gate ran before any FE-vs-Ritz anchor was frozen: it caught two
    # integral-table bugs in the design phase.
    material = PlaneStressMaterial.isotropic(E_ISO, NU_ISO)
    ritz = _ritz_solve(PLATE_LX, PLATE_LY, PLATE_T, material.rotated_stiffness,
                       material.transverse_shear_modulus, SHEAR_FACTOR,
                       0.0, 0.0, None, PRESSURE, RITZ_M, RITZ_N, smeared=0.0)
    classic = 0.00406235 * PRESSURE * PLATE_LX ** 4 / (
        PLATE_T ** 3 / 12.0 * material.rotated_stiffness[0, 0])
    assert _relative(ritz["centre_deflection"], classic) <= 1.0e-3   # frozen +5.19e-4


def test_s2_e_mirror_is_an_exact_invariant():
    # the e-mirror invariance of the symmetric mid-line rib: reversing the
    # eccentricity maps the solution onto itself (frozen 0.0)
    plus = _anchor_centre(_anchor_solve(12, 12, "x", 6, +ECC), 12, 12)
    minus = _anchor_centre(_anchor_solve(12, 12, "x", 6, -ECC), 12, 12)
    assert plus == minus


def test_s2b_axis_swap_centre_agrees():
    x_rib = _anchor_centre(_anchor_solve(12, 12, "x", 6, ECC), 12, 12)
    y_rib = _anchor_centre(_anchor_solve(12, 12, "y", 6, ECC), 12, 12)
    assert _relative(x_rib, y_rib) <= 1.0e-10                    # frozen 3.07e-13


def test_s7_three_eccentricities_against_the_ritz_reference():
    ritz = {e: _ritz_for(6, 12, e)["centre_deflection"] for e in (ECC, 0.0, -ECC)}
    for e in (ECC, 0.0, -ECC):
        fe = _anchor_centre(_anchor_solve(12, 12, "x", 6, e), 12, 12)
        assert _relative(fe, ritz[e]) <= 2.0e-2          # frozen 0.797% / 0.721% / 0.797%


def test_s8_mesh_convergence_is_monotone():
    reference = _ritz_for(6, 12, ECC)["centre_deflection"]
    errors = [_relative(_anchor_centre(_anchor_solve(m, m, "x", m // 2, ECC), m, m),
                        reference) for m in (4, 8, 12, 16, 24)]
    assert all(left >= right for left, right in zip(errors, errors[1:]))
    assert errors[0] <= 1.2e-1                             # frozen 9.66%
    assert errors[-1] <= 3.0e-3                            # frozen 0.087%


def test_s9_truncation_budget_of_the_reference():
    values = {m: _ritz_for(6, 12, ECC, m_max=m, n_max=m)["centre_deflection"]
              for m in (25, 29, 39)}
    assert _relative(values[25], values[29]) <= 2.0e-3     # frozen 6.52e-4
    assert _relative(values[29], values[39]) <= 2.0e-3    # frozen 1.16e-3


def test_s10_offcentre_rib_convergence_is_monotone():
    reference = _ritz_for(4, 12, ECC)["centre_deflection"]
    errors = [_relative(_anchor_centre(_anchor_solve(m, m, "x", m // 3, ECC), m, m),
                        reference) for m in (6, 12, 24)]
    assert all(left >= right for left, right in zip(errors, errors[1:]))
    assert errors[1] <= 2.0e-2                            # frozen 1.14%
    assert errors[-1] <= 3.0e-3                            # frozen 0.093%


def test_s12_equilibrium_energy_and_symmetry():
    result = _solve_stiffened(
        {"lx": PLATE_LX, "ly": PLATE_LY, "nx": 12, "ny": 12, "thickness": PLATE_T,
         "material": _anchor_material(), "formulation": "mitc4_rectangle",
         "shear_factor": SHEAR_FACTOR,
         "stiffeners": [{"axis": "x", "line": 6, "eccentricity": ECC,
                         "section": dict(RIB_SECTION), "young_modulus": RIB_E,
                         "poisson_ratio": RIB_NU, "theory": "timoshenko",
                         "shear_correction": None}]},
        {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
         "prescribed": {}},
        {"pressure": PRESSURE, "nodal": {"40": [50.0, 30.0, 120.0]}})
    reaction = result.reactions.reshape(-1, 5)
    applied = result.force.reshape(-1, 5)
    # translation axes only: the beta rows carry edge moments that
    # legitimately balance the pressure moment and do not vanish by row-sums
    balance = reaction[:, :3].sum(axis=0) + applied[:, :3].sum(axis=0)
    assert float(np.linalg.norm(balance) / np.linalg.norm(
        applied[:, :3].sum(axis=0))) <= 1.0e-10               # frozen 8.02e-13
    work = float(result.displacement @ result.force)
    assert _relative(2.0 * result.strain_energy, work) <= 1.0e-10  # frozen 1.61e-13
    assert float(np.max(np.abs(result.matrix - result.matrix.T)) / np.linalg.norm(
        result.matrix)) <= 1.0e-12                             # frozen 1.78e-19
    assert result.relative_residual <= 1e-8                  # frozen 1.26e-12


def test_s13_orthotropic_plate_against_the_ritz_reference():
    material = PlaneStressMaterial(**{k: v for k, v in ORTHO_MATERIAL.items()
                                      if k != "kind"})
    fe = _anchor_centre(_anchor_solve(12, 12, "x", 6, ECC, ortho=True), 12, 12)
    reference = _ritz_for(6, 12, ECC, material=material)["centre_deflection"]
    assert _relative(fe, reference) <= 2.0e-2                 # frozen 0.522%


def test_s14_scale_case_balances_at_1800_dofs():
    result = _solve_stiffened(
        {"lx": PLATE_LX, "ly": PLATE_LY, "nx": 19, "ny": 17, "thickness": PLATE_T,
         "material": _anchor_material(), "formulation": "q4_full",
         "shear_factor": SHEAR_FACTOR,
         "stiffeners": [{"axis": "x", "line": line, "eccentricity": ECC,
                         "section": dict(RIB_SECTION), "young_modulus": RIB_E,
                         "poisson_ratio": RIB_NU, "theory": "timoshenko",
                         "shear_correction": None}
                        for line in (6, 12)]},
        {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
         "prescribed": {}},
        {"pressure": PRESSURE, "nodal": {"100": [50.0, 30.0, 120.0]}})
    assert DOFS_PER_NODE * 20 * 18 == result.size == 1800
    assert result.relative_residual <= 1e-8                      # frozen 2.92e-12
    reaction = result.reactions.reshape(-1, 5)
    applied = result.force.reshape(-1, 5)
    balance = reaction[:, :3].sum(axis=0) + applied[:, :3].sum(axis=0)
    assert float(np.linalg.norm(balance) / np.linalg.norm(
        applied[:, :3].sum(axis=0))) <= 1.0e-10                # frozen 1.02e-12
    assert _relative(2.0 * result.strain_energy,
                     float(result.displacement @ result.force)) <= 1.0e-10


# ---------------------------------------------------------------------------
# PR D: the recorded rows (locking, euler, equivalent-EI) and the example
# ---------------------------------------------------------------------------

def test_s12b_mitc4_is_gated_and_q4_full_locking_is_recorded():
    # the q4_full formulation locks with a rib attached: recorded 24.7% of
    # the reference (no gate - an explicit limitation); mitc4_rectangle
    # reaches 99.2% and is gated at >= 98%
    reference = _ritz_for(6, 12, ECC)["centre_deflection"]
    ratios = {formulation: _anchor_centre(
        _anchor_solve(12, 12, "x", 6, ECC, formulation=formulation), 12, 12)
        for formulation in ("mitc4_rectangle", "q4_full")}
    assert ratios["mitc4_rectangle"] / reference >= 0.98          # frozen 0.992
    assert ratios["q4_full"] / reference <= 0.5                   # recorded 0.247


def test_s16_euler_deviation_grows_with_mesh_refinement():
    # the euler rib manufactures curvature ~gamma13/dx: the deviation grows
    # monotonically (recorded 0.42% -> 0.90% from 12x12 to 24x24, no gate)
    deviations = {}
    for m in (12, 24):
        timo = _anchor_centre(_anchor_solve(m, m, "x", m // 2, ECC), m, m)
        euler = _anchor_centre(_anchor_solve(m, m, "x", m // 2, ECC,
                                             theory="euler"), m, m)
        deviations[m] = _relative(euler, timo)
    assert deviations[24] > deviations[12]                       # recorded growth
    assert deviations[12] < 1.0e-2                                # recorded 0.42%


def test_s11_equivalent_ei_smeared_model_stays_a_recorded_row():
    # the SPEC demotes the equivalent-EI smeared model to a recorded-only
    # comparison: frozen 34.7% deviation (mostly membrane-action smearing),
    # deliberately no accuracy gate
    smeared = ((RIB_E * RIB_SECTION["iz"]
                + RIB_E * RIB_SECTION["area"] * ECC ** 2) / PLATE_LY)
    ritz_smeared = _ritz_for(6, 12, ECC, smeared=smeared)["centre_deflection"]
    fe = _anchor_centre(_anchor_solve(12, 12, "x", 6, ECC), 12, 12)
    assert abs(_relative(fe, ritz_smeared) - 0.3467) <= 2.0e-2    # recorded 34.67%


def test_stiffened_example_runs():
    import runpy

    runpy.run_path(str(ROOT / "examples" / "stiffened" / "stiffened_plate.py"),
                   run_name="__main__")