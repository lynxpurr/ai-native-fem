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
from pathlib import Path

import numpy as np
import pytest

from anf.assembly import DenseAssembly
from anf.constraints import BEAM_DOFS_PER_NODE, MPCConstraint, RigidOffset
from anf.coupling import (
    InterfaceReport,
    _rib_geometry,
    _solve_stiffened,
    _stiffened_layout,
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
    saddle[:n_free, :n_free] = pure.stiffness[np.ix_(free, free)]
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