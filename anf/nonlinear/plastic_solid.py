"""Schema 1.13 plastic solid solve: J2 on the structured hex8 block.

Small-strain J2 plasticity (associative, isotropic linear hardening) on the
schema 1.11 solid-block model domain, solved by load stepping on the
ANF-018 Newton chassis discipline (design record D29, sections 3-5):

- total-load equilibrium ``f_int(u) = lambda * R`` at every level;
- the residual is normalized by the level's initial imbalance — under pure
  load control this is ``d(lambda) * ||R||`` (the 018 semantics) and under
  displacement control it is the internal force the prescribed increment
  must drive out; a rhs-based normalizer would be circular
  (``||r|| / ||f_int|| == 1`` forever) by construction;
- full Newton steps by default, a displacement-blowup safeguard (halve when
  the step norm exceeds four times the previous) and a four-stall failure
  counter; residual-monotone line searches were rejected with probe evidence
  on the beam chassis and are not revisited here;
- level halving retry (budget ``max_halvings``), the end-state rule (a final
  level committed short of the request is a clear ``non_converged`` — the
  perfect-plastic collapse shape) and rollback to the last true equilibrium:
  per-Gauss-point states commit only at converged levels, so a failed level
  leaves the committed arrays bit-identical (acceptance J3, s7).

The level ladder scales loads AND prescribed values together (one physical
loading program per declaration).  The declared tangent is the consistent
(algorithmic) J2 tangent; a tangent singular before the run's first
successful solve is classified as ``singular_tangent_or_mechanism``, later
singularities stay on the non-convergence route (018 classification gate).

The result is an in-memory object only: no artifact, CLI or MCP surface is
wired for schema 1.13, and ``verification_status`` stays
``solved_unverified`` — the residual gates are numerical checks, not
verification against an independent reference.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import math
import platform

import numpy as np

from ..elements.hex8 import (hex8_body_load, hex8_face_load,
                             hex8_gauss_strain_operators)
from ..materials.j2 import J2Material, MaterialState, update_small_strain
from ..model import (ModelValidationError, _SI, _SOLID_DOF_LIMIT, _choice,
                     _fields, _number, _pointer, _positive, _solid_count,
                     _solid_face_nodes, _solid_node, _solid_vector3)
from ..solid import DOFS, SolidBox, _element_dofs
from ..structures import StructureSolveError
from ..verification import _json
from .newton import IterationHistory

__all__ = ["PlasticSolidModel", "PlasticSolidResult",
           "canonical_plastic_solid_input_hash", "solve_plastic_solid",
           "validate_plastic_solid_model"]

SCHEMA_VERSION = "1.13"
PROBLEM_TYPE = "plastic_solid"
_PLASTIC_PROJECTION = "anf.plastic_solid.v1"
_SOLID_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
_SOLID_DOF_NAMES = DOFS
_GAUSS_PER_ELEMENT = 8
_BLOWUP_FACTOR = 4.0
_STALL_LIMIT = 4
_LINE_SEARCH_CUTS = 10


def _validate_analysis(value):
    """Analysis block with the 1.12 discipline (steps/tolerance/budgets)."""
    value = _fields(value, "/analysis", (), {
        "steps": 10, "residual_tolerance": 1.0e-8,
        "max_iterations": 30, "max_halvings": 8})
    steps = _count_like(value["steps"], "/analysis/steps")
    tolerance = _positive_number(value["residual_tolerance"],
                                 "/analysis/residual_tolerance")
    iterations = _count_like(value["max_iterations"],
                             "/analysis/max_iterations")
    halvings = _count_like(value["max_halvings"], "/analysis/max_halvings",
                           minimum=0)
    if tolerance > 1.0e-4:
        raise ModelValidationError("/analysis/residual_tolerance",
                                   "invalid_value",
                                   "residual_tolerance must stay <= 1e-4")
    return steps, tolerance, iterations, halvings


def _count_like(value, path, minimum=1):
    """Integer option (bools rejected); halvings allows a zero budget."""
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < minimum:
        raise ModelValidationError(path, "invalid_value",
                                   f"expected an integer >= {minimum}")
    return value


def _positive_number(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelValidationError(path, "invalid_type",
                                   "expected a finite positive number")
    number = _number(value, path)
    if not number > 0.0:
        raise ModelValidationError(path, "invalid_value",
                                   "expected a finite positive number")
    return number


def _plastic_material(value, path):
    """Validate the schema 1.13 J2 material block."""
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    value = _fields(value, path,
                    ("kind", "young_modulus", "poisson_ratio",
                     "yield_stress"), {"hardening_modulus": 0.0})
    _choice(value["kind"], _pointer(path, "kind"), ("j2",),
            "unsupported_material")
    young = _positive(value["young_modulus"], _pointer(path, "young_modulus"))
    poisson = _number(value["poisson_ratio"], _pointer(path, "poisson_ratio"))
    if not -1.0 < poisson < 0.5:
        raise ModelValidationError(
            _pointer(path, "poisson_ratio"), "invalid_value",
            "expected -1 < nu < 0.5 for a stable isotropic solid")
    yield_stress = _positive(value["yield_stress"],
                             _pointer(path, "yield_stress"))
    hardening = _number(value["hardening_modulus"],
                        _pointer(path, "hardening_modulus"))
    if hardening < 0.0:
        raise ModelValidationError(
            _pointer(path, "hardening_modulus"), "invalid_value",
            "hardening_modulus must be >= 0 (0 is perfect plasticity)")
    return {"kind": "j2", "young_modulus": young, "poisson_ratio": poisson,
            "yield_stress": yield_stress,
            "hardening_modulus": hardening}


@dataclass(frozen=True, slots=True)
class PlasticSolidModel:
    """Validated schema 1.13 plastic solid declaration (in memory)."""

    box: SolidBox
    material: J2Material
    supports: dict
    loads: dict
    levels: tuple
    residual_tolerance: float
    max_iterations: int
    max_halvings: int
    declaration: dict


def validate_plastic_solid_model(doc):
    """Validate a schema 1.13 plastic solid declaration."""
    if isinstance(doc, (str, bytes)):
        from ..model import _decode_json
        doc = _decode_json(doc)
    if not isinstance(doc, Mapping):
        raise ModelValidationError("/", "invalid_type", "expected an object")
    doc = _fields(doc, "", ("schema_version", "problem_type", "units",
                            "model", "supports", "loads", "analysis"))
    _choice(doc["schema_version"], "/schema_version", (SCHEMA_VERSION,),
            "unsupported_schema")
    _choice(doc["problem_type"], "/problem_type", (PROBLEM_TYPE,),
            "unsupported_problem")
    units = _fields(doc["units"], "/units", tuple(_SI))
    for name, expected in _SI.items():
        _choice(units[name], f"/units/{name}", (expected,), "unsupported_unit")
    steps, tolerance, iterations, halvings = _validate_analysis(doc["analysis"])

    parameters = _fields(doc["model"], "/model",
                         ("lx", "ly", "lz", "nx", "ny", "nz", "material"))
    for name in ("lx", "ly", "lz"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    for name in ("nx", "ny", "nz"):
        parameters[name] = _solid_count(parameters[name], f"/model/{name}")
    nx, ny, nz = (parameters[name] for name in ("nx", "ny", "nz"))
    nodes = (nx + 1) * (ny + 1) * (nz + 1)
    if 3 * nodes > _SOLID_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "solid block mesh is limited to 1800 DOFs "
                                   "(600 nodes)")
    material = _plastic_material(parameters["material"], "/model/material")

    supports = _fields(doc["supports"], "/supports", ("faces", "prescribed"))
    faces = supports["faces"]
    if not isinstance(faces, list):
        raise ModelValidationError("/supports/faces", "invalid_type",
                                   "expected a list of face supports")
    fixed = set()
    seen = set()
    face_rows = []
    for index, entry in enumerate(faces):
        path = _pointer("/supports/faces", index)
        entry = _fields(entry, path, ("face", "components"))
        name = entry["face"]
        if name not in _SOLID_FACES:
            raise ModelValidationError(
                _pointer(path, "face"), "invalid_value",
                f"expected one of {', '.join(_SOLID_FACES)}")
        if name in seen:
            raise ModelValidationError(
                _pointer(path, "face"), "invalid_value",
                f"face {name} appears more than once")
        seen.add(name)
        components = entry["components"]
        if not isinstance(components, list) or not components:
            raise ModelValidationError(
                _pointer(path, "components"), "invalid_value",
                "expected a non-empty list of components")
        for component in components:
            if component not in _SOLID_DOF_NAMES:
                raise ModelValidationError(
                    _pointer(path, "components"), "unsupported_constraint",
                    f"unknown component {component!r}")
        if len(set(components)) != len(components):
            raise ModelValidationError(
                _pointer(path, "components"), "invalid_value",
                "components must not repeat")
        for node in _solid_face_nodes(nx, ny, nz, name):
            fixed.update((node, component) for component in components)
        face_rows.append({"face": name, "components": list(components)})
    prescribed = supports["prescribed"]
    if not isinstance(prescribed, Mapping):
        raise ModelValidationError("/supports/prescribed", "invalid_type",
                                   "expected an object")
    prescribed_rows = {}
    for key, row in prescribed.items():
        node_path = _pointer("/supports/prescribed", key)
        node = _solid_node(key, node_path, nodes)
        if not isinstance(row, Mapping) or not row:
            raise ModelValidationError(node_path, "invalid_value",
                                       "expected a non-empty object")
        values = {}
        for name, value in row.items():
            path = _pointer(node_path, name)
            if name not in _SOLID_DOF_NAMES:
                raise ModelValidationError(path, "unsupported_constraint",
                                           f"unknown component {name!r}")
            number = _number(value, path)
            if (node, name) in fixed:
                raise ModelValidationError(path, "invalid_value",
                                           "DOF is already fixed by a face "
                                           "support")
            values[name] = number
        prescribed_rows[str(node)] = values
    if not face_rows and not prescribed_rows:
        raise ModelValidationError("/supports", "invalid_value",
                                   "the block needs at least one support "
                                   "entry to restrain rigid-body modes")
    supports = {"faces": face_rows, "prescribed": prescribed_rows}

    loads = _fields(doc["loads"], "/loads", ("nodal", "pressure", "body"))
    nodal = loads["nodal"]
    if not isinstance(nodal, Mapping):
        raise ModelValidationError("/loads/nodal", "invalid_type",
                                   "expected an object")
    nodal_rows = {}
    for key, row in nodal.items():
        path = _pointer("/loads/nodal", key)
        node = _solid_node(key, path, nodes)
        if not isinstance(row, Mapping) or "force" not in row:
            raise ModelValidationError(
                path, "invalid_value",
                'nodal entries need a {"force": [fx, fy, fz]} envelope')
        for extra in row:
            if extra != "force":
                raise ModelValidationError(
                    _pointer(path, extra), "unknown_field",
                    "only force is carried")
        nodal_rows[str(node)] = {
            "force": _solid_vector3(row["force"], _pointer(path, "force"))}
    pressure = loads["pressure"]
    if not isinstance(pressure, list):
        raise ModelValidationError("/loads/pressure", "invalid_type",
                                   "expected a list of face pressures")
    pressure_rows = []
    seen = set()
    for index, entry in enumerate(pressure):
        path = _pointer("/loads/pressure", index)
        entry = _fields(entry, path, ("face", "value"))
        name = entry["face"]
        if name not in _SOLID_FACES:
            raise ModelValidationError(
                _pointer(path, "face"), "invalid_value",
                f"expected one of {', '.join(_SOLID_FACES)}")
        if name in seen:
            raise ModelValidationError(
                _pointer(path, "face"), "invalid_value",
                f"face {name} appears more than once")
        seen.add(name)
        pressure_rows.append({"face": name,
                              "value": _number(entry["value"],
                                               _pointer(path, "value"))})
    loads = {"nodal": nodal_rows, "pressure": pressure_rows,
             "body": _solid_vector3(loads["body"], "/loads/body")}

    box = SolidBox(parameters["lx"], parameters["ly"], parameters["lz"],
                   nx, ny, nz)
    material = J2Material(material["young_modulus"], material["poisson_ratio"],
                          material["yield_stress"],
                          material["hardening_modulus"])
    levels = tuple(0.0 + (index + 1) / steps for index in range(steps))
    return PlasticSolidModel(
        box=box, material=material, supports=supports, loads=loads,
        levels=levels, residual_tolerance=tolerance,
        max_iterations=iterations, max_halvings=halvings,
        declaration=dict(doc))


def canonical_plastic_solid_input_hash(model):
    """SHA-256 of the normalized inputs under the schema 1.13 projection.

    The analysis options stay in the projection (1.12 discipline): the load
    levels and iteration budget are part of the physical solve.
    """
    payload = {
        "problem_type": PROBLEM_TYPE,
        "units": dict(_SI),
        "model": {
            "lx": model.box.lx, "ly": model.box.ly, "lz": model.box.lz,
            "nx": model.box.nx, "ny": model.box.ny, "nz": model.box.nz,
            "material": {
                "kind": "j2",
                "young_modulus": model.material.young_modulus,
                "poisson_ratio": model.material.poisson_ratio,
                "yield_stress": model.material.yield_stress,
                "hardening_modulus": model.material.hardening_modulus,
            },
        },
        "supports": {"faces": model.supports["faces"],
                     "prescribed": {key: dict(sorted(row.items()))
                                    for key, row in sorted(
                                        model.supports["prescribed"].items())}},
        "loads": {"nodal": model.loads["nodal"],
                  "pressure": model.loads["pressure"],
                  "body": model.loads["body"]},
        "analysis": {"steps": len(model.levels),
                     "residual_tolerance": model.residual_tolerance,
                     "max_iterations": model.max_iterations,
                     "max_halvings": model.max_halvings},
        "projection": _PLASTIC_PROJECTION,
    }
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


def _versions():
    try:
        anf_version = version("ai-native-fem")
    except PackageNotFoundError:
        anf_version = "unknown"
    return {"anf": anf_version, "python": platform.python_version(),
            "numpy": np.__version__}


@dataclass(frozen=True, slots=True)
class PlasticSolidResult:
    """Outcome of a load-stepped plastic solid solve.

    ``status`` is ``converged`` or ``non_converged``; on failure the
    displacement and the Gauss-point states are the rolled-back last true
    equilibrium, never a mid-iteration state.  The Gauss arrays are
    element-major with eight points per element in the frozen hex8 order;
    stresses and strains are engineering Voigt ``[sx, sy, sz, txy, tyz,
    txz]``-style ``[ex, ey, ez, gxy, gyz, gxz]``.  ``plastic_work`` sums the
    exact return-path work of every committed increment and
    ``strain_energy`` is the elastic energy of the final state; both are
    parallel record-keeping quantities, not gates.
    """

    model: PlasticSolidModel
    status: str
    failed_level: float | None
    levels: tuple
    displacement: np.ndarray
    reactions: np.ndarray
    strain_energy: float
    plastic_work: float
    external_work: float
    relative_residual: float
    history: tuple
    gauss_stress: np.ndarray
    gauss_plastic_strain: np.ndarray
    gauss_equivalent_plastic_strain: np.ndarray
    versions: dict
    input_hash: str
    verification_status: str = "solved_unverified"


def solve_plastic_solid(model, *, sparse=None):
    """Solve a schema 1.13 plastic solid declaration.

    ``model`` is a validated :class:`PlasticSolidModel` or a raw schema 1.13
    document.  Pass a :class:`anf.backends.scipy.SparseSolve` as ``sparse``
    for the sparse direct path.
    """
    if not isinstance(model, PlasticSolidModel):
        model = validate_plastic_solid_model(model)
    return _solve(model, sparse=sparse,
                 input_hash=canonical_plastic_solid_input_hash(model))


class _LevelProgram:
    """Per-level load and prescribed-displacement application."""

    def __init__(self, model):
        box = model.box
        self.model = model
        self.force = np.zeros(box.dof_count)
        coordinates = box.coordinates()
        cells = box.elements()
        for entry in model.loads["pressure"]:
            for index in box.face_elements(entry["face"]):
                nodes = cells[index]
                self.force[_element_dofs(nodes)] += hex8_face_load(
                    coordinates[nodes], entry["face"], entry["value"])
        body = model.loads["body"]
        if body:
            body = np.asarray(body, dtype=float)
            for nodes in cells:
                self.force[_element_dofs(nodes)] += hex8_body_load(
                    coordinates[nodes], body)
        for key, entry in model.loads["nodal"].items():
            node = int(key)
            self.force[3 * node:3 * node + 3] += np.asarray(
                entry["force"], dtype=float)
        # (dof, value) pairs of every prescribed/support entry; face
        # supports carry value 0.
        self.prescribed = {}
        for entry in model.supports["faces"]:
            for node in box.face_nodes(entry["face"]):
                for name in entry["components"]:
                    self.prescribed[3 * node + DOFS.index(name)] = 0.0
        for key, row in model.supports["prescribed"].items():
            node = int(key)
            for name, value in row.items():
                self.prescribed[3 * node + DOFS.index(name)] = value

    def apply(self, u, target):
        for dof, value in self.prescribed.items():
            u[dof] = target * value

    def load_vector(self, target):
        return target * self.force


def _fresh_state(element_count):
    zeros = lambda *shape: np.zeros(shape)  # noqa: E731
    return {"strains": zeros(element_count, _GAUSS_PER_ELEMENT, 6),
            "plastic": zeros(element_count, _GAUSS_PER_ELEMENT, 6),
            "kappa": zeros(element_count, _GAUSS_PER_ELEMENT),
            "stress": zeros(element_count, _GAUSS_PER_ELEMENT, 6),
            "work": 0.0}


def _copy_state(state):
    return {"strains": state["strains"].copy(),
            "plastic": state["plastic"].copy(),
            "kappa": state["kappa"].copy(),
            "stress": state["stress"].copy(),
            "work": state["work"]}


def _solve(model, *, sparse=None, input_hash=None):
    box = model.box
    material = model.material
    coordinates = box.coordinates()
    cells = box.elements()
    element_count = len(cells)
    operators = [hex8_gauss_strain_operators(coordinates[nodes])
                 for nodes in cells]
    element_dofs = [_element_dofs(nodes) for nodes in cells]
    total_dof = box.dof_count
    program = _LevelProgram(model)
    fixed = np.array(sorted(program.prescribed), dtype=int)
    free = np.setdiff1d(np.arange(total_dof), fixed)
    tolerance = model.residual_tolerance

    def assemble(displacement, state):
        """Internal force, tangent and the fresh per-Gauss-point states.

        The states a converged level commits are produced here; trial
        iterations use the return values and discard the states.
        """
        force = np.zeros(total_dof)
        fresh = _copy_state(state)
        if sparse is not None:
            assembly = sparse.assembly(
                total_dof, element_count * (3 * 8) ** 2)
        else:
            stiffness = np.zeros((total_dof, total_dof))
        for index, dofs in enumerate(element_dofs):
            local = displacement[dofs]
            element_force = np.zeros(24)
            element_tangent = np.zeros((24, 24))
            for g, (b, det) in enumerate(operators[index]):
                strain = b @ local
                increment = strain - state["strains"][index][g]
                point = MaterialState(state["plastic"][index][g],
                                      float(state["kappa"][index][g]),
                                      state["stress"][index][g])
                result = update_small_strain(material, increment, point)
                element_force += det * (b.T @ result.stress)
                element_tangent += det * (b.T @ result.tangent @ b)
                fresh["strains"][index][g] = strain
                fresh["plastic"][index][g] = \
                    result.state.plastic_strain
                fresh["kappa"][index][g] = \
                    result.state.equivalent_plastic_strain
                fresh["stress"][index][g] = result.stress
                fresh["work"] += det * result.plastic_work
            force[dofs] += element_force
            if sparse is not None:
                assembly.add(dofs, element_tangent)
            else:
                stiffness[np.ix_(dofs, dofs)] += element_tangent
        if sparse is not None:
            return force, sparse.assembled(assembly), fresh
        return force, stiffness, fresh

    def solve_tangent(matrix, residual):
        """Sign-preserving diagonal equilibration (018 discipline)."""
        if sparse is not None:
            from scipy.sparse import csr_matrix

            matrix = csr_matrix(matrix[free, :][:, free])
            matrix.eliminate_zeros()
            # the plastic tangent is legitimately indefinite past yield;
            # the structural (SPD-style) gate is elastic-path tooling, so
            # singularities stay classified by the Newton loop instead
            return sparse.solve(matrix, residual, structural=False)
        submatrix = matrix[np.ix_(free, free)]
        diagonal = np.diag(submatrix)
        if not np.isfinite(diagonal).all() or np.any(diagonal == 0.0):
            raise np.linalg.LinAlgError("zero or non-finite tangent diagonal")
        scales = 1.0 / np.sqrt(np.abs(diagonal))
        scaled = (scales[:, None] * submatrix) * scales
        return scales * np.linalg.solve(scaled, scales * residual)

    def attempt(target, u_start, state_start, gate):
        u = u_start.copy()
        program.apply(u, target)
        state = _copy_state(state_start)
        rhs = program.load_vector(target)
        iterations = 0
        cuts = 0
        previous_step = None
        previous_residual = math.inf
        stall = 0
        scale = None
        trace = []
        while iterations < model.max_iterations:
            force, stiffness, fresh = assemble(u, state)
            residual_vector = force[free] - rhs[free]
            if scale is None:
                scale = float(np.linalg.norm(residual_vector))
            residual = (float(np.linalg.norm(residual_vector)) / scale
                        if scale > 0.0 else 0.0)
            trace.append(residual)
            if residual <= tolerance:
                return {"ok": True, "u": u, "state": fresh,
                        "iterations": iterations, "cuts": cuts,
                        "residual": residual, "force": force, "trace": trace}
            if residual < 0.999 * previous_residual:
                stall = 0
            else:
                stall += 1
                if stall >= _STALL_LIMIT:
                    return {"ok": False, "trace": trace}
            previous_residual = residual
            if not np.isfinite(force).all():
                return {"ok": False, "trace": trace}
            try:
                step = solve_tangent(stiffness, rhs[free] - force[free])
            except (np.linalg.LinAlgError, ArithmeticError, ValueError) \
                    as error:
                if gate["active"]:
                    raise StructureSolveError(
                        "singular_tangent_or_mechanism",
                        f"tangent factorization failed: {error}") from error
                return {"ok": False, "trace": trace}
            gate["active"] = False
            if not np.isfinite(step).all():
                return {"ok": False, "trace": trace}
            step_norm = float(np.linalg.norm(step))
            alpha = 1.0
            for cut in range(_LINE_SEARCH_CUTS + 1):
                if previous_step is None \
                        or step_norm * alpha <= _BLOWUP_FACTOR * previous_step:
                    break
                alpha *= 0.5
            previous_step = step_norm * alpha
            cuts += cut
            u = u.copy()
            u[free] += alpha * step
            iterations += 1
        force, _, fresh = assemble(u, state)
        residual_vector = force[free] - rhs[free]
        residual = (float(np.linalg.norm(residual_vector)) / scale
                    if scale > 0.0 else 0.0)
        trace.append(residual)
        if residual <= tolerance:
            return {"ok": True, "u": u, "state": fresh,
                    "iterations": iterations, "cuts": cuts,
                    "residual": residual, "force": force, "trace": trace}
        return {"ok": False, "trace": trace}

    committed_u = np.zeros(total_dof)
    committed = _fresh_state(element_count)
    history = []
    external_work = 0.0
    status = "converged"
    failed_level = None
    gate = {"active": True}

    for target in model.levels:
        base = history[-1].entry.level if history else 0.0
        attempt_target = target
        done = False
        for _ in range(model.max_halvings + 1):
            report = attempt(attempt_target, committed_u, committed, gate)
            if report["ok"]:
                # trapezoid work of the committed step: loads on the
                # displacement difference, prescribed reactions on the
                # prescribed difference (the latter via the internal force
                # rows, evaluated at both endpoints)
                previous_force = history[-1].force if history else None
                external_work += _step_work(
                    program, committed_u, report["u"], base, attempt_target,
                    previous_force, report["force"], fixed)
                committed_u = report["u"]
                committed = report["state"]
                history.append(_HistoryRow(
                    IterationHistory(level=attempt_target,
                                     iterations=report["iterations"],
                                     line_search_cuts=report["cuts"],
                                     residual=report["residual"]),
                    report["force"]))
                done = True
                break
            attempt_target = base + (attempt_target - base) / 2.0
        if not done:
            status = "non_converged"
            failed_level = target
            break
    if (status == "converged" and history
            and history[-1].entry.level < model.levels[-1] - 1e-12):
        status = "non_converged"
        failed_level = model.levels[-1]

    applied = history[-1].entry.level if history else 0.0
    final_force, _, _ = assemble(committed_u, committed)
    imbalance = final_force - program.load_vector(applied)
    # the run's own gate already measured the committed state; report the
    # last level's converged relative residual (0.0 for the empty rollback)
    residual = history[-1].entry.residual if history else 0.0
    if not np.isfinite(final_force).all() or not math.isfinite(residual):
        raise StructureSolveError("non_finite_result",
                                  "non-finite final force or residual")
    reactions = np.zeros(total_dof)
    reactions[fixed] = imbalance[fixed]

    strain_energy = 0.0
    for index, dofs in enumerate(element_dofs):
        local = committed_u[dofs]
        for g, (b, det) in enumerate(operators[index]):
            stress = committed["stress"][index][g]
            elastic = (b @ local) - committed["plastic"][index][g]
            # sigma : eps is a mixed contraction: plain Voigt dot product
            strain_energy += 0.5 * det * float(stress @ elastic)

    return PlasticSolidResult(
        model=model,
        status=status,
        failed_level=failed_level,
        levels=tuple(row.entry.level for row in history),
        displacement=committed_u,
        reactions=reactions,
        strain_energy=strain_energy,
        plastic_work=float(committed["work"]),
        external_work=float(external_work),
        relative_residual=residual,
        history=tuple(row.entry for row in history),
        gauss_stress=committed["stress"].copy(),
        gauss_plastic_strain=committed["plastic"].copy(),
        gauss_equivalent_plastic_strain=committed["kappa"].copy(),
        versions=_versions(),
        input_hash=input_hash or "",
    )


class _HistoryRow:
    """IterationHistory plus the internal force at the committed level."""

    __slots__ = ("entry", "force")

    def __init__(self, entry, force):
        self.entry = entry
        self.force = force


def _step_work(program, u_before, u_after, level_before, level_after,
               force_before, force_after, fixed):
    """Trapezoid external work of one committed step.

    Load work uses the ladder levels on the displacement difference; the
    prescribed-displacement work uses the mean internal-force reaction on
    the prescribed increment (``force_before`` is ``None`` only before the
    first committed level, where the reaction at the zero state is the zero
    vector on the constrained rows).
    """
    load_work = 0.5 * (level_before + level_after) * float(
        program.force @ (u_after - u_before))
    if not program.prescribed:
        return load_work
    before = force_before if force_before is not None \
        else np.zeros_like(force_after)
    reaction = 0.5 * (before[fixed] + force_after[fixed])
    prescribed = np.zeros_like(force_after)
    for dof, value in program.prescribed.items():
        prescribed[dof] = (level_after - level_before) * value
    return load_work + float(reaction @ prescribed[fixed])
