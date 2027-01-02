"""Versioned SI declarations for the classical static solvers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from .beam import Beam
from .materials import stability_violation
from .plate import Plate
from .verification import _describe_case, _json, input_parameters

if TYPE_CHECKING:
    from .structures import StructureMesh

_JSON_LIMIT = 1024 * 1024
_SI = {"length": "m", "force": "N", "stress": "Pa"}
_BEAM = "cantilever_bending"
_PLATE = "rectangular_plate"
_STRUCTURE = "planar_structure"
_SPATIAL = "spatial_structure"
_SPATIAL_DOF = ("ux", "uy", "uz", "rx", "ry", "rz")
_SPATIAL_FORCES = ("fx", "fy", "fz", "mx", "my", "mz")
_SPATIAL_NODES = 100
_SPATIAL_SEGMENTS = 400
_SPATIAL_DOFS = 600
_SPATIAL_MEMBER_ELEMENTS = 99
_FLAT_FIELD = "flat_plate_field"
_LAMINATED = "laminated_plate"
_LAMINATE_PLY_CAP = 64
_STIFFENED = "stiffened_plate"
_STIFFENER_CAP = 16
_FLAT_DOF_NAMES = ("u", "v", "w", "beta_x", "beta_y")
_FLAT_DOFS_PER_NODE = 5
_FLAT_DOF_LIMIT = 1800
_FLAT_NODE_LIMIT = 360
_FLAT_BENDING = ("clamped", "hard_simply_supported")
_FLAT_MOUNT = ("minimal", "edge_fixed", "prescribed_only")
_FLAT_FORMULATIONS = ("q4_full", "mitc4_rectangle")
_FLAT_ORIENTATION_TOLERANCE = 1e-12
_FLAT_ANGLE_LIMIT = 180.0
_SOLID_BLOCK = "solid_block"
_SOLID_DOF_NAMES = ("ux", "uy", "uz")
_SOLID_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
_SOLID_DOF_LIMIT = 1800
_SOLID_PROJECTION = "anf.solid_block.v1"
_ZIGZAG = "laminated_plate_zz"
_ZIGZAG_PLY_CAP = 8
_ZIGZAG_DOF_LIMIT = 2400
_ZIGZAG_PROJECTION = "anf.laminated_plate_zz.v1"
_ZIGZAG_MODAL_PROJECTION = "anf.laminated_plate_zz_modal.v1"
_ZIGZAG_BUCKLING_PROJECTION = "anf.laminated_plate_zz_buckling.v1"


class ModelValidationError(ValueError):
    """Invalid declaration with a JSON Pointer, machine code and message."""

    def __init__(self, path, code, message):
        self.path = path
        self.code = code
        self.message = message
        super().__init__(f"{path or '/'}: {code}: {message}")


def _pointer(path, key):
    return path + "/" + str(key).replace("~", "~0").replace("/", "~1")


class _ObjectPairs(list):
    pass


def _decode_json(payload, limit=_JSON_LIMIT):
    try:
        if len(payload) > limit:
            raise ModelValidationError("", "size_limit", f"JSON is limited to {limit // _JSON_LIMIT} MiB")
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        if len(payload) > limit:
            raise ModelValidationError("", "size_limit", f"JSON is limited to {limit // _JSON_LIMIT} MiB")
        value = json.loads(payload.decode("utf-8"), object_pairs_hook=_ObjectPairs,
                           parse_int=Decimal, parse_float=Decimal, parse_constant=Decimal)
        return _unique_objects(value)
    except (UnicodeError, RecursionError, InvalidOperation, ValueError) as error:
        if isinstance(error, ModelValidationError):
            raise
        raise ModelValidationError("", "invalid_json", "expected a UTF-8 JSON document") from error


def _unique_objects(value, path=""):
    if isinstance(value, _ObjectPairs):
        obj = {}
        for key, item in value:
            field = _pointer(path, key)
            if key in obj:
                raise ModelValidationError(field, "duplicate_field", "field occurs more than once")
            obj[key] = _unique_objects(item, field)
        return obj
    if isinstance(value, list):
        return [_unique_objects(item, _pointer(path, i)) for i, item in enumerate(value)]
    return value


def _fields(value, path, required, defaults=None):
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    defaults = {} if defaults is None else defaults
    for key in value:
        if key not in required and key not in defaults:
            raise ModelValidationError(_pointer(path, key), "unknown_field", "field is not supported")
    for key in required:
        if key not in value:
            raise ModelValidationError(_pointer(path, key), "missing_field", "field is required")
    return {**defaults, **value}


def _choice(value, path, choices, code):
    if not isinstance(value, str):
        raise ModelValidationError(path, "invalid_type", "expected a string")
    if value not in choices:
        raise ModelValidationError(path, code, f"expected one of {', '.join(choices)}")
    return value


def _number(value, path):
    if type(value) not in (int, float, Decimal):
        raise ModelValidationError(path, "invalid_type", "expected a number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        number = math.inf
    if not math.isfinite(number) or (number == 0 and value != 0):
        raise ModelValidationError(path, "invalid_value", "expected a representable finite number")
    return number


def _positive(value, path):
    number = _number(value, path)
    if number <= 0:
        raise ModelValidationError(path, "invalid_value", "expected a positive number")
    return number


def _count(value, path, minimum, maximum):
    number = _number(value, path)
    if not number.is_integer() or value != int(number):
        raise ModelValidationError(path, "invalid_value", "expected an integer")
    if not minimum <= number <= maximum:
        raise ModelValidationError(path, "invalid_value", f"expected an integer from {minimum} to {maximum}")
    return int(number)


def _damping(value, path="/analysis/damping"):
    row = _fields(value, path, (), {"kind": _RAYLEIGH, "alpha": 0.0, "beta": 0.0})
    _choice(row["kind"], _pointer(path, "kind"), (_RAYLEIGH,), "unsupported_damping")
    coefficients = []
    for name in ("alpha", "beta"):
        number = _number(row[name], _pointer(path, name))
        if number < 0:
            raise ModelValidationError(_pointer(path, name), "negative_damping",
                                       "Rayleigh coefficients must be non-negative")
        coefficients.append(number)
    return Damping(*coefficients)


def _frequencies(value, path="/analysis/frequencies_hz"):
    if not isinstance(value, (list, tuple)):
        raise ModelValidationError(path, "invalid_type", "expected an array of frequencies")
    if not value:
        raise ModelValidationError(path, "invalid_value", "expected at least one frequency")
    if len(value) > _FREQUENCY_LIMIT:
        raise ModelValidationError(path, "frequency_budget_exceeded",
                                   f"at most {_FREQUENCY_LIMIT} frequencies are supported")
    numbers = [_number(item, f"{path}/{index}") for index, item in enumerate(value)]
    for index, number in enumerate(numbers):
        if number < 0:
            raise ModelValidationError(f"{path}/{index}", "negative_frequency",
                                       "frequencies must be non-negative")
        if index and number <= numbers[index - 1]:
            raise ModelValidationError(f"{path}/{index}", "frequency_not_increasing",
                                       "frequencies must be strictly increasing")
    return tuple(numbers)


def _time_grid(value, path="/analysis/time"):
    row = _fields(value, path, (),
                  {"start_s": None, "end_s": None, "steps": None, "times_s": None})
    scalar = [row[key] is not None for key in ("start_s", "end_s", "steps")]
    if row["times_s"] is not None:
        if any(scalar):
            raise ModelValidationError(path, "invalid_time_grid",
                                       "expected either start_s/end_s/steps or times_s")
        times = row["times_s"]
        if not isinstance(times, (list, tuple)):
            raise ModelValidationError(_pointer(path, "times_s"), "invalid_type",
                                       "expected an array of times")
        if len(times) < 2:
            raise ModelValidationError(_pointer(path, "times_s"), "invalid_time_grid",
                                       "expected at least two time points")
        if len(times) > _TIME_POINT_LIMIT:
            raise ModelValidationError(_pointer(path, "times_s"), "time_budget_exceeded",
                                       f"at most {_TIME_POINT_LIMIT} time points are supported")
        base = _pointer(path, "times_s")
        numbers = [_number(item, f"{base}/{index}") for index, item in enumerate(times)]
        if numbers[0] < 0:
            raise ModelValidationError(f"{base}/0", "invalid_time_grid",
                                       "start time must be non-negative")
        intervals = []
        for index in range(1, len(numbers)):
            step = numbers[index] - numbers[index - 1]
            if not step > 0:
                raise ModelValidationError(f"{base}/{index}", "non_monotonic_time",
                                           "times must be strictly increasing")
            intervals.append(step)
        for index, step in enumerate(intervals, start=1):
            if abs(step - intervals[0]) > 1e-9 * intervals[0]:
                raise ModelValidationError(f"{base}/{index}", "non_uniform_time",
                                           "times must be uniformly spaced")
        return TimeGrid(numbers[0], numbers[-1], len(numbers) - 1, intervals[0],
                        tuple(numbers))
    if not all(scalar):
        missing = next(key for key in ("start_s", "end_s", "steps") if row[key] is None)
        raise ModelValidationError(_pointer(path, missing), "missing_field", "field is required")
    start = _number(row["start_s"], _pointer(path, "start_s"))
    end = _number(row["end_s"], _pointer(path, "end_s"))
    steps_path = _pointer(path, "steps")
    count = _number(row["steps"], steps_path)
    if count.is_integer() and count > _STEP_LIMIT:
        raise ModelValidationError(steps_path, "time_budget_exceeded",
                                   f"at most {_STEP_LIMIT} steps are supported")
    steps = _count(row["steps"], steps_path, 1, _STEP_LIMIT)
    if start < 0:
        raise ModelValidationError(_pointer(path, "start_s"), "invalid_time_grid",
                                   "start time must be non-negative")
    if end <= start:
        raise ModelValidationError(_pointer(path, "end_s"), "invalid_time_grid",
                                   "end time must be greater than the start time")
    step = (end - start) / steps
    if not math.isfinite(step) or step <= 0:
        raise ModelValidationError(_pointer(path, "steps"), "invalid_time_grid",
                                   "the time step must be finite and positive")
    return TimeGrid(start, end, steps, step,
                    tuple(start + index * step for index in range(steps + 1)))


def _dynamics_analysis(analysis):
    if not isinstance(analysis, Mapping):
        raise ModelValidationError("/analysis", "invalid_type", "expected an object")
    kind = _choice(analysis.get("type"), "/analysis/type", (_HARMONIC, _TRANSIENT),
                   "unsupported_analysis")
    if kind == _HARMONIC:
        row = _fields(analysis, "/analysis", ("type", "frequencies_hz"), {"damping": {}})
        options = DynamicsOptions(kind, _damping(row["damping"]),
                                  frequencies_hz=_frequencies(row["frequencies_hz"]))
        return kind, options, None
    row = _fields(analysis, "/analysis", ("type", "time"),
                  {"damping": {}, "initial_state": {}})
    options = DynamicsOptions(kind, _damping(row["damping"]), time=_time_grid(row["time"]))
    return kind, options, row["initial_state"]


def _initial_state(value, model):
    from .structures import DISPLACEMENTS, _components

    block = _fields(value, "/analysis/initial_state", (), {"displacement": {}, "velocity": {}})
    frame_nodes = {node for member in model["members"].values()
                   if member["kind"] == "frame2d" for node in (member["i"], member["j"])}
    supports = model["supports"]

    def parse(entries, path):
        try:
            row = _components(entries, path, model["nodes"], frame_nodes, DISPLACEMENTS)
        except ModelValidationError as error:
            if error.code in ("inactive_dof", "unknown_field", "invalid_value"):
                raise ModelValidationError(error.path, "unsupported_initial_condition",
                                           error.message) from error
            raise
        for name, components in row.items():
            for component in components:
                if component in supports.get(name, {}):
                    raise ModelValidationError(
                        f"{path}/{name}/{component}", "unsupported_initial_condition",
                        "initial state on a fixed DOF is not supported")
        return _freeze(row)

    return (parse(block["displacement"], "/analysis/initial_state/displacement"),
            parse(block["velocity"], "/analysis/initial_state/velocity"))


def _beam(parameters, loads):
    positive_fields = ("length", "young_modulus", "second_moment")
    parameters = _fields(parameters, "/model", positive_fields, {"elements": 8})
    for name in positive_fields:
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    parameters["elements"] = _count(parameters["elements"], "/model/elements", 1, 200)
    loads = _fields(loads, "/loads", (), {"tip_force": 0.0, "uniform_load": 0.0})
    return Beam(**parameters), loads


def _plate(parameters, loads):
    positive_fields = ("lx", "ly", "thickness", "young_modulus")
    parameters = _fields(parameters, "/model", (*positive_fields, "poisson_ratio"), {
        "nx": 8, "ny": 8, "support": "clamped", "shear_factor": 5/6, "formulation": "q4_full",
    })
    for name in (*positive_fields, "shear_factor"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    nu = _number(parameters["poisson_ratio"], "/model/poisson_ratio")
    if not -1 < nu < 0.5:
        raise ModelValidationError("/model/poisson_ratio", "invalid_value", "expected -1 < nu < 0.5")
    parameters["poisson_ratio"] = nu
    for name in ("nx", "ny"):
        parameters[name] = _count(parameters[name], f"/model/{name}", 2, 199)
    if 3 * (parameters["nx"] + 1) * (parameters["ny"] + 1) > 1800:
        raise ModelValidationError("/model", "size_limit", "plate mesh is limited to 1800 DOFs")
    formulation = _choice(parameters["formulation"], "/model/formulation",
                          ("q4_full", "mitc4_rectangle"), "unsupported_formulation")
    support = _choice(parameters["support"], "/model/support",
                      ("clamped", "hard_simply_supported"), "unsupported_support")
    if formulation == "mitc4_rectangle" and support != "hard_simply_supported":
        raise ModelValidationError("/model/support", "unsupported_support",
                                   "mitc4_rectangle requires hard_simply_supported edges")
    return Plate(**parameters), _fields(loads, "/loads", ("pressure",))


def _vector3(value, path):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ModelValidationError(path, "invalid_type", "expected a three-component vector")
    return [_number(item, _pointer(path, index)) for index, item in enumerate(value)]


def _flat_field_material(value, path):
    """Validate the schema 1.8 material block and return its normalized form."""
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    if "kind" not in value:
        raise ModelValidationError(_pointer(path, "kind"), "missing_field", "field is required")
    kind = _choice(value["kind"], _pointer(path, "kind"), ("isotropic", "orthotropic"),
                   "unsupported_material")
    if kind == "isotropic":
        row = _fields(value, path, ("kind", "young_modulus", "poisson_ratio"),
                      {"axis_angle_deg": 0.0, "transverse_shear_modulus": None})
        first = _positive(row["young_modulus"], _pointer(path, "young_modulus"))
        poisson = _number(row["poisson_ratio"], _pointer(path, "poisson_ratio"))
        if not abs(poisson) < 1.0:
            raise ModelValidationError(
                _pointer(path, "poisson_ratio"), "invalid_value",
                "expected abs(nu) < 1 for a stable isotropic plane stress state")
        second, shear = first, first / (2.0 * (1.0 + poisson))
    else:
        row = _fields(value, path, ("kind", "young_modulus_1", "young_modulus_2",
                                    "poisson_ratio_12", "shear_modulus_12"),
                      {"axis_angle_deg": 0.0, "transverse_shear_modulus": None})
        first = _positive(row["young_modulus_1"], _pointer(path, "young_modulus_1"))
        second = _positive(row["young_modulus_2"], _pointer(path, "young_modulus_2"))
        poisson = _number(row["poisson_ratio_12"], _pointer(path, "poisson_ratio_12"))
        shear = _positive(row["shear_modulus_12"], _pointer(path, "shear_modulus_12"))
        reason = stability_violation(first, second, poisson, shear)
        if reason is not None:
            raise ModelValidationError(_pointer(path, "poisson_ratio_12"), "invalid_value",
                                       f"plane-stress material rejected: {reason}")
    angle = _number(row["axis_angle_deg"], _pointer(path, "axis_angle_deg"))
    if not -_FLAT_ANGLE_LIMIT <= angle < _FLAT_ANGLE_LIMIT:
        raise ModelValidationError(_pointer(path, "axis_angle_deg"), "invalid_value",
                                   "expected an angle in [-180, 180) degrees")
    transverse = row["transverse_shear_modulus"]
    if transverse is None:
        transverse = shear
    else:
        transverse = _positive(transverse, _pointer(path, "transverse_shear_modulus"))
    return {"kind": kind, "young_modulus_1": first, "young_modulus_2": second,
            "poisson_ratio_12": poisson, "shear_modulus_12": shear,
            "axis_angle_deg": angle, "transverse_shear_modulus": transverse}


def _flat_field_orientation(value, path):
    """Validate the optional field basis and return it with the derived normal."""
    row = _fields(value, path, ("e1", "e2"), {"origin": [0.0, 0.0, 0.0]})
    origin = _vector3(row["origin"], _pointer(path, "origin"))
    axes = {name: _vector3(row[name], _pointer(path, name)) for name in ("e1", "e2")}
    for name, axis in axes.items():
        norm = math.sqrt(sum(component * component for component in axis))
        if norm == 0.0:
            raise ModelValidationError(_pointer(path, name), "zero_length",
                                       "orientation axis must be nonzero")
        if abs(norm - 1.0) > _FLAT_ORIENTATION_TOLERANCE:
            raise ModelValidationError(_pointer(path, name), "invalid_value",
                                       "orientation axis must be a unit vector")
    e1, e2 = axes["e1"], axes["e2"]
    if abs(sum(left * right for left, right in zip(e1, e2))) > _FLAT_ORIENTATION_TOLERANCE:
        raise ModelValidationError(_pointer(path, "e2"), "invalid_value",
                                   "orientation axes must be orthogonal")
    e3 = [e1[1] * e2[2] - e1[2] * e2[1],
          e1[2] * e2[0] - e1[0] * e2[2],
          e1[0] * e2[1] - e1[1] * e2[0]]
    return {"origin": origin, "e1": e1, "e2": e2, "e3": e3}


def _flat_field_node(value, path, nodes):
    """Validate a node key and return its index."""
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise ModelValidationError(path, "invalid_value", "expected a node index")
    index = int(value)
    if str(index) != value or not 0 <= index < nodes:
        raise ModelValidationError(path, "invalid_value",
                                   f"expected a node index below {nodes}")
    return index


def _flat_field_fixed(nx, ny, bending, mount):
    """Node and DOF pairs fixed by the support pattern of a flat field."""
    fixed = set()
    width = nx + 1
    for j in range(ny + 1):
        for i in range(nx + 1):
            node = j * width + i
            on_x, on_y = i in (0, nx), j in (0, ny)
            if not (on_x or on_y):
                continue
            fixed.add((node, "w"))
            if bending == "clamped":
                fixed.update({(node, "beta_x"), (node, "beta_y")})
            else:
                if on_x:
                    fixed.add((node, "beta_y"))
                if on_y:
                    fixed.add((node, "beta_x"))
    if mount == "minimal":
        fixed.update({(0, "u"), (0, "v"), (nx, "v")})
    elif mount == "edge_fixed":
        for j in range(ny + 1):
            for i in range(nx + 1):
                if i in (0, nx) or j in (0, ny):
                    fixed.update({(j * width + i, "u"), (j * width + i, "v")})
    return fixed


def _flat_supports_loads(supports, loads, nodes, nx, ny, mitc4):
    """Normalize the shared schema 1.8/1.9 supports and loads blocks."""
    supports = _fields(supports, "/supports", ("bending",),
                       {"inplane_mount": "minimal", "prescribed": {}})
    bending = _choice(supports["bending"], "/supports/bending", _FLAT_BENDING,
                      "unsupported_support")
    mount = _choice(supports["inplane_mount"], "/supports/inplane_mount", _FLAT_MOUNT,
                    "unsupported_constraint")
    if mitc4 and bending != "hard_simply_supported":
        raise ModelValidationError("/supports/bending", "unsupported_support",
                                   "mitc4_rectangle requires hard_simply_supported edges")
    prescribed = supports["prescribed"]
    if not isinstance(prescribed, Mapping):
        raise ModelValidationError("/supports/prescribed", "invalid_type", "expected an object")
    fixed = _flat_field_fixed(nx, ny, bending, mount)
    normalized = {}
    for key, row in prescribed.items():
        node_path = _pointer("/supports/prescribed", key)
        node = _flat_field_node(key, node_path, nodes)
        if not isinstance(row, Mapping):
            raise ModelValidationError(node_path, "invalid_type", "expected an object")
        for name, value in row.items():
            path = _pointer(node_path, name)
            _choice(name, path, _FLAT_DOF_NAMES, "unsupported_constraint")
            if (node, name) in fixed:
                raise ModelValidationError(path, "invalid_value",
                                           "DOF is already fixed by the support pattern")
            normalized.setdefault(key, {})[name] = _number(value, path)
    supports = {"bending": bending, "inplane_mount": mount, "prescribed": normalized}
    loads = _fields(loads, "/loads", (), {"nodal": {}, "pressure": 0.0})
    nodal = loads["nodal"]
    if not isinstance(nodal, Mapping):
        raise ModelValidationError("/loads/nodal", "invalid_type", "expected an object")
    forces = {}
    for key, row in nodal.items():
        path = _pointer("/loads/nodal", key)
        _flat_field_node(key, path, nodes)
        row = _fields(row, path, ("force",))
        forces[key] = _vector3(row["force"], _pointer(path, "force"))
    loads = {"nodal": forces, "pressure": _number(loads["pressure"], "/loads/pressure")}
    return supports, loads


def _flat_field(parameters, supports, loads):
    """Validate a schema 1.8 flat composite field declaration."""
    parameters = _fields(parameters, "/model",
                         ("lx", "ly", "thickness", "nx", "ny", "material"),
                         {"formulation": "q4_full", "shear_factor": 5 / 6, "orientation": None})
    for name in ("lx", "ly", "thickness", "shear_factor"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    for name in ("nx", "ny"):
        parameters[name] = _count(parameters[name], f"/model/{name}", 2, _FLAT_NODE_LIMIT - 1)
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if _FLAT_DOFS_PER_NODE * nodes > _FLAT_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "flat field mesh is limited to 1800 DOFs and 360 nodes")
    formulation = _choice(parameters["formulation"], "/model/formulation",
                          _FLAT_FORMULATIONS, "unsupported_formulation")
    parameters["material"] = _flat_field_material(parameters["material"], "/model/material")
    if parameters["orientation"] is not None:
        parameters["orientation"] = _flat_field_orientation(parameters["orientation"],
                                                            "/model/orientation")
    supports, loads = _flat_supports_loads(
        supports, loads, nodes, parameters["nx"], parameters["ny"],
        formulation == "mitc4_rectangle")
    return parameters, loads, supports


def _ply_material(value, path):
    """Validate one ply's inline isotropic/orthotropic block (no axis angle).

    The layer orientation lives on the ply, so unlike the schema 1.8 material
    block there is no ``axis_angle_deg`` and no ``transverse_shear_modulus``
    here; the transverse moduli are per-ply ``transverse_shear_13/23``.
    """
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    if "kind" not in value:
        raise ModelValidationError(_pointer(path, "kind"), "missing_field", "field is required")
    kind = _choice(value["kind"], _pointer(path, "kind"), ("isotropic", "orthotropic"),
                   "unsupported_material")
    if kind == "isotropic":
        row = _fields(value, path, ("kind", "young_modulus", "poisson_ratio"))
        first = _positive(row["young_modulus"], _pointer(path, "young_modulus"))
        poisson = _number(row["poisson_ratio"], _pointer(path, "poisson_ratio"))
        if not abs(poisson) < 1.0:
            raise ModelValidationError(
                _pointer(path, "poisson_ratio"), "invalid_value",
                "expected abs(nu) < 1 for a stable isotropic plane stress state")
        second, shear = first, first / (2.0 * (1.0 + poisson))
    else:
        row = _fields(value, path, ("kind", "young_modulus_1", "young_modulus_2",
                                    "poisson_ratio_12", "shear_modulus_12"))
        first = _positive(row["young_modulus_1"], _pointer(path, "young_modulus_1"))
        second = _positive(row["young_modulus_2"], _pointer(path, "young_modulus_2"))
        poisson = _number(row["poisson_ratio_12"], _pointer(path, "poisson_ratio_12"))
        shear = _positive(row["shear_modulus_12"], _pointer(path, "shear_modulus_12"))
        reason = stability_violation(first, second, poisson, shear)
        if reason is not None:
            raise ModelValidationError(_pointer(path, "poisson_ratio_12"), "invalid_value",
                                       f"plane-stress material rejected: {reason}")
    return {"kind": kind, "young_modulus_1": first, "young_modulus_2": second,
            "poisson_ratio_12": poisson, "shear_modulus_12": shear}


def _laminated_material(value, path):
    """Validate the schema 1.9 laminate material block (bottom-to-top plies)."""
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    row = _fields(value, path, ("kind", "plies"))
    _choice(row["kind"], _pointer(path, "kind"), ("laminate",), "unsupported_material")
    plies = row["plies"]
    if not isinstance(plies, (list, tuple)):
        raise ModelValidationError(_pointer(path, "plies"), "invalid_type",
                                   "expected an array of plies")
    if len(plies) < 1:
        raise ModelValidationError(_pointer(path, "plies"), "invalid_value",
                                   "a laminate needs at least one ply")
    if len(plies) > _LAMINATE_PLY_CAP:
        raise ModelValidationError(_pointer(path, "plies"), "size_limit",
                                   f"a laminate is limited to {_LAMINATE_PLY_CAP} plies")
    normalized = []
    for index, ply in enumerate(plies):
        ply_path = _pointer(_pointer(path, "plies"), index)
        ply_row = _fields(ply, ply_path, ("angle_deg", "thickness", "material"),
                          {"transverse_shear_13": None, "transverse_shear_23": None})
        angle = _number(ply_row["angle_deg"], _pointer(ply_path, "angle_deg"))
        if not -_FLAT_ANGLE_LIMIT <= angle < _FLAT_ANGLE_LIMIT:
            raise ModelValidationError(_pointer(ply_path, "angle_deg"), "invalid_value",
                                       "expected an angle in [-180, 180) degrees")
        thickness = ply_row["thickness"]
        if isinstance(thickness, bool) or not isinstance(thickness, (int, float, Decimal)):
            raise ModelValidationError(_pointer(ply_path, "thickness"), "invalid_value",
                                       "expected a positive finite number")
        thickness = _positive(thickness, _pointer(ply_path, "thickness"))
        material = _ply_material(ply_row["material"], _pointer(ply_path, "material"))
        entry = {"angle_deg": angle, "thickness": thickness, "material": material}
        for name in ("transverse_shear_13", "transverse_shear_23"):
            value = ply_row[name]
            entry[name] = (material["shear_modulus_12"] if value is None
                           else _positive(value, _pointer(ply_path, name)))
        normalized.append(entry)
    return {"kind": "laminate", "plies": normalized}


def _laminated(parameters, supports, loads):
    """Validate a schema 1.9 laminated plate declaration."""
    parameters = _fields(parameters, "/model", ("lx", "ly", "nx", "ny", "material"),
                         {"formulation": "q4_full", "shear_factor": 5 / 6, "orientation": None})
    for name in ("lx", "ly", "shear_factor"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    for name in ("nx", "ny"):
        parameters[name] = _count(parameters[name], f"/model/{name}", 2, _FLAT_NODE_LIMIT - 1)
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if _FLAT_DOFS_PER_NODE * nodes > _FLAT_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "laminated plate meshes are limited to 1800 DOFs "
                                   "and 360 nodes")
    formulation = _choice(parameters["formulation"], "/model/formulation",
                          _FLAT_FORMULATIONS, "unsupported_formulation")
    parameters["material"] = _laminated_material(parameters["material"], "/model/material")
    parameters["thickness"] = sum(ply["thickness"]
                                  for ply in parameters["material"]["plies"])
    if parameters["orientation"] is not None:
        parameters["orientation"] = _flat_field_orientation(parameters["orientation"],
                                                            "/model/orientation")
        if parameters["orientation"]["e3"][2] < 0.0:
            raise ModelValidationError(
                "/model/orientation/e2", "invalid_value",
                "orientation must be right-handed: plies stack bottom-to-top along "
                "e3 = e1 x e2 and a left-handed basis is rejected")
    supports, loads = _flat_supports_loads(
        supports, loads, nodes, parameters["nx"], parameters["ny"],
        formulation == "mitc4_rectangle")
    return parameters, loads, supports


def _stiffener_rib(value, path, nx, ny):
    """Validate one stiffener block and return its normalized form."""
    row = _fields(value, path,
                 ("axis", "line", "eccentricity", "section", "young_modulus",
                  "poisson_ratio"),
                 {"theory": "timoshenko", "shear_correction": None})
    axis = _choice(row["axis"], _pointer(path, "axis"), ("x", "y"), "invalid_value")
    limit = ny if axis == "x" else nx
    line = _count(row["line"], _pointer(path, "line"), 0, limit)
    eccentricity = _number(row["eccentricity"], _pointer(path, "eccentricity"))
    section = _frame3d_section(row["section"], _pointer(path, "section"))
    young_modulus = _positive(row["young_modulus"], _pointer(path, "young_modulus"))
    poisson = _number(row["poisson_ratio"], _pointer(path, "poisson_ratio"))
    if not 0.0 <= poisson < 0.5:
        raise ModelValidationError(_pointer(path, "poisson_ratio"), "invalid_value",
                                   "expected 0 <= poisson_ratio < 0.5")
    theory = _choice(row["theory"], _pointer(path, "theory"), ("euler", "timoshenko"),
                     "invalid_value")
    shear_correction = None
    if row["shear_correction"] is not None:
        shear_correction = _positive(row["shear_correction"],
                                      _pointer(path, "shear_correction"))
        if theory != "timoshenko":
            raise ModelValidationError(
                _pointer(path, "shear_correction"), "invalid_value",
                "shear_correction is only valid with theory timoshenko")
    return {"axis": axis, "line": line, "eccentricity": eccentricity,
            "section": section, "young_modulus": young_modulus,
            "poisson_ratio": poisson, "theory": theory,
            "shear_correction": shear_correction}


def _stiffened(parameters, supports, loads):
    """Validate a schema 1.10 stiffened plate declaration."""
    parameters = _fields(parameters, "/model",
                         ("lx", "ly", "thickness", "nx", "ny", "material", "stiffeners"),
                         {"formulation": "q4_full", "shear_factor": 5 / 6})
    for name in ("lx", "ly", "thickness", "shear_factor"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    for name in ("nx", "ny"):
        parameters[name] = _count(parameters[name], f"/model/{name}", 2, _FLAT_NODE_LIMIT - 1)
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if _FLAT_DOFS_PER_NODE * nodes > _FLAT_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "stiffened meshes are limited to 1800 DOFs "
                                   "and 360 nodes")
    formulation = _choice(parameters["formulation"], "/model/formulation",
                          _FLAT_FORMULATIONS, "unsupported_formulation")
    parameters["material"] = _flat_field_material(parameters["material"], "/model/material")
    stiffeners = parameters["stiffeners"]
    if not isinstance(stiffeners, (list, tuple)):
        raise ModelValidationError("/model/stiffeners", "invalid_type",
                                   "expected an array of stiffeners")
    if not stiffeners:
        raise ModelValidationError("/model/stiffeners", "invalid_value",
                                   "a stiffened plate needs at least one stiffener")
    if len(stiffeners) > _STIFFENER_CAP:
        raise ModelValidationError("/model/stiffeners", "size_limit",
                                   f"a model is limited to {_STIFFENER_CAP} stiffeners")
    ribs = [_stiffener_rib(rib, _pointer("/model/stiffeners", index),
                          parameters["nx"], parameters["ny"])
            for index, rib in enumerate(stiffeners)]
    if len({rib["axis"] for rib in ribs}) > 1:
        raise ModelValidationError("/model/stiffeners", "unsupported_constraint",
                                   "one rib direction per model (crossing rejected)")
    lines = [(rib["axis"], rib["line"]) for rib in ribs]
    if len(lines) != len(set(lines)):
        raise ModelValidationError("/model/stiffeners", "invalid_value",
                                   "duplicate stiffener line")
    parameters["stiffeners"] = ribs
    supports, loads = _flat_supports_loads(
        supports, loads, nodes, parameters["nx"], parameters["ny"],
        formulation == "mitc4_rectangle")
    return parameters, loads, supports


def _solid_count(value, path):
    """Segment count with the frozen 1.11 rule: non-integers are invalid_type."""
    if isinstance(value, bool) or type(value) not in (int, float, Decimal):
        raise ModelValidationError(path, "invalid_type", "expected an integer")
    number = _number(value, path)
    if not number.is_integer() or value != int(number):
        raise ModelValidationError(path, "invalid_type",
                                   "expected an integer segment count")
    if not 1 <= number <= 99:
        raise ModelValidationError(path, "invalid_value",
                                   f"expected an integer from 1 to 99")
    return int(number)


def _solid_vector3(value, path):
    """Three finite numbers; a wrong-length body or force is invalid_value."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ModelValidationError(path, "invalid_value",
                                   "expected three finite numbers")
    return [_number(item, _pointer(path, index)) for index, item in enumerate(value)]


def _solid_node(key, path, nodes):
    """Validate a 1-based decimal node key and return its zero-based index."""
    if not isinstance(key, str) or not key.isascii() or not key.isdigit():
        raise ModelValidationError(path, "invalid_value", "expected a node index")
    index = int(key)
    if str(index) != key or not 1 <= index <= nodes:
        raise ModelValidationError(path, "invalid_value",
                                   f"expected a node index from 1 to {nodes}")
    return index - 1


def _solid_material(value, path):
    """Validate the schema 1.11 isotropic solid material block."""
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    if "kind" not in value:
        raise ModelValidationError(_pointer(path, "kind"), "missing_field",
                                   "field is required")
    kind = _choice(value["kind"], _pointer(path, "kind"), ("isotropic",),
                   "unsupported_material")
    row = _fields(value, path, ("kind", "young_modulus", "poisson_ratio"))
    young = _positive(row["young_modulus"], _pointer(path, "young_modulus"))
    poisson = _number(row["poisson_ratio"], _pointer(path, "poisson_ratio"))
    if not -1.0 < poisson < 0.5:
        raise ModelValidationError(
            _pointer(path, "poisson_ratio"), "invalid_value",
            "expected -1 < nu < 0.5 for a stable isotropic solid")
    return {"kind": kind, "young_modulus": young, "poisson_ratio": poisson}


def _solid_face_nodes(nx, ny, nz, face):
    """Zero-based node ids on one block face (node planes carry the count)."""
    axis = {"x": 0, "y": 1, "z": 2}[face[0]]
    index = {"x_min": 0, "x_max": nx, "y_min": 0, "y_max": ny,
             "z_min": 0, "z_max": nz}[face]
    width, plane = nx + 1, (nx + 1) * (ny + 1)
    ids = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                if (i, j, k)[axis] == index:
                    ids.append(i + j * width + k * plane)
    return ids


def _solid_block(parameters, supports, loads):
    """Validate a schema 1.11 solid block declaration.

    The normalized form carries zero-based string node keys in
    ``supports.prescribed`` and ``loads.nodal``; the canonical projection of
    :func:`canonical_solid_input_hash` is frozen against that shape.
    """
    parameters = _fields(parameters, "/model",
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
    parameters["material"] = _solid_material(parameters["material"], "/model/material")

    supports = _fields(supports, "/supports", ("faces", "prescribed"))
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
                                           "DOF is already fixed by a face support")
            values[name] = number
        prescribed_rows[str(node)] = values
    supports = {"faces": face_rows, "prescribed": prescribed_rows}

    loads = _fields(loads, "/loads", ("nodal", "pressure", "body"))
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
                    _pointer(path, extra), "unknown_field", "only force is carried")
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
    return parameters, loads, supports


def _zigzag_dof_names(ply_count):
    """Per-node DOF names of the zig-zag layout (shared with anf.zigzag)."""
    names = [f"ux{a}" for a in range(4)]
    names += [f"cx{m}" for m in range(1, ply_count)]
    names += [f"uy{a}" for a in range(4)]
    names += [f"cy{m}" for m in range(1, ply_count)]
    names.append("w")
    return tuple(names)


def _zigzag_pattern_fixed(nx, ny, bending, mount, ply_count):
    """Node and DOF names fixed by the zig-zag support pattern.

    ``hard_simply_supported`` fixes ``w`` on the boundary; ``clamped`` adds
    every x-side DOF on the x-edges and every y-side DOF on the y-edges (the
    full clamp of the through-thickness expansion).  ``minimal`` removes the
    in-plane rigid modes through the membrane DOFs; ``edge_fixed`` fixes the
    membrane DOFs of every boundary node.
    """
    names = _zigzag_dof_names(ply_count)
    side = ply_count + 3
    fixed = set()
    width = nx + 1
    for j in range(ny + 1):
        for i in range(nx + 1):
            node = j * width + i
            on_x, on_y = i in (0, nx), j in (0, ny)
            if not (on_x or on_y):
                continue
            if bending == "clamped":
                if on_x:
                    fixed.update((node, name) for name in names[:side])
                if on_y:
                    fixed.update((node, name) for name in names[side:2 * side])
            fixed.add((node, "w"))
    if mount == "minimal":
        fixed.update({(0, "ux0"), (0, "uy0"), (nx, "uy0")})
    elif mount == "edge_fixed":
        for j in range(ny + 1):
            for i in range(nx + 1):
                if i in (0, nx) or j in (0, ny):
                    node = j * width + i
                    fixed.update({(node, "ux0"), (node, "uy0")})
    return fixed


def _zigzag_material(value, path):
    """Validate the schema 1.15 material block: 0/90 cross-ply, equal plies.

    Reuses the 1.9 laminate normalization and adds the zig-zag restrictions:
    plies at exactly 0 or 90 degrees (``invalid_angle``), a ply count of
    2..8 (``layer_count``) and one shared thickness (``invalid_value``).
    """
    material = _laminated_material(value, path)
    plies = material["plies"]
    if not 2 <= len(plies) <= _ZIGZAG_PLY_CAP:
        raise ModelValidationError(_pointer(path, "plies"), "layer_count",
                                   f"zig-zag plates hold 2..{_ZIGZAG_PLY_CAP} plies")
    for index, ply in enumerate(plies):
        ply_path = _pointer(_pointer(path, "plies"), index)
        if ply["angle_deg"] not in (0.0, 90.0):
            raise ModelValidationError(_pointer(ply_path, "angle_deg"),
                                       "invalid_angle",
                                       "zig-zag plates take 0 or 90 degree plies")
    if len({ply["thickness"] for ply in plies}) > 1:
        raise ModelValidationError(_pointer(path, "plies"), "invalid_value",
                                   "zig-zag plies must share one thickness")
    return material


def _zigzag_supports_loads(supports, loads, nodes, ply_count, nx, ny):
    """Normalize the schema 1.15 supports and loads blocks."""
    supports = _fields(supports, "/supports", ("bending",),
                       {"inplane_mount": "minimal", "prescribed": {}})
    bending = _choice(supports["bending"], "/supports/bending", _FLAT_BENDING,
                      "unsupported_support")
    mount = _choice(supports["inplane_mount"], "/supports/inplane_mount",
                    _FLAT_MOUNT, "unsupported_constraint")
    names = _zigzag_dof_names(ply_count)
    pattern = _zigzag_pattern_fixed(nx, ny, bending, mount, ply_count)
    prescribed = supports["prescribed"]
    if not isinstance(prescribed, Mapping):
        raise ModelValidationError("/supports/prescribed", "invalid_type",
                                   "expected an object")
    normalized = {}
    for key, row in prescribed.items():
        node_path = _pointer("/supports/prescribed", key)
        node = _flat_field_node(key, node_path, nodes)
        if not isinstance(row, Mapping):
            raise ModelValidationError(node_path, "invalid_type",
                                       "expected an object")
        for name, value in row.items():
            path = _pointer(node_path, name)
            if name not in names:
                raise ModelValidationError(path, "unsupported_constraint",
                                           f"unknown component {name!r}")
            if (node, name) in pattern:
                raise ModelValidationError(
                    path, "invalid_value",
                    "DOF is already fixed by the support pattern")
            normalized.setdefault(key, {})[name] = _number(value, path)
    supports = {"bending": bending, "inplane_mount": mount,
                "prescribed": normalized}

    loads = _fields(loads, "/loads", (), {"nodal": {}, "pressure": 0.0})
    nodal = loads["nodal"]
    if not isinstance(nodal, Mapping):
        raise ModelValidationError("/loads/nodal", "invalid_type",
                                   "expected an object")
    forces = {}
    for key, row in nodal.items():
        path = _pointer("/loads/nodal", key)
        _flat_field_node(key, path, nodes)
        row = _fields(row, path, ("force",))
        forces[key] = _vector3(row["force"], _pointer(path, "force"))
    loads = {"nodal": forces,
             "pressure": _number(loads["pressure"], "/loads/pressure")}
    return supports, loads


def _zigzag(parameters, supports, loads):
    """Validate a schema 1.15 zig-zag laminated plate declaration.

    ``nx >= 2`` and ``ny >= 1``: a one-element-wide row is the strip calibre
    of the cylindrical-bending battery and stays a legal declaration.  The
    mesh is limited to 2400 DOFs (``2n + 7`` DOFs per node).
    """
    parameters = _fields(parameters, "/model",
                         ("lx", "ly", "nx", "ny", "material"),
                         {"orientation": None})
    for name in ("lx", "ly"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    parameters["nx"] = _count(parameters["nx"], "/model/nx", 2,
                              _FLAT_NODE_LIMIT - 1)
    parameters["ny"] = _count(parameters["ny"], "/model/ny", 1,
                              _FLAT_NODE_LIMIT - 1)
    parameters["material"] = _zigzag_material(parameters["material"],
                                               "/model/material")
    ply_count = len(parameters["material"]["plies"])
    per_node = 2 * ply_count + 7
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if per_node * nodes > _ZIGZAG_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "zig-zag plate meshes are limited to "
                                   f"{_ZIGZAG_DOF_LIMIT} DOFs")
    parameters["thickness"] = sum(ply["thickness"]
                                   for ply in parameters["material"]["plies"])
    if parameters["orientation"] is not None:
        parameters["orientation"] = _flat_field_orientation(
            parameters["orientation"], "/model/orientation")
        if parameters["orientation"]["e3"][2] < 0.0:
            raise ModelValidationError(
                "/model/orientation/e2", "invalid_value",
                "orientation must be right-handed: plies stack bottom-to-top "
                "along e3 = e1 x e2 and a left-handed basis is rejected")
    supports, loads = _zigzag_supports_loads(
        supports, loads, nodes, ply_count, parameters["nx"], parameters["ny"])
    return parameters, loads, supports


def _zigzag_modal_material(value, path):
    """Validate the schema 1.16 material block: 1.15 plus per-ply density.

    Modal declarations carry mass, so every ply states its ``density``
    (kg/m^3, positive) as a required field; the 0/90 cross-ply, 2..8 ply
    and one-thickness rules are those of the 1.15 block.
    """
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    plies = value.get("plies")
    if not isinstance(plies, (list, tuple)):
        raise ModelValidationError(_pointer(path, "plies"), "invalid_type",
                                   "expected an array of plies")
    densities = []
    stripped = []
    for index, ply in enumerate(plies):
        ply_path = _pointer(_pointer(path, "plies"), index)
        if not isinstance(ply, Mapping) or "density" not in ply:
            raise ModelValidationError(_pointer(ply_path, "density"),
                                       "missing_field",
                                       "a modal ply states its density in kg/m^3")
        densities.append(_positive(ply["density"],
                                   _pointer(ply_path, "density")))
        stripped.append({key: item for key, item in ply.items()
                         if key != "density"})
    material = _zigzag_material({"kind": value.get("kind"), "plies": stripped},
                                path)
    for ply, density in zip(material["plies"], densities):
        ply["density"] = density
    return material


def _zigzag_modal(parameters, supports, loads):
    """Validate a schema 1.16 zig-zag modal declaration.

    The model block is the 1.15 envelope with a required per-ply density;
    a modal declaration carries no loads (the 1.4 precedent) and every
    prescribed support value must be zero (the 1.6 precedent).  ``nx >= 2``
    and ``ny >= 1`` keep the strip calibre legal; the 2400-DOF mesh cap of
    the 1.15 family applies unchanged.
    """
    parameters = _fields(parameters, "/model",
                         ("lx", "ly", "nx", "ny", "material"),
                         {"orientation": None})
    for name in ("lx", "ly"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    parameters["nx"] = _count(parameters["nx"], "/model/nx", 2,
                              _FLAT_NODE_LIMIT - 1)
    parameters["ny"] = _count(parameters["ny"], "/model/ny", 1,
                              _FLAT_NODE_LIMIT - 1)
    parameters["material"] = _zigzag_modal_material(parameters["material"],
                                                    "/model/material")
    ply_count = len(parameters["material"]["plies"])
    per_node = 2 * ply_count + 7
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if per_node * nodes > _ZIGZAG_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "zig-zag plate meshes are limited to "
                                   f"{_ZIGZAG_DOF_LIMIT} DOFs")
    parameters["thickness"] = sum(ply["thickness"]
                                  for ply in parameters["material"]["plies"])
    if parameters["orientation"] is not None:
        parameters["orientation"] = _flat_field_orientation(
            parameters["orientation"], "/model/orientation")
        if parameters["orientation"]["e3"][2] < 0.0:
            raise ModelValidationError(
                "/model/orientation/e2", "invalid_value",
                "orientation must be right-handed: plies stack bottom-to-top "
                "along e3 = e1 x e2 and a left-handed basis is rejected")
    if isinstance(loads, Mapping) and loads:
        raise ModelValidationError(
            _pointer("/loads", next(iter(loads))), "unknown_field",
            "a modal declaration carries no loads")
    supports, loads = _zigzag_supports_loads(
        supports, {}, nodes, ply_count, parameters["nx"], parameters["ny"])
    for key, row in supports["prescribed"].items():
        for name, value in row.items():
            if value != 0.0:
                raise ModelValidationError(
                    f"/supports/prescribed/{key}/{name}", "unsupported_constraint",
                    "modal supports must be zero displacements")
    return parameters, loads, supports


def _zigzag_buckling(parameters, supports, loads):
    """Validate a schema 1.17 zig-zag buckling declaration.

    The model block is the 1.15 envelope (buckling carries no mass, so no
    per-ply density); the loads block carries the in-plane compressive
    line load ``compression_nx`` (N/m, compression positive) and nothing
    else; every prescribed support value must be zero (the 1.6 precedent).
    ``nx >= 2`` ``ny >= 1`` keep the strip calibre legal; the 2400-DOF mesh
    cap of the 1.15 family applies unchanged.  The pre-buckling idealization
    (the y-symmetric uniform membrane state, uy == 0) and the uy-free
    buckling eigenproblem are solver semantics, not declaration rules --
    except that the declared supports must leave that state realizable:
    ``ux0`` may be fixed on the x = 0 column only
    (:func:`_zigzag_compression_anchor`).
    """
    parameters = _fields(parameters, "/model",
                         ("lx", "ly", "nx", "ny", "material"),
                         {"orientation": None})
    for name in ("lx", "ly"):
        parameters[name] = _positive(parameters[name], f"/model/{name}")
    parameters["nx"] = _count(parameters["nx"], "/model/nx", 2,
                              _FLAT_NODE_LIMIT - 1)
    parameters["ny"] = _count(parameters["ny"], "/model/ny", 1,
                              _FLAT_NODE_LIMIT - 1)
    parameters["material"] = _zigzag_material(parameters["material"],
                                               "/model/material")
    ply_count = len(parameters["material"]["plies"])
    per_node = 2 * ply_count + 7
    nodes = (parameters["nx"] + 1) * (parameters["ny"] + 1)
    if per_node * nodes > _ZIGZAG_DOF_LIMIT:
        raise ModelValidationError("/model", "size_limit",
                                   "zig-zag plate meshes are limited to "
                                   f"{_ZIGZAG_DOF_LIMIT} DOFs")
    parameters["thickness"] = sum(ply["thickness"]
                                  for ply in parameters["material"]["plies"])
    if parameters["orientation"] is not None:
        parameters["orientation"] = _flat_field_orientation(
            parameters["orientation"], "/model/orientation")
        if parameters["orientation"]["e3"][2] < 0.0:
            raise ModelValidationError(
                "/model/orientation/e2", "invalid_value",
                "orientation must be right-handed: plies stack bottom-to-top "
                "along e3 = e1 x e2 and a left-handed basis is rejected")
    loads = _fields(loads, "/loads", ("compression_nx",))
    compression = _positive(loads["compression_nx"], "/loads/compression_nx")
    supports, _ = _zigzag_supports_loads(
        supports, {}, nodes, ply_count, parameters["nx"], parameters["ny"])
    for key, row in supports["prescribed"].items():
        for name, value in row.items():
            if value != 0.0:
                raise ModelValidationError(
                    f"/supports/prescribed/{key}/{name}", "unsupported_constraint",
                    "buckling supports must be zero displacements")
    _zigzag_compression_anchor(supports, parameters["nx"])
    return parameters, {"compression_nx": compression}, supports


def _zigzag_compression_anchor(supports, nx):
    """Reject schema 1.17 supports that fix ``ux0`` off the x = 0 column.

    ``compression_nx`` enters as force-controlled end-line loads on the ux
    basis of the ``x = lx`` column, and the pre-buckling state is the uniform
    membrane shortening ``u_x = eps_0 x``.  Only its ``ux0`` component is
    nonzero -- ``eps_0 x`` at every node off ``x = 0`` -- so a fixed ``ux0``
    there turns part of the declared compression into a reaction and the
    pre-buckling stress is no longer the declared uniform state (measured on
    a simply supported 10x10 plate at a/h = 10: ``edge_fixed`` 26% off the
    analytic sigma_0 and N_cr reported 10.7% high; ``clamped`` drops the
    whole load and the solve fails with ``buckling_no_positive_factor``).
    ``clamped`` and ``edge_fixed`` fix ``ux0`` by pattern; a prescription can
    fix it node by node.  The higher ux basis functions are zero in the
    uniform state and stay free to pin anywhere.
    """
    if supports["bending"] == "clamped":
        raise ModelValidationError(
            "/supports/bending", "unsupported_constraint",
            "clamped edges fix the ux0 DOFs that carry compression_nx; "
            "a buckling declaration supports hard_simply_supported only")
    if supports["inplane_mount"] == "edge_fixed":
        raise ModelValidationError(
            "/supports/inplane_mount", "unsupported_constraint",
            "edge_fixed pins ux0 on the loaded x = lx column; compression_nx "
            "needs it free (minimal or prescribed_only)")
    for key, row in supports["prescribed"].items():
        if "ux0" in row and int(key) % (nx + 1):
            raise ModelValidationError(
                f"/supports/prescribed/{key}/ux0", "unsupported_constraint",
                "a prescribed ux0 off the x = 0 column blocks compression_nx; "
                "anchor the in-plane x translation on the x = 0 column")


def _frame3d_section(value, path):
    row = _fields(value, path, ("area", "iy", "iz", "j", "ip"))
    return {name: _positive(row[name], _pointer(path, name))
            for name in ("area", "iy", "iz", "j", "ip")}


def _frame3d_reference(value, path):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ModelValidationError(path, "invalid_type",
                                   "expected a three-component reference vector")
    reference = [_number(item, _pointer(path, index))
                 for index, item in enumerate(value)]
    if not any(reference):
        raise ModelValidationError(path, "invalid_value",
                                   "reference vector must be nonzero")
    return reference


def _frame3d_connections(value, path):
    if not isinstance(value, Mapping):
        raise ModelValidationError(path, "invalid_type", "expected an object")
    normalized = {}
    for end, rows in value.items():
        end_path = _pointer(path, end)
        if end not in ("i", "j"):
            raise ModelValidationError(end_path, "unsupported_connection",
                                       "end connections are allowed only at i or j")
        if not isinstance(rows, Mapping):
            raise ModelValidationError(end_path, "invalid_type",
                                       "expected an object")
        parsed = {}
        for component, entry in rows.items():
            entry_path = _pointer(end_path, component)
            if component not in ("rx", "ry", "rz"):
                raise ModelValidationError(
                    entry_path, "unsupported_connection",
                    "only rotational rx/ry/rz connections are supported")
            if not isinstance(entry, Mapping):
                raise ModelValidationError(entry_path, "invalid_type",
                                           "expected an object")
            kind = entry.get("kind")
            if kind == "release":
                _fields(entry, entry_path, ("kind",))
                parsed[component] = {"kind": "release"}
            elif kind == "rotational_spring":
                row = _fields(entry, entry_path, ("kind", "stiffness"))
                parsed[component] = {
                    "kind": "rotational_spring",
                    "stiffness": _positive(row["stiffness"],
                                           _pointer(entry_path, "stiffness"))}
            else:
                raise ModelValidationError(
                    entry_path, "unsupported_connection",
                    "expected release or rotational_spring")
        if parsed:
            normalized[end] = parsed
    return normalized


def _frame3d(parameters, loads):
    from .structures import _continuous, _known, _named

    parameters = _fields(parameters, "/model", ("nodes", "members", "supports"))
    nodes = {}
    seen = set()
    for name, value in _named(parameters["nodes"], "/model/nodes", 2, _SPATIAL_NODES):
        path = f"/model/nodes/{name}"
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ModelValidationError(path, "invalid_type",
                                       "expected coordinates [x, y, z]")
        point = tuple(_continuous(component, f"{path}/{index}")
                      for index, component in enumerate(value))
        if point in seen:
            raise ModelValidationError(path, "duplicate_node",
                                       "coordinates duplicate another node")
        nodes[name] = point
        seen.add(point)

    members = {}
    edges = set()
    connected = set()
    for name, value in _named(parameters["members"], "/model/members", 1,
                              _SPATIAL_SEGMENTS):
        path = f"/model/members/{name}"
        row = _fields(value, path,
                      ("kind", "i", "j", "young_modulus", "poisson_ratio", "section"),
                      {"elements": 1, "theory": "euler",
                       "reference_vector": [0.0, 0.0, 1.0],
                       "shear_correction": None, "density": None,
                       "end_connections": {}})
        kind = row["kind"]
        if not isinstance(kind, str):
            raise ModelValidationError(f"{path}/kind", "invalid_type",
                                       "expected a string")
        if kind in ("frame2d", "truss2d"):
            raise ModelValidationError(f"{path}/kind", "unsupported_member",
                                       "schema 1.7 accepts frame3d members only")
        if kind != "frame3d":
            raise ModelValidationError(f"{path}/kind", "unsupported_element",
                                       "expected frame3d")
        i, j = (_known(row[end], nodes, f"{path}/{end}", "node")
                for end in ("i", "j"))
        if i == j:
            raise ModelValidationError(f"{path}/j", "zero_length",
                                       "endpoints must be distinct")
        edge = frozenset((i, j))
        if edge in edges:
            raise ModelValidationError(path, "duplicate_member",
                                       "endpoints duplicate another member")
        edges.add(edge)
        connected.update(edge)

        young_modulus = _positive(row["young_modulus"],
                                  f"{path}/young_modulus")
        poisson_ratio = _number(row["poisson_ratio"], f"{path}/poisson_ratio")
        if not 0.0 <= poisson_ratio < 0.5:
            raise ModelValidationError(f"{path}/poisson_ratio", "invalid_value",
                                       "expected 0 <= poisson_ratio < 0.5")
        section = _frame3d_section(row["section"], f"{path}/section")
        elements = _count(row["elements"], f"{path}/elements", 1,
                          _SPATIAL_MEMBER_ELEMENTS)
        theory = _choice(row["theory"], f"{path}/theory", ("euler", "timoshenko"),
                         "unsupported_theory")
        shear_correction = None
        if theory == "timoshenko":
            shear_correction = (5.0 / 6.0 if row["shear_correction"] is None
                                else _positive(row["shear_correction"],
                                               f"{path}/shear_correction"))
        elif row["shear_correction"] is not None:
            raise ModelValidationError(
                f"{path}/shear_correction", "invalid_value",
                "shear_correction is only valid with theory timoshenko")
        reference = _frame3d_reference(row["reference_vector"],
                                       f"{path}/reference_vector")
        density = (None if row["density"] is None else
                   _positive(row["density"], f"{path}/density"))
        connections = _frame3d_connections(row["end_connections"],
                                           f"{path}/end_connections")
        member = {"kind": kind, "i": i, "j": j, "elements": elements,
                  "young_modulus": young_modulus, "poisson_ratio": poisson_ratio,
                  "section": section, "theory": theory,
                  "reference_vector": reference}
        if shear_correction is not None:
            member["shear_correction"] = shear_correction
        if density is not None:
            member["density"] = density
        if connections:
            member["end_connections"] = connections
        members[name] = member
    for name in nodes:
        if name not in connected:
            raise ModelValidationError(f"/model/nodes/{name}", "isolated_node",
                                       "node must belong to a member")

    node_count = len(nodes) + sum(member["elements"] - 1
                                  for member in members.values())
    segment_count = sum(member["elements"] for member in members.values())
    dof_count = len(_SPATIAL_DOF) * node_count
    if (node_count > _SPATIAL_NODES or segment_count > _SPATIAL_SEGMENTS
            or dof_count > _SPATIAL_DOFS):
        raise ModelValidationError(
            "/model", "size_limit",
            f"mesh limited to {_SPATIAL_NODES} nodes, {_SPATIAL_SEGMENTS} "
            f"segments and {_SPATIAL_DOFS} DOFs")

    supports = {}
    for name, value in _named(parameters["supports"], "/model/supports"):
        node_path = f"/model/supports/{name}"
        _known(name, nodes, node_path, "node")
        for key in value:
            if key not in _SPATIAL_DOF:
                raise ModelValidationError(f"{node_path}/{key}",
                                           "unsupported_constraint",
                                           "unknown support component")
        _fields(value, node_path, (), dict.fromkeys(_SPATIAL_DOF))
        if not value:
            raise ModelValidationError(node_path, "invalid_value",
                                       "expected at least one constraint")
        supports[name] = {key: _continuous(item, f"{node_path}/{key}")
                          for key, item in value.items()}

    for key in ("uniform_transverse", "member_line", "self_weight"):
        if isinstance(loads, Mapping) and key in loads:
            raise ModelValidationError(f"/loads/{key}", "unsupported_load",
                                       "schema 1.7 accepts nodal loads only")
    loads = _fields(loads, "/loads", (), {"nodal": {}})
    nodal = {}
    for name, value in _named(loads["nodal"], "/loads/nodal"):
        node_path = f"/loads/nodal/{name}"
        _known(name, nodes, node_path, "node")
        _fields(value, node_path, (), dict.fromkeys(_SPATIAL_FORCES))
        row = {}
        for key, item in value.items():
            number = _continuous(item, f"{node_path}/{key}")
            if number:
                row[key] = number
        if row:
            nodal[name] = row

    model = {"nodes": nodes, "members": members, "supports": supports}
    return model, {"nodal": nodal}, None


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return list(value)
    return value


_RAYLEIGH = "rayleigh"
_HARMONIC = "harmonic"
_TRANSIENT = "transient"
_BUCKLING = "buckling"
_FREQUENCY_LIMIT = 200
_STEP_LIMIT = 5000
_TIME_POINT_LIMIT = _STEP_LIMIT + 1
_STATE_LIMIT = 1_200_000


@dataclass(frozen=True, slots=True)
class Damping:
    """Rayleigh damping coefficients in their SI units."""

    alpha: float
    beta: float

    def to_dict(self):
        return {"kind": _RAYLEIGH, "alpha": self.alpha, "beta": self.beta}


@dataclass(frozen=True, slots=True)
class TimeGrid:
    """A validated uniform time grid with its materialized samples."""

    start_s: float
    end_s: float
    steps: int
    dt_s: float
    times_s: tuple

    def to_dict(self):
        return {"start_s": self.start_s, "end_s": self.end_s, "steps": self.steps}


@dataclass(frozen=True, slots=True)
class DynamicsOptions:
    """Validated harmonic or transient options, without any solver state."""

    kind: str
    damping: Damping
    frequencies_hz: tuple = ()
    time: TimeGrid | None = None
    initial_displacement: Mapping = field(
        default_factory=lambda: MappingProxyType({}))
    initial_velocity: Mapping = field(
        default_factory=lambda: MappingProxyType({}))

    def to_analysis_dict(self):
        if self.kind == _HARMONIC:
            return {"type": _HARMONIC,
                    "frequencies_hz": list(self.frequencies_hz),
                    "damping": self.damping.to_dict()}
        return {"type": _TRANSIENT, "time": self.time.to_dict(),
                "damping": self.damping.to_dict(),
                "initial_state": {"displacement": _plain(self.initial_displacement),
                                  "velocity": _plain(self.initial_velocity)}}


@dataclass(frozen=True, slots=True, init=False)
class ModelSpec:
    """An immutable, validated static declaration with explicit defaults."""

    schema_version: str
    problem_type: str
    model: Beam | Plate | Mapping
    loads: Mapping
    supports: Mapping | None
    mesh: StructureMesh | None
    analysis_type: str
    modes: int | None
    dynamics: DynamicsOptions | None

    def __init__(self, doc, *, _versions=("1.0", "1.1")):
        if isinstance(doc, (str, bytes)):
            doc = _decode_json(doc)
        supports_block = None
        if isinstance(doc, Mapping) and "supports" in doc:
            declared = doc.get("schema_version")
            if declared in ("1.8", "1.9", "1.10", "1.11", "1.15", "1.16", "1.17"):
                supports_block = doc["supports"]
                doc = {key: value for key, value in doc.items() if key != "supports"}
            elif declared is not None:
                # A declaration carrying the schema 1.8+ support block under
                # another version: report the version first.
                _choice(declared, "/schema_version", _versions, "unsupported_schema")
        doc = _fields(doc, "", ("schema_version", "problem_type", "units", "model", "loads", "analysis"))
        version = _choice(doc["schema_version"], "/schema_version", _versions,
                          "unsupported_schema")
        kinds = (_BEAM, _PLATE) if version == "1.0" else (_STRUCTURE,)
        if version == "1.7":
            kinds = (_SPATIAL,)
        if version == "1.8":
            kinds = (_FLAT_FIELD,)
        if version == "1.9":
            kinds = (_LAMINATED,)
        elif version == "1.10":
            kinds = (_STIFFENED,)
        elif version == "1.11":
            kinds = (_SOLID_BLOCK,)
        elif version == "1.15":
            kinds = (_ZIGZAG,)
        elif version == "1.16":
            kinds = (_ZIGZAG,)
        elif version == "1.17":
            kinds = (_ZIGZAG,)
        kind = _choice(doc["problem_type"], "/problem_type", kinds, "unsupported_problem")
        units = _fields(doc["units"], "/units", _SI)
        for name, expected in _SI.items():
            _choice(units[name], f"/units/{name}", (expected,), "unsupported_unit")
        dynamics = None
        state_block = None
        if version == "1.4":
            analysis = _fields(doc["analysis"], "/analysis", ("type",), {"modes": 6})
            _choice(analysis["type"], "/analysis/type", ("modal",), "unsupported_analysis")
            analysis_type, modes = "modal", _count(analysis["modes"], "/analysis/modes", 1, 20)
        elif version == "1.5":
            analysis_type, dynamics, state_block = _dynamics_analysis(doc["analysis"])
            modes = None
        elif version == "1.6":
            analysis = _fields(doc["analysis"], "/analysis", ("type",), {"modes": 4})
            _choice(analysis["type"], "/analysis/type", (_BUCKLING,), "unsupported_analysis")
            analysis_type, modes = _BUCKLING, _count(analysis["modes"], "/analysis/modes", 1, 20)
        elif version == "1.16":
            analysis = _fields(doc["analysis"], "/analysis", ("type",), {"modes": 6})
            _choice(analysis["type"], "/analysis/type", ("modal",), "unsupported_analysis")
            analysis_type, modes = "modal", _count(analysis["modes"], "/analysis/modes", 1, 20)
        elif version == "1.17":
            analysis = _fields(doc["analysis"], "/analysis", ("type",), {"modes": 3})
            _choice(analysis["type"], "/analysis/type", (_BUCKLING,), "unsupported_analysis")
            analysis_type, modes = _BUCKLING, _count(analysis["modes"], "/analysis/modes", 1, 20)
        else:
            analysis = _fields(doc["analysis"], "/analysis", ("type",))
            _choice(analysis["type"], "/analysis/type", ("static",), "unsupported_analysis")
            analysis_type, modes = "static", None
        mesh = None
        supports = None
        if kind == _FLAT_FIELD:
            if supports_block is None:
                raise ModelValidationError("/supports", "missing_field", "field is required")
            model, loads, supports = _flat_field(doc["model"], supports_block, doc["loads"])
        elif kind == _LAMINATED:
            if supports_block is None:
                raise ModelValidationError("/supports", "missing_field", "field is required")
            model, loads, supports = _laminated(doc["model"], supports_block, doc["loads"])
        elif kind == _STIFFENED:
            if supports_block is None:
                raise ModelValidationError("/supports", "missing_field", "field is required")
            model, loads, supports = _stiffened(doc["model"], supports_block, doc["loads"])
        elif kind == _SOLID_BLOCK:
            if supports_block is None:
                raise ModelValidationError("/supports", "missing_field", "field is required")
            model, loads, supports = _solid_block(doc["model"], supports_block, doc["loads"])
        elif kind == _ZIGZAG:
            if supports_block is None:
                raise ModelValidationError("/supports", "missing_field", "field is required")
            validator = (_zigzag_modal if version == "1.16" else
                         _zigzag_buckling if version == "1.17" else _zigzag)
            model, loads, supports = validator(doc["model"], supports_block, doc["loads"])
        elif kind == _SPATIAL:
            model, loads, mesh = _frame3d(doc["model"], doc["loads"])
        elif kind == _STRUCTURE:
            from .structures import _structure

            options = (None if dynamics is None else
                       {"kind": dynamics.kind, "time": dynamics.time})
            model, loads, mesh = _structure(doc["model"], doc["loads"], version,
                                            dynamics=options)
        else:
            model, loads = (_beam if kind == _BEAM else _plate)(doc["model"], doc["loads"])
            loads = {key: _number(value, f"/loads/{key}") for key, value in loads.items()}
        if version == "1.6":
            for name, row in model["supports"].items():
                for component, value in row.items():
                    if value != 0:
                        raise ModelValidationError(
                            f"/model/supports/{name}/{component}", "unsupported_constraint",
                            "buckling supports must be zero displacements")
        if dynamics is not None and dynamics.kind == _TRANSIENT:
            displacement, velocity = _initial_state(state_block, model)
            dynamics = replace(dynamics, initial_displacement=displacement,
                               initial_velocity=velocity)
            points = mesh.dof_count * (dynamics.time.steps + 1)
            if points > _STATE_LIMIT:
                raise ModelValidationError("/analysis/time", "time_budget_exceeded",
                                           f"at most {_STATE_LIMIT} DOF-time points are supported")
        object.__setattr__(self, "schema_version", version)
        object.__setattr__(self, "problem_type", kind)
        object.__setattr__(self, "model", _freeze(model))
        object.__setattr__(self, "loads", _freeze(loads))
        object.__setattr__(self, "mesh", mesh)
        object.__setattr__(self, "analysis_type", analysis_type)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "dynamics", dynamics)
        object.__setattr__(self, "supports", None if supports is None else _freeze(supports))
        if version in ("1.2", "1.3") and len(_json(self.to_dict()).encode("utf-8")) > _JSON_LIMIT:
            raise ModelValidationError("", "size_limit", "normalized JSON is limited to 1 MiB")

    def to_dict(self):
        """Return the normalized JSON-compatible declaration."""
        if self.dynamics is not None:
            analysis = self.dynamics.to_analysis_dict()
        else:
            analysis = {"type": self.analysis_type,
                        **({"modes": self.modes} if self.modes is not None else {})}
        doc = {
            "schema_version": self.schema_version, "problem_type": self.problem_type,
            "units": dict(_SI),
            "model": (asdict(self.model) if isinstance(self.model, (Beam, Plate))
                      else _plain(self.model)),
        }
        if self.supports is not None:
            doc["supports"] = _plain(self.supports)
        doc["loads"] = _plain(self.loads)
        doc["analysis"] = analysis
        return doc


def validate_model(doc):
    """Validate a schema 1.0 or 1.1 single-solve declaration."""
    return _validate_model(doc, ("1.0", "1.1"))


def validate_load_case_model(doc):
    """Validate a schema 1.2 or 1.3 declaration without solving the cases."""
    return _validate_model(doc, ("1.2", "1.3"))


def validate_modal_model(doc):
    """Validate a schema 1.4 modal declaration without assembling mass."""
    return _validate_model(doc, ("1.4",))


def validate_dynamics_model(doc):
    """Validate a schema 1.4 modal or 1.5 forced-dynamics declaration."""
    return _validate_model(doc, ("1.4", "1.5"))


def validate_buckling_model(doc):
    """Validate a schema 1.6 linear-buckling declaration."""
    return _validate_model(doc, ("1.6",))


def validate_frame3d_model(doc):
    """Validate a schema 1.7 spatial-structure declaration without solving."""
    return _validate_model(doc, ("1.7",))


def validate_flat_field_model(doc):
    """Validate a schema 1.8 flat composite field declaration without solving."""
    return _validate_model(doc, ("1.8",))


def validate_laminated_plate_model(doc):
    """Validate a schema 1.9 laminated plate declaration without solving."""
    return _validate_model(doc, ("1.9",))


def _validate_model(doc, versions):
    if type(doc) is not ModelSpec:
        return ModelSpec(doc, _versions=versions)
    _choice(doc.schema_version, "/schema_version", versions, "unsupported_schema")
    return doc


def _physical_inputs(model):
    if model.mesh is None:
        return input_parameters(model.model, **model.loads)
    payload = model.to_dict()
    del payload["schema_version"]
    payload["projection"] = "anf.planar_structure.v1"
    return payload


def canonical_input_hash(model):
    """Return the verification report's SHA-256 for the validated physical inputs."""
    return _describe_case(_physical_inputs(validate_model(model)))[0]


def canonical_modal_input_hash(model):
    """Return the SHA-256 for a validated schema 1.4 modal declaration."""
    return _describe_case(_physical_inputs(validate_modal_model(model)))[0]


def canonical_dynamics_input_hash(model):
    """Return the SHA-256 for a validated schema 1.4 or 1.5 declaration."""
    return _describe_case(_physical_inputs(validate_dynamics_model(model)))[0]


def canonical_buckling_input_hash(model):
    """Return the SHA-256 for a validated schema 1.6 buckling declaration."""
    return _describe_case(_physical_inputs(validate_buckling_model(model)))[0]


def canonical_frame3d_input_hash(model):
    """Return the SHA-256 for a validated schema 1.7 spatial declaration."""
    validated = _validate_model(model, ("1.7",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = "anf.spatial_structure.v1"
    return _describe_case(payload)[0]


def canonical_flat_field_input_hash(model):
    """Return the SHA-256 for a validated schema 1.8 flat field declaration."""
    validated = _validate_model(model, ("1.8",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = "anf.flat_plate_field.v1"
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def canonical_laminated_plate_input_hash(model):
    """Return the SHA-256 for a validated schema 1.9 laminated declaration."""
    validated = _validate_model(model, ("1.9",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = "anf.laminated_plate.v1"
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def validate_stiffened_plate_model(doc):
    """Validate a schema 1.10 stiffened plate declaration without solving."""
    return _validate_model(doc, ("1.10",))


def canonical_stiffened_plate_input_hash(model):
    """Return the SHA-256 for a validated schema 1.10 stiffened declaration."""
    validated = _validate_model(model, ("1.10",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = "anf.stiffened_plate.v1"
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def validate_solid_model(doc):
    """Validate a schema 1.11 solid block declaration without solving."""
    return _validate_model(doc, ("1.11",))


def canonical_solid_input_hash(model):
    """Return the SHA-256 for a validated schema 1.11 solid block declaration.

    The projection excludes solving options: dense and sparse solves of one
    declaration share the hash.
    """
    validated = _validate_model(model, ("1.11",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = _SOLID_PROJECTION
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def validate_laminated_plate_zz_model(doc):
    """Validate a schema 1.15 zig-zag plate declaration without solving."""
    return _validate_model(doc, ("1.15",))


def validate_laminated_plate_zz_modal_model(doc):
    """Validate a schema 1.16 zig-zag modal declaration without solving."""
    return _validate_model(doc, ("1.16",))


def canonical_laminated_plate_zz_input_hash(model):
    """Return the SHA-256 for a validated schema 1.15 zig-zag declaration.

    The projection excludes solving options: dense and sparse solves of one
    declaration share the hash.
    """
    validated = _validate_model(model, ("1.15",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = _ZIGZAG_PROJECTION
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def canonical_laminated_plate_zz_modal_input_hash(model):
    """Return the SHA-256 for a validated schema 1.16 zig-zag modal declaration.

    The projection excludes solving options: the returned mode count does
    not change the hash.
    """
    validated = _validate_model(model, ("1.16",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = _ZIGZAG_MODAL_PROJECTION
    return sha256(_json(payload).encode("utf-8")).hexdigest()


def validate_laminated_plate_zz_buckling_model(doc):
    """Validate a schema 1.17 zig-zag buckling declaration without solving."""
    return _validate_model(doc, ("1.17",))


def canonical_laminated_plate_zz_buckling_input_hash(model):
    """Return the SHA-256 for a validated schema 1.17 zig-zag buckling declaration.

    The projection excludes solving options: the returned mode count does
    not change the hash.
    """
    validated = _validate_model(model, ("1.17",))
    payload = validated.to_dict()
    del payload["schema_version"]
    payload["projection"] = _ZIGZAG_BUCKLING_PROJECTION
    return sha256(_json(payload).encode("utf-8")).hexdigest()
