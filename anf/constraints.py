"""Exact multi-point constraint rows for coincident beam-plate interfaces.

An :class:`MPCConstraint` is one exact linear master-slave block: slave DOF
values are eliminated by row substitution (``slaves = rows @ masters``), never
by penalty factors and never by Lagrange multipliers. :class:`RigidOffset`
specializes the block into the six-row tie of one eccentric stiffener line on
a flat field: the beam nodes coincide with the plate mesh nodes along the
line and the beam centroid sits at ``z = e`` along the field normal.

The kinematics follow the released plate and beam conventions: plate DOFs
``[u, v, w, beta_x, beta_y]`` with ``u(z) = u0 - z*beta_x``, and the beam's
field-axis components ``[u, v, w, theta_x, theta_y, theta_z]`` per node. Six
exact rows per coincident node (field axes):

    u_B = u_P - e*beta_x_P     v_B = v_P - e*beta_y_P     w_B = w_P
    theta_x_B = beta_y_P       theta_y_B = -beta_x_P
    theta_z_B = slope of the eccentric line: (v - e*beta_y) along an x-rib,
        -d/dy (u - e*beta_x) along a y-rib

The stitch is a forward difference at interior and first nodes; the last node
uses a positive-oriented backward difference, which maps a rigid drilling
field ``v = omega*x`` to ``+omega`` instead of the negative-oriented
``-omega``. The last-node orientation is part of the frozen tie semantics:
flipping it leaves every member block untouched but injects a spurious
torsional mode into the tied system (the free-system rigid-mode count then
reads five instead of six, with a pseudo-eigenvalue of the order GJ/L).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .fields import DOFS, DOFS_PER_NODE

__all__ = ["BEAM_DOFS_PER_NODE", "MPCConstraint", "RigidOffset"]

BEAM_DOFS_PER_NODE = 6


@dataclass(frozen=True, slots=True)
class MPCConstraint:
    """One exact linear master-slave constraint block: slaves = rows @ masters.

    ``masters`` are the master DOF indices (unique, ascending by convention)
    and ``rows`` the linear map of shape ``(slave_count, len(masters))`` whose
    row ``i`` expresses slave DOF ``i`` in the master values. The block is
    exact substitution: no penalty factor, no multiplier, no residual DOF.
    """

    masters: tuple[int, ...]
    rows: np.ndarray

    def __post_init__(self):
        masters = tuple(int(index) for index in self.masters)
        rows = np.asarray(self.rows, dtype=float)
        if len(set(masters)) != len(masters):
            raise ValueError("masters must be unique DOF indices")
        if rows.ndim != 2 or rows.shape[1] != len(masters):
            raise ValueError("rows must be a 2-D array with one column per master")
        if not np.isfinite(rows).all():
            raise ValueError("rows must be finite")
        object.__setattr__(self, "masters", masters)
        object.__setattr__(self, "rows", rows)

    @property
    def slave_count(self):
        """Number of eliminated slave DOFs."""
        return int(self.rows.shape[0])

    def master_indices(self):
        """Master DOF indices as an integer array, in scatter order."""
        return np.asarray(self.masters, dtype=int)

    def apply(self, master_values):
        """Slave values eliminated from the full master displacement vector."""
        return self.rows @ np.asarray(master_values, dtype=float)[self.master_indices()]

    def condense(self, slave_stiffness):
        """The slave block in the master basis: ``T^T K_slave T``."""
        slave_stiffness = np.asarray(slave_stiffness, dtype=float)
        if slave_stiffness.shape != (self.slave_count,) * 2:
            raise ValueError("slave stiffness must be square in the slave DOFs")
        return self.rows.T @ slave_stiffness @ self.rows


class RigidOffset:
    """The eccentric rigid-offset tie of one stiffener line (an MPC row set).

    Six exact rows per coincident beam node; see the module docstring for the
    kinematics and the orientation rule of the drilling stitch. The beam
    nodes run along the line in mesh order (an x-rib has ``nx + 1`` beam
    nodes, a y-rib ``ny + 1``), each carrying the six field-axis components
    ``[u, v, w, theta_x, theta_y, theta_z]``. ``beam_node_count`` is that
    count and :attr:`constraint` the tie as a generic
    :class:`MPCConstraint` over the touched plate DOFs.
    """

    def __init__(self, nx, ny, lx, ly, axis, line, eccentricity):
        if axis not in ("x", "y"):
            raise ValueError("axis must be x or y")
        if nx < 2 or ny < 2:
            raise ValueError("the mesh needs at least two elements per direction")
        if not 0 <= line <= (ny if axis == "x" else nx):
            raise ValueError("line index outside the mesh")
        if not math.isfinite(eccentricity):
            raise ValueError("eccentricity must be finite")
        self.axis = axis
        self.line = int(line)
        self.eccentricity = float(eccentricity)

        e = self.eccentricity
        width = nx + 1
        if axis == "x":
            spacing, beam_node_count = lx / nx, nx + 1
            slave_v, slave_b = "v", "beta_y"
        else:
            spacing, beam_node_count = ly / ny, ny + 1
            slave_v, slave_b = "u", "beta_x"
        # the y-rib slope is -d/dy, so the stitch sign flips with the axis
        outer = 1.0 / spacing if axis == "x" else -1.0 / spacing

        def plate_node(k):
            return self.line * width + k if axis == "x" else k * width + self.line

        entries = {}
        for k in range(beam_node_count):
            node = plate_node(k)
            row = BEAM_DOFS_PER_NODE * k
            # translations: the rigid arm about +e3, evaluated at z = e
            entries[(row + 0, node, "u")] = 1.0
            entries[(row + 0, node, "beta_x")] = -e
            entries[(row + 1, node, "v")] = 1.0
            entries[(row + 1, node, "beta_y")] = -e
            entries[(row + 2, node, "w")] = 1.0
            # in-plane rotations of the plate about the line
            entries[(row + 3, node, "beta_y")] = 1.0
            entries[(row + 4, node, "beta_x")] = -1.0
            # drilling: the slope of the eccentric line (forward difference;
            # at the last node a positive-oriented backward difference)
            if k == beam_node_count - 1:
                first, second = node, plate_node(k - 1)
            else:
                first, second = plate_node(k + 1), node
            entries[(row + 5, first, slave_v)] = outer
            entries[(row + 5, first, slave_b)] = -e * outer
            entries[(row + 5, second, slave_v)] = -outer
            entries[(row + 5, second, slave_b)] = e * outer

        masters = sorted({DOFS_PER_NODE * node + DOFS.index(name)
                          for _, node, name in entries})
        columns = {dof: column for column, dof in enumerate(masters)}
        rows = np.zeros((BEAM_DOFS_PER_NODE * beam_node_count, len(masters)))
        for (beam_dof, node, name), coefficient in entries.items():
            rows[beam_dof, columns[DOFS_PER_NODE * node + DOFS.index(name)]] = coefficient
        self._beam_node_count = beam_node_count
        self.constraint = MPCConstraint(tuple(masters), rows)

    @property
    def beam_node_count(self):
        """Number of coincident beam nodes on the line."""
        return self._beam_node_count