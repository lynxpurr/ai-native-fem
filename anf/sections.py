"""Explicit section constants for three-dimensional members."""

from dataclasses import dataclass
import math

from ._linear import positive


@dataclass(frozen=True, slots=True)
class Section:
    """Linear section constants in SI units.

    ``iy`` and ``iz`` are the second moments about the local y and z axes,
    ``j`` is the St. Venant torsion constant used by the stiffness, and ``ip``
    is the mass polar second moment used by the consistent mass.  ``j`` and
    ``ip`` are separate inputs: a solid circle has ``j == ip``, a general
    section does not, and neither may stand in for the other.
    """

    area: float
    iy: float
    iz: float
    j: float
    ip: float

    def __post_init__(self):
        for name in ("area", "iy", "iz", "j", "ip"):
            object.__setattr__(self, name, positive(getattr(self, name), name))

    @classmethod
    def from_circle(cls, diameter):
        """Return the exact constants of a solid circular section."""
        diameter = positive(diameter, "diameter")
        area = math.pi * diameter**2 / 4
        second = math.pi * diameter**4 / 64
        polar = math.pi * diameter**4 / 32
        return cls(area, second, second, polar, polar)
