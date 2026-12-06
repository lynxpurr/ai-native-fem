"""Uniform pressure plus in-plane tension on a flat composite field (schema 1.8).

The membrane block and the plate bending block share one displacement field, so
this single declaration produces both membrane forces and plate moments. The
result is an in-memory object; the residual gate and the separated labels are
checked here so the example fails loudly if the behaviour changes.
"""

from anf.fields import solve_flat_field

DECLARATION = {
    "schema_version": "1.8",
    "problem_type": "flat_plate_field",
    "units": {"length": "m", "force": "N", "stress": "Pa"},
    "model": {
        "lx": 2.0,
        "ly": 1.0,
        "nx": 8,
        "ny": 4,
        "thickness": 0.05,
        "material": {"kind": "isotropic", "young_modulus": 210e9, "poisson_ratio": 0.3},
        "formulation": "q4_full",
        "shear_factor": 0.8333333333333334,
    },
    "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal"},
    "loads": {"nodal": {"18": {"force": [130.0, -75.0, 210.0]}}, "pressure": 800.0},
    "analysis": {"type": "static"},
}


def main():
    result = solve_flat_field(DECLARATION)
    centre = 2 * (8 + 1) + 4
    print(f"dofs                {result.mesh.dof_count}")
    print(f"centre w            {result.displacement[5 * centre + 2]:.6e} m")
    print(f"max membrane force  {abs(result.element_membrane_forces).max():.6e} N/m")
    print(f"max plate moment    {abs(result.element_moments).max():.6e} N*m/m")
    print(f"strain energy       {result.strain_energy:.6e} N*m")
    print(f"relative residual   {result.relative_residual:.3e}")
    print(f"backward error      {result.backward_error:.3e}")
    print(f"verification status {result.verification_status}")
    assert result.relative_residual <= 1e-8
    assert result.verification_status == "solved_unverified"
    assert result.displacement[5 * centre + 2] > 0.0


if __name__ == "__main__":
    main()
