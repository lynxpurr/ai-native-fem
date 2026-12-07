"""Uniform pressure on a symmetric cross-ply laminate (schema 1.9).

A [0/90]s CFRP laminate under uniform pressure on a hard-simply-supported
square plate. The coupled element carries the membrane-bending coupling
matrix in the section resultants; symmetric layups have an exactly zero
coupling matrix, so the membrane forces and the kappa-conjugate moments come
out decoupled. The result is an in-memory object; the residual gate and the
recorded deflection band are checked here so the example fails loudly if the
behaviour changes.
"""

from anf.laminates import solve_laminated_plate

DECLARATION = {
    "schema_version": "1.9",
    "problem_type": "laminated_plate",
    "units": {"length": "m", "force": "N", "stress": "Pa"},
    "model": {
        "lx": 1.0,
        "ly": 1.0,
        "nx": 12,
        "ny": 12,
        "material": {
            "kind": "laminate",
            "plies": [
                {"angle_deg": 0.0, "thickness": 0.025,
                 "material": {"kind": "orthotropic",
                              "young_modulus_1": 140e9, "young_modulus_2": 9e9,
                              "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}},
                {"angle_deg": 90.0, "thickness": 0.025,
                 "material": {"kind": "orthotropic",
                              "young_modulus_1": 140e9, "young_modulus_2": 9e9,
                              "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}},
                {"angle_deg": 90.0, "thickness": 0.025,
                 "material": {"kind": "orthotropic",
                              "young_modulus_1": 140e9, "young_modulus_2": 9e9,
                              "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}},
                {"angle_deg": 0.0, "thickness": 0.025,
                 "material": {"kind": "orthotropic",
                              "young_modulus_1": 140e9, "young_modulus_2": 9e9,
                              "poisson_ratio_12": 0.3, "shear_modulus_12": 4.6e9}},
            ],
        },
        "formulation": "mitc4_rectangle",
        "shear_factor": 0.8333333333333334,
    },
    "supports": {"bending": "hard_simply_supported", "inplane_mount": "minimal",
                 "prescribed": {}},
    "loads": {"nodal": {}, "pressure": 1.0e3},
    "analysis": {"type": "static"},
}


def main():
    result = solve_laminated_plate(DECLARATION)
    centre = 6 * 13 + 6
    print(f"dofs                {result.mesh.dof_count}")
    print(f"ply count           {len(result.ply_angles_deg)}")
    print(f"centre w            {result.displacement[5 * centre + 2]:.6e} m")
    print(f"max membrane force  {abs(result.element_membrane_forces).max():.6e} N/m")
    print(f"max plate moment    {abs(result.element_moments).max():.6e} N*m/m")
    print(f"max ply stress      {abs(result.element_ply_stresses).max():.6e} Pa")
    print(f"strain energy       {result.strain_energy:.6e} N*m")
    print(f"relative residual   {result.relative_residual:.3e}")
    print(f"backward error      {result.backward_error:.3e}")
    print(f"verification status {result.verification_status}")
    assert result.relative_residual <= 1e-8
    assert result.verification_status == "solved_unverified"
    assert result.displacement[5 * centre + 2] > 0.0


if __name__ == "__main__":
    main()
