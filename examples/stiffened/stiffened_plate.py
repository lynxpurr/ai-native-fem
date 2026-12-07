"""Uniform pressure on an eccentrically stiffened square plate (schema 1.10).

A single x-rib at mid-span, eccentric at z = 0.02 m along the field normal,
tied exactly to the coincident mesh nodes by the rigid-offset
multi-point constraints. The result is an in-memory object; the residual
gate, the interface recovery and the recorded deflection band are checked
here so the example fails loudly if the behaviour changes.
"""

from anf.coupling import assemble_coupled_structure

DECLARATION = {
    "schema_version": "1.10",
    "problem_type": "stiffened_plate",
    "units": {"length": "m", "force": "N", "stress": "Pa"},
    "model": {
        "lx": 1.0,
        "ly": 1.0,
        "nx": 12,
        "ny": 12,
        "thickness": 0.01,
        "material": {"kind": "isotropic", "young_modulus": 210e9,
                     "poisson_ratio": 0.3},
        "stiffeners": [
            {"axis": "x", "line": 6, "eccentricity": 0.02,
             "section": {"area": 6.0e-4, "iy": 1.0e-9, "iz": 1.8e-7,
                         "j": 1.8e-8, "ip": 1.85e-7},
             "young_modulus": 210e9, "poisson_ratio": 0.3,
             "theory": "timoshenko"},
        ],
        "formulation": "mitc4_rectangle",
        "shear_factor": 0.8333333333333334,
    },
    "supports": {"bending": "hard_simply_supported", "inplane_mount": "edge_fixed",
                 "prescribed": {}},
    "loads": {"nodal": {}, "pressure": 1.0e3},
    "analysis": {"type": "static"},
}


def main():
    result = assemble_coupled_structure(DECLARATION)
    centre = 6 * 13 + 6
    report = result.recovery[0]
    print(f"dofs                 {result.mesh.dof_count}")
    print(f"rib member count     {report.member_count}")
    print(f"centre w              {result.displacement[5 * centre + 2]:.6e} m")
    print(f"max end action        {abs(report.end_actions).max():.6e} N, N*m")
    print(f"max tie force row     {abs(report.tie_force).max():.6e} N, N*m")
    print(f"max drilling          {abs(report.beam_displacement[:, 5]).max():.3e} rad")
    print(f"strain energy         {result.strain_energy:.6e} N*m")
    print(f"relative residual     {result.relative_residual:.3e}")
    print(f"backward error        {result.backward_error:.3e}")
    print(f"verification status    {result.verification_status}")
    assert result.relative_residual <= 1e-8
    assert result.verification_status == "solved_unverified"
    # the recorded band of the frozen anchor family (Ritz reference 6.45e-5)
    assert 5.5e-5 <= result.displacement[5 * centre + 2] <= 7.5e-5


if __name__ == "__main__":
    main()