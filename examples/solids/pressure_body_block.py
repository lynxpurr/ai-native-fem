"""Face pressure and body force on a cantilevered solid block (schema 1.11).

A structured axis-aligned Hex8 block, fully fixed on one end face, carrying a
positive face pressure on the top (positive pressure acts against the outward
normal, so it presses into the solid) and its own weight as a uniform body
force. The example is self-verifying: the solve itself enforces the residual
gate, and the checks below re-verify global equilibrium, the load total, the
stress-recovery labels and recorded response bands, so the example fails
loudly if the behaviour changes. The result stays ``solved_unverified``:
"Full" in ``Hex8Full`` refers to the integration rule, not to a verified
field.
"""

from anf.solid import recover_solid_field, solve_solid

DECLARATION = {
    "schema_version": "1.11",
    "problem_type": "solid_block",
    "units": {"length": "m", "force": "N", "stress": "Pa"},
    "model": {
        "lx": 0.6, "ly": 0.4, "lz": 0.2, "nx": 6, "ny": 4, "nz": 3,
        "material": {"kind": "isotropic", "young_modulus": 210e9,
                     "poisson_ratio": 0.3},
    },
    "supports": {"faces": [{"face": "x_min", "components": ["ux", "uy", "uz"]}],
                 "prescribed": {}},
    "loads": {"nodal": {}, "pressure": [{"face": "z_max", "value": 5.0e3}],
              "body": [0.0, 0.0, -9.8e3]},
    "analysis": {"type": "static"},
}

PRESSURE_TOTAL = -5.0e3 * 0.6 * 0.4        # -p * A on z_max against +n_out
BODY_TOTAL = -9.8e3 * 0.6 * 0.4 * 0.2      # b * V
TIP_DEFLECTION = -7.6306e-7                # recorded band centre, m
VON_MISES_MAX = 1.1378e5                   # recorded band centre, Pa


def main():
    result = solve_solid(DECLARATION)
    field = recover_solid_field(result)

    elements = result.elements.shape[0]
    assert result.mesh.node_count == 140 and result.mesh.dof_count == 420
    assert elements == 72 and result.verification_status == "solved_unverified"

    # global equilibrium: the reactions balance the applied load total
    total_fz = float(result.reactions.reshape(-1, 3)[:, 2].sum())
    applied_fz = PRESSURE_TOTAL + BODY_TOTAL
    assert abs(total_fz + applied_fz) <= 1e-9 * abs(applied_fz)

    # the tip face moves against the loads; the recorded band catches drift
    tip_nodes = result.mesh.face_nodes("x_max")
    deflection = min(result.displacement.reshape(-1, 3)[node, 2]
                     for node in tip_nodes)
    assert deflection < 0.0
    assert abs(deflection - TIP_DEFLECTION) <= 0.05 * abs(TIP_DEFLECTION)

    # stress labels: eight Gauss points and eight corners per element, no
    # averaging; von Mises is strictly positive under this load
    assert field.gauss_stress.shape == (8 * elements, 6)
    assert field.corner_stress.shape == (8 * elements, 6)
    assert field.points_per_element == 8
    peak = float(field.gauss_von_mises.max())
    assert abs(peak - VON_MISES_MAX) <= 0.05 * VON_MISES_MAX

    print("solid block: 420 DOFs, 72 Hex8Full elements")
    print(f"tip deflection {deflection:.6e} m (recorded {TIP_DEFLECTION:.4e})")
    print(f"strain energy {result.strain_energy:.6e} N*m, "
          f"relative residual {result.relative_residual:.2e}")
    print(f"max Gauss von Mises {peak:.6e} Pa "
          f"(recorded {VON_MISES_MAX:.4e})")
    print("status:", result.verification_status)


if __name__ == "__main__":
    main()
