# Nonlinear formulation research (finite strain and combinations)

Status: **research record, no code.** This page states the theory boundary
that keeps the small-strain tooling from consuming finite-strain measures
(the ANF-020 acceptance condition AN3) and the staged verification program
that any future implementation design must pass before code exists. It
collects self-derived theory and public-source cross-checks only; original
research material stays private.

## Conjugate pairs and objectivity

Finite-strain elasticity pairs the Green–Lagrange strain with the second
Piola–Kirchhoff stress: their double contraction is the frame-indifferent
internal work per reference volume. Stress rates that are not objective
(Truesdell, Green–Naghdi and Lie derivatives are the standard objective
choices) break frame indifference of the incremental problem, and an
energy-conjugate mismatch between the strain measure and the stress
measure silently corrupts every equilibrium check built on it. The
corotational members of the nonlinear frame family are objective under
rigid rotation to machine precision while working with per-member small
strains — that objectivity is anchored (the continuation battery rotates
a whole model and reproduces the trace), but it is **not** a finite-strain
formulation: the member measures are chord stretch and relative end
rotations, and their additive use is valid only in the small-strain,
large-rotation regime.

## Why the small-strain return mapping cannot consume finite strain

The J2 material update (`anf.materials.update_small_strain`) consumes an
engineering small-strain increment under an additive split
`eps = eps_e + eps_p`. Feeding it Green–Lagrange components violates its
contract: the additive split has no finite-strain analogue, so the result
is neither objective nor energy-conjugate, and the yield surface loses
meaning. The finite-strain program is multiplicative: `F = F_e F_p`, a
trial state on the intermediate configuration, an exponential-map return
(the Simo program), and a consistent tangent derived for that map — none
of which is implemented here. Until a dedicated design record closes the
theory and its independent anchors, finite-strain and
geometric-plus-material combinations stay research status; in particular,
the combination must not be approved by reusing old snap-through curves
(the acceptance condition requires independent foundations).

## Staged verification gates for any future implementation

1. **Rigid rotation.** A pure rotation produces zero strain and the
   correct stress transformation under the finite-strain measures — the
   generalization of the continuation battery's rotation anchor.
2. **Uniaxial elastic/plastic tangent directional derivatives.** The
   small-strain leg is already carried by the public J2 battery
   (`tests/test_j2.py`: uniaxial segments, tangent finite differences,
   elastic-limit one-sided slopes); this gate covers the finite-strain
   combination leg.
3. **Independent foundations for the combination.** Geometric and
   material nonlinearity together need their own closed-form or
   independently computed references before any release candidate.

## Sources (existence and standard-form cross-checks)

- J.C. Simo (1988), "A framework for finite strain elastoplasticity based
  on maximum dissipation and the multiplicative decomposition",
  *Comput. Methods Appl. Mech. Eng.* 66:199–219 — the multiplicative
  program this page defers to.
- J.E. Marsden, T.J.R. Hughes (1983), *Mathematical Foundations of
  Elasticity*, Prentice-Hall — conjugate pairs and frame indifference.
- M.A. Crisfield (1991), *Non-linear Finite Element Analysis of Solids
  and Structures, Vol. 1*, Wiley — the arc-length family this module's
  chassis builds on.

All statements above are self-derived summaries; the sources serve as
existence and standard-form cross-checks, not as imported derivations.
