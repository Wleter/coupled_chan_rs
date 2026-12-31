# RM-17: compact wave functions

Goal: saved wave functions take less space, and norms and integrals from them are accurate. From the
author's request: save the curve as a spline.

## Subtasks

1. Norm and occupations as exact integrals of the interpolating quintic spline (`WaveFunction`, SCH-3) — done (294cd65).
2. Saving: `WaveFunction::reduced`, input field `wave_function_tolerance` (default 1e-6, 0 saves every point), metadata
   `spline_degree` — done (509838c).
3. Python: `cc_analysis.wave.WaveFunction` (values, integrals, overlaps of states on different grids; scipy as a new
   dependency, agreed by the author) — done (296ce45).

## Decisions

- Quintic spline through a subset of the propagated points; columns `distances` and `wave_function` stay, the spline
  degree goes to the metadata. All channels share the points. The reduced function is normalised again.
- The reduced form is the default, with a tolerance of 1e-6 relative to the largest `|psi|` (confirmed by the author).
- Rejected: cubic spline (up to 3x more points at 1e-6), quintic Hermite (fewer points, but 3 values per channel and
  derivatives needed from the propagators).
- `splrep` with degree 5 and no smoothing has the not-a-knot ends of scipy's `make_interp_spline(k=5)`, so both should
  give the same curve; checked by hand: the scipy norm of saved 2li6 states is 1 to 1e-15.

## Measurements

- Analytic Morse states (0, 10, 30 nodes), 1e-6: 1700-2000 points (`wave_ratio` 100) or 8400-9800 (500) reduce to 112-329.
- 2li6 `bound_propagation.json5` (Airy inwards, steps up to 10 bohr), near-threshold states at 300-700 G: the spline
  through all points agrees with a run with steps <= 0.05 bohr to 3e-7 - 7e-6 of the maximum, so values without
  derivatives are enough there.
- The same 2li6 states saved: 3290 points reduce to 201-233 at 1e-6 and 108-121 at 1e-4, file of 5 states 797 kB -> 61 kB / 35 kB;
  errors within the tolerance also between the points, no measurable change of the run time.
- Python on those 2li6 states: two states at the same field orthogonal to 2e-8, occupations equal to the saved ones to 2.4e-9.
- Hellmann-Feynman for 2li6 at 500 G (nodes 77, 78): `expectation(dH/dB)` minus the slope of the threshold equals the slope of the
  bound energy to 2.7e-7 and 1.0e-8 relative (`dH/dB` from the `hamiltonian terms` at 499.5 and 500.5 G).
