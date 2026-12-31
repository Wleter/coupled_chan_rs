# RM-17: compact wave functions

Goal: saved wave functions take less space, and norms and integrals from them are accurate. From the
author's request: save the curve as a spline.

## Subtasks

1. Norm and occupations as exact integrals of the interpolating quintic spline (`WaveFunction`, SCH-3) — done (294cd65).
2. Saving: `WaveFunction` reduced to the points whose quintic spline reproduces the dropped ones, optional input
   field for the tolerance, option to save every point — todo.
3. Python: helper that rebuilds the spline (values, integrals, overlaps of states on different grids) — todo.

## Decisions

- Quintic spline through a subset of the propagated points; columns `distances` and `wave_function` stay, the spline
  degree goes to the metadata. All channels share the points. The reduced function is normalised again.
- The reduced form is the default, with a tolerance of 1e-6 relative to the largest `|psi|` (confirmed by the author).
- Rejected: cubic spline (up to 3x more points at 1e-6), quintic Hermite (fewer points, but 3 values per channel and
  derivatives needed from the propagators).
- `splrep` with degree 5 and no smoothing has the not-a-knot ends of scipy's `make_interp_spline(k=5)`, so both should
  give the same curve; to be tested in subtask 3.

## Measurements

- Analytic Morse states (0, 10, 30 nodes), 1e-6: 1700-2000 points (`wave_ratio` 100) or 8400-9800 (500) reduce to 112-329.
- 2li6 `bound_propagation.json5` (Airy inwards, steps up to 10 bohr), near-threshold states at 300-700 G: the spline
  through all points agrees with a run with steps <= 0.05 bohr to 3e-7 - 7e-6 of the maximum, so values without
  derivatives are enough there.
