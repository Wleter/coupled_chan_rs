# Test policy

Tests exist to catch wrong numbers, not to raise a coverage figure. A test is worth adding if a
plausible bug (sign, factor, off-by-one, wrong branch, lost precision) would make it fail.

## Layout

- Unit tests live in `#[cfg(test)] mod tests` at the bottom of the file they test, matching the
  existing style (`use super::*` or explicit imports, `test_<item>` names).
- Test the public API. Test a private helper directly only when its logic is tricky enough that a
  failure through the public API would be hard to diagnose.
- Shared fixtures go into a `#[cfg(test)] pub(crate) mod test_utils` of the crate, not copied
  between test modules.
- Tests must compile and pass both with no features and with `--all-features`; gate tests that
  need a feature with `#[cfg(feature = "...")]`.
- Keep them fast (well under a second per crate), deterministic (no randomness without a fixed
  seed) and free of file or network I/O.

- Integration tests in `crates/coupled_chan_cli/tests` run the program on `<system>_inputs`, which take the
  inputs of `example_inputs` as `defaults` and calculate a few points. Two exceptions hold only for them:
  they read and write files (in `CARGO_TARGET_TMPDIR`), and their reference values, which guard against
  regressions, may come from the program itself, calculated with another propagator and much smaller
  steps. State those settings next to the values. A changed value is a finding: explain it before
  updating it.

## What to check

1. **Reference values.** Every public function gets at least one comparison against an
   independent reference: a closed form, a published table (Abramowitz & Stegun, DLMF) or a
   high-precision evaluation. Name the source in a comment next to the values. Never use the
   function's own output as the reference.
2. **Identities over samples.** Where an identity holds (Wronskian, recurrence, symmetry,
   orthogonality, derivative vs. finite difference, a round trip), check it on a grid that spans
   the whole domain. It covers far more than a few hand-picked values.
3. **Every branch.** For piecewise implementations (region-dependent expansions, step-size
   rules), test each branch and both sides of every switch point, including continuity across it.
4. **Edges and errors.** Boundary inputs (`n = 0`, `n = 1`, empty input, interval endpoints,
   extreme arguments where overflow/underflow is the point of the method), documented
   preconditions (`#[should_panic(expected = "...")]` for intended panics) and every error
   variant a function can return.
5. **Regressions.** Every bug fix comes with a test that fails without the fix. Check that it
   does (temporarily revert, or reason it through explicitly in the summary). Mark it in its doc
   comment with a closing paragraph `Regression: <the bug and its symptom>.`, so a reader knows
   why the test exists; this is the one place where a doc describes a past bug (an exception to
   "No hidden context" in `doc-style.md`). The same applies when an existing test is extended
   to catch a fixed bug.

## Angular-momentum operators

Operators are composed from `spin_algebra::ops` theorem factors (see "Angular-momentum matrix
elements" in `SKILL.md`), so test in two layers:

1. **Theorem helpers** (`spin_algebra`): check each factor once against an elementary definition
   — `proj_z`/`ladder_*`/`dot`, closed-form `⟨l'm|cos θ|l m⟩`, or the operator built in an
   uncoupled basis and transformed to the coupled basis with Clebsch–Gordan coefficients
   (`spin_algebra::coupling`, `FactorOperator::transformed`).
2. **Operators** (`atomic_systems`): check assembly (subsystem, rank, selection-rule conditions,
   prefactors) by
   - comparing the operator matrix element by element with a reference built in an uncoupled
     basis spanning the same space, after the Clebsch–Gordan transformation (stronger than
     comparing spectra, which miss relative signs);
   - rotational invariance: every scalar operator has the spectrum of each total-M block
     contained, with multiplicity, in the neighbouring blocks;
   - physics prefactors against the Cartesian definition (products of `n̂`/`R̂` matrices built in
     a basis enlarged by one, then truncated) or known analytic eigenvalues.

The references use theorem factors as well, never hand-expanded phase formulas.

## Tolerances

- Use `cc_math_utils::assert_approx_eq!` (relative error measured against the *first* argument,
  absolute when either side is exactly zero). Put the computed value first and the trusted
  reference second, consistently within a test. Give it a message like `assert_eq!`
  (`"n = {n}, x = {x}"`) when it runs in a loop; the `iter =>`/`mat =>` forms append the failing
  index themselves. Don't write ad hoc comparison helpers.
- Near (but not at) a zero of the compared quantity a relative check is too strict; compare a
  quantity that stays away from zero (e.g. an identity) instead of loosening the tolerance.
- Choose the tolerance from the method's accuracy (stated or measured), not by loosening it until
  the test passes. If the measured error is much larger than expected, that is a finding — record
  it in the todo list instead of hiding it in the tolerance.
- Base a measured tolerance on the typical error over a small sweep of nearby parameters (start
  point, step, phase), with a margin of ~3×, not on a single run: round-off can make one point
  much luckier than its neighbours, and a tolerance fitted to it breaks on any harmless change.
- When a change makes a measured error worse, report it (before/after numbers, and whether it is
  systematic or noise, e.g. from such a sweep) before touching the tolerance; never change a
  tolerance silently to match the new number.
- For the propagators, `.claude/scripts/accuracy.sh` (~15 s) prints the typical and worst errors
  over such a sweep for a grid of step settings. For before/after numbers, check out the baseline
  commit in the testing worktree and add `--baseline <testing worktree>`, which prints only the
  rows that differ.

## Known, unfixed bugs

Don't add failing tests to the suite. Either fix the bug (if in scope) together with its test, or
leave it in the todo list. A test documenting a known bug may be added with
`#[ignore = "todo: <short description>"]` when it is useful to keep.
