# Documentation style (Rust standard library conventions)

Goal: docs that read like `std`'s — terse first line, precise details, runnable examples.
Comment lines wrap at 100 columns (`comment_width` in rustfmt.toml).

## Structure of an item doc

```rust
/// Returns the log-derivative matrix propagated to `r`.
///
/// Propagation uses the Johnson log-derivative method with the step size chosen by the
/// propagator's [`StepStrategy`]. The returned reference is valid until the next call.
///
/// # Panics
///
/// Panics if `r` lies behind the current position in the propagation direction.
///
/// # Examples
///
/// ```
/// # use cc_propagator::*;
/// let sol = propagator.propagate_to(50.0);
/// assert!(sol.r >= 50.0);
/// ```
pub fn propagate_to(&mut self, r: f64) -> &Solution<R> { ... }
```

1. **Summary line**: one sentence, third person, present tense, ends with a period.
   Functions: "Returns …", "Creates …", "Computes …". Types: "A …" / "The …" noun phrase.
   It appears alone in module listings, so it must stand on its own.
2. **Details** (optional): behaviour, method, invariants, complexity if relevant.
3. **Sections**, in this order, only when they apply:
   - `# Errors` — for `Result`-returning functions: when each error occurs.
   - `# Panics` — every reachable panic from valid-looking input.
   - `# Safety` — mandatory for `unsafe fn`: what the caller must uphold.
   - `# Examples` — for public API where usage isn't trivial.

## Conventions

- Refer to items with intra-doc links: [`Operator`], [`Self::new`], [`crate::units::Energy`].
- Code, parameters, and values in backticks: `r`, `None`, `1e-6`.
- Physics/numerics: always state units and conventions (atomic units? reduced mass in which
  unit? row vs. column convention? which direction?). Write formulas in plain text or
  backticked ASCII (`L^2 / (2 m r^2)`); cite methods with a DOI link, as the codebase already does.
- Doctests must compile. Hide setup with `# ` lines; use `no_run` for expensive computations
  and `ignore` only as a last resort (explain why).
- Module/crate docs use `//!` at the top of `lib.rs`/`mod.rs`: one summary line, then what
  the module provides and how its main pieces fit together.
- Don't restate the signature ("Takes an f64 and returns an f64"). Document what the type
  system can't say.
- Trait docs describe the contract implementors must satisfy; impl blocks for std traits
  usually need no docs.
- Private items: doc comments only where the reason or invariant is non-obvious; plain `//`
  comments explain *why*, not *what*.

## No hidden context

Docs and comments describe the code as it is, to a reader who has never seen its history or the
conversation that produced it.

- Don't write relative to a previous version, a bug that was fixed, or an alternative that was
  considered ("now uses…", "instead of…", "no longer…", "used to stop…"). That belongs in the
  change summary or commit message. Exception: regression tests name the bug they guard against
  (see "Regressions" in `testing.md`).
- When code branches between methods, document every branch: which method is used in which
  case, and why it fits that case. Don't explain only the branch that changed.
  - Bad: "For `n <= x` the forward recurrence is stable; the backward recurrence would pick up
    `y_n` there." (Only one case; the reader is left to guess why the other branch exists.)
  - Good: "For `n <= x` the forward recurrence is used, otherwise the backward one. For
    `n <= x` … so forward is stable. For `n > x` … so backward suppresses `y_n`."
- Mentioning a rejected alternative is fine only as the objective reason for the current
  choice ("signs are compared directly because the product can underflow"), never as a story of
  what the code did before.
- Same for test comments: state what the case checks, not which past bug it caught.
