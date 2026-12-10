# Todo list

Possible logic/numerical errors, unsoundness and style issues found while working on the code.
Missing documentation is not tracked here (for now).

Entry format: `- [ ] **crate** `file:line` — issue. Failing case / why it matters. (found: <commit>)`
Remove an entry once it is fixed (mention the fix in the change summary).

## Logic / numerical / soundness

- [ ] **cc_math_utils** `src/legendre.rs:9` — `legendre_polynomials(0, x)` panics: the result has
  length 1 but `p[1] = x` is always written. (found: b4dcc23)
- [ ] **cc_math_utils** `src/legendre.rs:34-37` — `associated_legendre_polynomials(j, m, x)` panics for
  `|m| == j` (writes `p[m_u + 1]` = `p[j + 1]`) and for `|m| > j` (writes `p[m_u]`). Should either
  handle these (return zeros above/at the edge) or document a precondition. (found: b4dcc23)
- [ ] **cc_math_utils** `src/lib.rs:59` — `brent_root_method` never checks that the initial bracket
  has a sign change; `RootError::RootOutside` is never returned. A bad bracket yields a wrong root
  or `NoConvergence` instead of a clear error. (found: b4dcc23)
- [ ] **unit_systems** `src/quantities.rs:232-253` — `Power::to_unit_system_logic` cannot parse a
  parenthesised fractional exponent: `"bohr^(-1/2)"` is trimmed to `"bohr^(-1/2"`, the numerator
  `"(-1"` fails to parse → panic. Only `"bohr^-1/2"` works, yet `Power`'s `Debug` prints the
  parenthesised form. Affects input of `Scalar<Power<Length, -1, 2>>`/`<-3, 2>`. (found: b4dcc23)
- [ ] **unit_systems** `src/quantities.rs:148,190,240-255,363,375` — malformed or unknown unit
  strings panic instead of returning an error. These strings come from user input (JSON); the
  schema restricts unit names only for registered quantities, so compound quantities
  (`Inv<Length>`, `Power<…>`) accept any string and crash the run on a typo. Consider `Result`.
  (found: b4dcc23)
- [ ] **unit_systems** `src/quantities.rs:298` — possible: `Scalar::in_unit_system` returns `0.0`
  before resolving the unit, so an invalid unit is silently accepted when the value is 0 but
  panics for any other value. Confirm whether the short-circuit is intentional. (found: b4dcc23)

## Style / structure

- [ ] **workspace** — error handling is inconsistent; a policy is proposed in `workspace.md`
  ("Error handling policy") and awaits the author's decision. Once decided, apply crate by crate,
  starting with `unit_systems`. (found: b4dcc23)
- [ ] **unit_systems** — make it a standalone crate: move the `JsonSchema` impl for `Scalar` out
  of `atomic_units` (no dependency on the global converter; `schemars` feature independent of
  `au`), and give unit parsing/lookup a `Result`-based API with a typed error (panicking
  wrappers optional). Supersedes the panic entry under Logic once done. (found: b4dcc23)

- [ ] **cc_math_utils** `src/lib.rs:8` — `interpolations` is gated behind feature `faer` but does not
  use `faer`, and no crate enables that feature, so the module is never compiled or tested.
  (found: b4dcc23)
- [ ] **unit_systems** `src/atomic_units.rs:57,68,96` — constants duplicated as literals instead of
  using `CODATA_2022`: eV (= `elementary_charge`), `m_e` (= `electron_mass`), speed of light in the
  Debye. `hartree` and `bohr` literals could likewise come from `ATOMIC_UNITS_TABLE`/its derivation
  so all units share one constant set. (found: b4dcc23)
- [ ] **unit_systems** `src/lib.rs:59-82` — `Default for UnitSystemTable` duplicates `SI_TABLE`;
  could return `SI_TABLE`. (found: b4dcc23)
- [ ] **unit_systems** `src/dimension.rs:42-43` — `DIMENSIONLESS` and `ONE` are identical constants;
  keep one (or make one an alias with a doc note). (found: b4dcc23)
- [ ] **unit_systems** `src/dimension.rs:21-39` — `Debug` and `Display` for `Dimension` repeat the
  same format; `Debug` could delegate to `Display`. (found: b4dcc23)
- [ ] **unit_systems** `src/lib.rs:20-40` — field comments of `UnitSystemTable` ("mass of 1
  kilogram") describe the opposite of what is stored (SI size of the system's base unit, e.g.
  `m_e` in kg). Misleading for anyone defining a new table. (found: b4dcc23)
- [ ] **unit_systems** `src/atomic_units.rs:114` — possible: `UNITS_CONVERTER` is wrapped in
  `RwLock` but nothing in the workspace writes to it; if runtime switching of the target system
  is not planned, a plain `LazyLock<UnitsConverter>` avoids lock handling. (found: b4dcc23)
