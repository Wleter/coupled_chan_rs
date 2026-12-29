<!-- synced: 1123b72 -->
# unit_systems

Physical dimensions, unit conversion and unit-tagged input values. A `Dimension` is a vector of
rational exponents over the seven SI base quantities; a `UnitSystemTable` gives the SI size of
each base unit of a target system. Quantities are zero-sized marker types implementing
`PhysQuantity`, composed at the type level with `Prod`/`Frac`/`Power`. Input values are
`Scalar<Q>` = (value, unit name), converted to the target system (atomic units in practice)
through a `UnitRegistry` of named units.

**Depends on (internal):** none (dev: `cc_math_utils`) · **Used by:** `atomic_systems`,
`cc_calculations`, `problems/*` (through `coupled_chan_rs`) (all with `au`, `serde`, `schemars`).
External: `num-rational`, `num-traits`, `thiserror`, optional `serde`, `schemars`.

**Features:** `au` — `atomic_units` module (re-exported at crate root); `serde` — (de)serialize
`Scalar`; `schemars` — `JsonSchema` for `Scalar`, implemented inside `atomic_units`, so only
active together with `au` (UNIT-1).

## Files

### `src/lib.rs`
Unit-system tables and fundamental constants.
- `pow_ratio(value, exp)` (fn) — `value^(numer/denom)` for a `Ratio8` exponent.
- `UnitSystemTable` (struct) — SI size of each base unit of a system; `as_si(dim)`, `from_si(dim)`, `Default` = SI.
- `SI_TABLE` (const) — identity table.
- `FundamentalConstantsSI` (struct) — c, ħ, e, m_e, ε0, k_B, α.
- `CODATA_2022` (const) — CODATA 2022 values of the above.

### `src/dimension.rs`
- `Ratio8` (type) — `num_rational::Ratio<i8>`, the exponent type.
- `Dimension` (struct) — exponents over the seven base quantities; base and derived constants (`ENERGY`, `MAGNETIC_FIELD`, …), `new`, `new_fractional`, `Mul`/`Div`/`Pow`.

### `src/quantities.rs`
Type-level quantities, unit registry and tagged scalars.
- `PhysQuantity` (trait) — `dimension()`, `to_unit_system_logic(unit, registry, system)` (overridable conversion factor).
- Private parsing helpers: `strip_outer_parens`, `split_top_level`, `parse_exponent`.
- `phys_quantity!(Name, DIM)` / `phys_quantity_ops!(Name)` (macros, exported) — define a quantity / only its `*`/`/` operators.
- `phys_quantities` (mod) — `Dimensionless`, `Mass`, `Length`, `Time`, `Energy`, `MagneticField`, ….
- `Prod<L, R>` / `Frac<L, R>` (structs) — product/quotient; unit string split at the last top-level `*` / `/`.
- `Power<L, N, M = 1>` (struct) — `L^(N/M)`, unit string `"<unit>^N"` / `"^N/M"` / `"^(N/M)"`; `Inv<L>` = `Power<L, -1>`.
- `Scalar<Q>` (struct) — `(value, unit name)`, serde as `[value, "unit"]`; `try_in_unit_system` / panicking `in_unit_system`.
- `Unit { name, to_si }` (struct) — a named unit and its SI size.
- `UnitRegistry` (struct) — quantity `TypeId` → `Unit`s; `insert`, `extend`, `get`, `try_get_unit` (case-insensitive).
- `UnitsConverter { registry, target_unit_system }` (struct) — `try_scalar_value` / panicking `scalar_value`.

### `src/error.rs`
- `UnitError` (enum, `#[non_exhaustive]`, re-exported) — `NoUnits`, `UnknownUnit`, `Malformed`, `ExponentMismatch`.

### `src/atomic_units.rs` (feature `au`)
- `atomic_units_table(constants)` (const fn) / `ATOMIC_UNITS_TABLE` (const) — Hartree atomic units from ħ, e, m_e, 4πε0.
- Unit lists `energy_units`, `mass_units`, `length_units`, `b_field_units`, `magnetic_moment_units`, `e_field_units`, `electric_dipole_units`.
- `unit_registry()` (fn) — registry with all lists above.
- `UNITS_CONVERTER` (static `LazyLock<RwLock<UnitsConverter>>`) — global converter to atomic units (UNIT-2).
- `units_converter()` (fn) — read guard on `UNITS_CONVERTER`; how other crates convert input (WS-2).
- `schemars` (mod, feature `schemars`) — `JsonSchema` for `Scalar<Q>`: `[number, string]`, string restricted to registered unit names.

## Conventions and invariants

- Intended as a standalone units crate, but shaped around `coupled_chan_cli` input (UNIT-1).
- Conversion factor for a value in unit `u` of quantity `Q`: `to_si(u) / system.as_si(Q::dimension())`.
- Temperature, amount and luminous intensity keep SI units in atomic units; Kelvin energies go via k_B.
- Only quantities in `unit_registry()` accept their own unit names; `Prod`/`Frac`/`Power` are
  parsed structurally and resolved component-wise (a compound right operand needs parentheses).
- `Scalar` with value `0.0` converts without resolving the unit (inputs use `[0.0, ""]`).
- Atomic-unit names (`"au"`, `"bohr"`, `"m_e"`, …) are derived from `CODATA_2022` so they convert
  to exactly 1.
- Compound quantities used in input elsewhere: `Inv<Length>`, `Power<Length, -1, 2>`, `Power<Length, -3, 2>`.
