<!-- synced: b4dcc23 -->
# unit_systems

Physical dimensions, unit conversion and unit-tagged input values. A `Dimension` is a vector of
rational exponents over the seven SI base quantities; a `UnitSystemTable` gives the SI size of
each base unit of a target system. Quantities are zero-sized marker types implementing
`PhysQuantity`, composed at the type level with `Prod`/`Frac`/`Power`. Input values are
`Scalar<Q>` = (value, unit name), converted to the target system (atomic units in practice)
through a `UnitRegistry` of named units.

**Depends on (internal):** none (dev: `cc_math_utils`) · **Used by:** `atomic_systems`,
`cc_calculations`, `cc_problems` (all via the workspace dependency with `au`, `serde`, `schemars`).
External: `num-rational`, `num-traits`, optional `serde`, `schemars`.

**Features:** `au` — `atomic_units` module (re-exported at crate root); `serde` — (de)serialize
`Scalar`; `schemars` — `JsonSchema` for `Scalar` (implemented inside `atomic_units`, so it is
only active together with `au`).

## Files

### `src/lib.rs`
Unit-system tables and fundamental constants.
- `pow_ratio(value, exp)` (fn) — `value^(numer/denom)` for a `Ratio8` exponent.
- `UnitSystemTable` (struct) — SI size of one base unit of the system for each of mass, length,
  time, charge, temperature, amount, luminous intensity (e.g. `mass_kg = m_e` for atomic units).
  - `as_si(dimension)` — SI value of one system unit of `dimension`.
  - `from_si(dimension)` — reciprocal: system value of one SI unit.
  - `Default` — identity (SI → SI).
- `SI_TABLE` (const) — identity table.
- `FundamentalConstantsSI` (struct) — c, ħ, e, m_e, ε0, k_B, α.
- `CODATA_2022` (const) — CODATA 2022 values of the above.

### `src/dimension.rs`
- `Ratio8` (type) — `num_rational::Ratio<i8>`, the exponent type.
- `Dimension` (struct) — exponents `mass`, `length`, `time`, `charge`, `temperature`, `amount`,
  `luminous_intensity`; `Debug`/`Display` print `[M^a L^b t^c e^d T^e N^f J^g]`.
  - Base constants (`DIMENSIONLESS`/`ONE`, `MASS`, …) and derived ones (`VELOCITY`,
    `ACCELERATION`, `FORCE`, `ENERGY`, `ACTION`, `SURFACE`, `VOLUME`, `DENSITY`, `CURRENT`,
    `VOLTAGE`, `MAGNETIC_FIELD`, `ELECTRIC_FIELD`, `MAGNETIC_DIPOLE`, `ELECTRIC_DIPOLE`).
  - `new` (const fn, integer exponents), `new_fractional` (const fn, `Ratio8` exponents).
  - `Mul`/`Div` add/subtract exponents; `Pow<Ratio8>`/`Pow<i8>` scale them.

### `src/quantities.rs`
Type-level quantities, unit registry and tagged scalars.
- `PhysQuantity` (trait) — `dimension()`, `dimension_self(self)`, and
  `to_unit_system_logic(unit, registry, system)`: factor converting a value in `unit` to `system`
  (default: registry `to_si` × `system.from_si(dim)`; overridable for quantities without own units).
- `phys_quantity!(Name, DIM)` (macro, exported) — defines a unit struct implementing `PhysQuantity`
  plus `*`/`/` operators.
- `phys_quantity_ops!(Name)` (macro, exported) — only the `*`/`/` operators producing `Prod`/`Frac`.
- `phys_quantities` (mod) — `Dimensionless`, `Mass`, `Length`, `Time`, `Charge`, `Energy`, `Action`,
  `MagneticField`, `ElectricField`, `MagneticDipole`, `ElectricDipole`.
- `Prod<L, R>` / `Frac<L, R>` (structs) — product/quotient quantities; unit strings are split at the
  last `*` / `/` (left-associative, in the order of the type).
- `Power<L, N, M = 1>` (struct) — `L^(N/M)`; unit string `"<unit>^N"` or `"<unit>^N/M"`, exponent must
  match the type exactly. `Inv<L>` (type) = `Power<L, -1>`.
- `Scalar<Q>` (struct) — `(value, unit name, Q)`; serde as a 2-element array `[value, "unit"]`.
  - `new`, `in_unit_system(registry, system)` (0.0 short-circuits), `scale`, `is_positive`,
    `is_negative`, `is_zero`, `unit_name`. `PartialEq` compares value and unit string literally.
- `Unit { name, to_si }` (struct) — a named unit and its SI size.
- `UnitRegistry` (struct) — `TypeId` of quantity → list of `Unit`s; `insert`, `extend`, `get`
  (panics if none), `get_checked`, `get_unit` (case-insensitive name lookup, panics if missing).
- `UnitsConverter { registry, target_unit_system }` (struct) — `scalar_value(&Scalar)`.

### `src/atomic_units.rs` (feature `au`)
- `atomic_units_table(constants)` (const fn) — Hartree atomic units derived from ħ, e, m_e, 4πε0.
- `ATOMIC_UNITS_TABLE` (const) — the table for `CODATA_2022`.
- Unit lists: `energy_units` (au/Hartree, Kelvin, eV, cm_inv, Hz…THz), `mass_units` (m_e, u),
  `length_units` (nm, pm, bohr, Angstrom), `b_field_units` (Gauss, Tesla),
  `magnetic_moment_units` (mu_bohr, mu_nuclear), `e_field_units` (V/m, V/cm, kV/cm),
  `electric_dipole_units` (D, Debye).
- `unit_registry()` (fn) — registry with all lists above.
- `UNITS_CONVERTER` (static `LazyLock<RwLock<UnitsConverter>>`) — global converter targeting atomic units.
- `units_converter()` (fn) — read guard on `UNITS_CONVERTER`; this is how other crates convert input.
- `schemars` (mod, feature `schemars`) — `JsonSchema` for `Scalar<Q>`: `[number, string]`, with the
  string restricted to an enum of registered unit names when `Q` has registered units.

## Design intent vs. current state

Intended as a general-purpose, standalone units crate. In practice it is shaped around
`coupled_chan_cli`: the `JsonSchema` impl for `Scalar` lives in `atomic_units` and reads the
global `UNITS_CONVERTER` (so `schemars` silently requires `au`), unit names are tied to the CLI
input format, and parsing errors panic instead of returning errors. See the error handling policy
in `workspace.md` and the related todo entries.

## Conventions and invariants

- Conversion factor for a value in unit `u` of quantity `Q`: `to_si(u) / system.as_si(Q::dimension())`.
- Temperature, amount and luminous intensity keep their SI units in atomic units (table entries `1.0`);
  energies in Kelvin are converted via k_B.
- Only quantities registered in `unit_registry()` accept their own unit names; compound quantities
  (`Prod`, `Frac`, `Power`) are parsed from the string structurally and resolved component-wise.
- Compound quantities used in input elsewhere: `Inv<Length>`, `Power<Length, -1, 2>`,
  `Power<Length, -3, 2>`.
- Unit and parse errors panic (no `Result` in the conversion API).
