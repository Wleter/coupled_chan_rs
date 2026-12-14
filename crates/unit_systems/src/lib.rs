//! Physical units: converting input values to a chosen unit system.
//!
//! An input file gives a value together with its unit, for example `[10.0, "cm_inv"]` for an
//! energy. This crate turns such a value into a plain number in the unit system used for the
//! calculation, in practice Hartree atomic units.
//!
//! # Core concepts
//!
//! The crate is built in five layers; each one uses the previous ones.
//!
//! 1. **Dimension** ([`dimension::Dimension`]) — the kind of a quantity, written as exponents of
//!    the base quantities. Energy is `M L^2 t^-2`.
//! 2. **Unit system** ([`UnitSystemTable`]) — the size of each base unit in SI units. Together with
//!    a dimension it gives the size of any unit of the system; in atomic units the energy unit is
//!    the Hartree.
//! 3. **Quantity** ([`quantities::PhysQuantity`]) — a type standing for a physical quantity, such
//!    as `Energy` or `Length`. Quantities combine into new ones: `Energy * Power::<_, 6>(Length)`
//!    is the quantity of a C6 coefficient.
//! 4. **Unit** ([`quantities::Unit`], [`quantities::UnitRegistry`]) — a named unit with its size in
//!    SI units, such as `"eV"`. A registry holds the units of each quantity.
//! 5. **Value** ([`quantities::Scalar`]) — a number with the name of its unit. It is converted to a
//!    unit system by looking its unit up in a registry.
//!
//! # Converting a value
//!
//! ```
//! use unit_systems::SI_TABLE;
//! use unit_systems::quantities::phys_quantities::{
//!     Energy,
//!     Length,
//! };
//! use unit_systems::quantities::{
//!     Power,
//!     Scalar,
//!     Unit,
//!     UnitRegistry,
//! };
//!
//! // 1. Register the units that inputs may use.
//! let mut registry = UnitRegistry::default();
//! registry.insert(Energy, Unit::new("J", 1.0));
//! registry.extend(Length, &[Unit::new("m", 1.0), Unit::new("cm", 1e-2)]);
//!
//! // 2. Read a value. Its quantity is a compound one, so the unit is written as a formula.
//! let c2 = Scalar::new(3.0, Energy * Power::<_, 2>(Length), "J * cm^2");
//!
//! // 3. Convert it to the target unit system, here SI.
//! let value = c2.in_unit_system(&registry, &SI_TABLE);
//! assert!((value - 3e-4).abs() < 1e-18);
//! ```
//!
//! With feature `au`, the `atomic_units` module provides all three ingredients ready-made: the
//! atomic units table, a registry of common units and a global converter.
//!
//! How unit strings of compound quantities are written is described in
//! [`quantities`](quantities#unit-strings).
//!
//! # Errors
//!
//! Unit strings come from user input and may be wrong. Every operation that resolves a unit
//! exists in two forms:
//!
//! - `try_*` (e.g. [`try_in_unit_system`](quantities::Scalar::try_in_unit_system)) returns a
//!   [`UnitError`] saying which unit failed and why;
//! - the form without the prefix panics with the same message.
//!
//! # Features
//!
//! - `au` — the `atomic_units` module, re-exported at the crate root.
//! - `serde` — (de)serialization of [`Scalar`](quantities::Scalar) as `[value, "unit"]`.
//! - `schemars` — a JSON schema for [`Scalar`](quantities::Scalar). Requires `au`, because the
//!   schema lists the unit names of the global registry.

use crate::dimension::{
    Dimension,
    Ratio8,
};

#[cfg(feature = "au")]
pub mod atomic_units;
pub mod dimension;
mod error;
pub mod quantities;
#[cfg(feature = "au")]
pub use atomic_units::*;
pub use error::UnitError;

/// Returns `value` raised to the rational power `exp`.
///
/// A negative `value` with a fractional exponent gives `NaN`, as with [`f64::powf`].
///
/// # Examples
///
/// ```
/// use unit_systems::dimension::Ratio8;
/// use unit_systems::pow_ratio;
///
/// assert!((pow_ratio(8.0, Ratio8::new(2, 3)) - 4.0).abs() < 1e-15);
/// ```
pub fn pow_ratio(value: f64, exp: Ratio8) -> f64 {
    value.powf(*exp.numer() as f64 / *exp.denom() as f64)
}

/// A unit system, given by the size of each of its base units in SI units.
///
/// Each field is one base unit of the system expressed in the SI unit named in the field. In
/// atomic units, for example, `mass_kg` is the electron mass in kilograms and `length_m` the Bohr
/// radius in meters.
///
/// The size of any other unit of the system follows from its dimension, see [`Self::as_si`].
///
/// # Examples
///
/// ```
/// use unit_systems::dimension::Dimension;
/// use unit_systems::{
///     SI_TABLE,
///     UnitSystemTable,
/// };
///
/// // grams and centimetres, other base units as in SI
/// let cgs = UnitSystemTable {
///     mass_kg: 1e-3,
///     length_m: 1e-2,
///     ..SI_TABLE
/// };
/// // 1 erg = 1 g cm^2 / s^2 = 1e-7 J
/// assert!((cgs.as_si(Dimension::ENERGY) - 1e-7).abs() < 1e-22);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct UnitSystemTable {
    /// Base unit of mass, in kilograms.
    pub mass_kg: f64,

    /// Base unit of length, in meters.
    pub length_m: f64,

    /// Base unit of time, in seconds.
    pub time_s: f64,

    /// Base unit of charge, in coulombs.
    pub charge_c: f64,

    /// Base unit of temperature, in kelvins.
    pub temperature_k: f64,

    /// Base unit of amount of substance, in moles.
    pub amount_mol: f64,

    /// Base unit of luminous intensity, in candelas.
    pub luminous_intensity_cd: f64,
}

impl UnitSystemTable {
    /// Returns the size in SI units of this system's unit of `dimension`.
    ///
    /// It is the product of the base units raised to the exponents of `dimension`. For
    /// [`Dimension::ENERGY`] in atomic units this is the Hartree energy in joules.
    pub fn as_si(&self, dimension: Dimension) -> f64 {
        pow_ratio(self.mass_kg, dimension.mass)
            * pow_ratio(self.length_m, dimension.length)
            * pow_ratio(self.time_s, dimension.time)
            * pow_ratio(self.charge_c, dimension.charge)
            * pow_ratio(self.temperature_k, dimension.temperature)
            * pow_ratio(self.amount_mol, dimension.amount)
            * pow_ratio(self.luminous_intensity_cd, dimension.luminous_intensity)
    }

    /// Returns the factor converting an SI value of `dimension` to this system.
    ///
    /// It is the reciprocal of [`Self::as_si`].
    pub fn from_si(&self, dimension: Dimension) -> f64 {
        1. / self.as_si(dimension)
    }
}

impl Default for UnitSystemTable {
    /// Returns [`SI_TABLE`].
    fn default() -> Self {
        SI_TABLE
    }
}

/// The SI unit system: every base unit has size `1.0`.
pub const SI_TABLE: UnitSystemTable = UnitSystemTable {
    mass_kg: 1.,
    length_m: 1.,
    time_s: 1.,
    charge_c: 1.,
    temperature_k: 1.,
    amount_mol: 1.,
    luminous_intensity_cd: 1.,
};

/// A set of fundamental physical constants in SI units.
///
/// Unit systems and units are derived from it, e.g. the atomic units table (feature `au`).
#[derive(Debug, Clone, Copy)]
pub struct FundamentalConstantsSI {
    /// Speed of light in vacuum `c`, in m/s.
    pub speed_of_light: f64,
    /// Reduced Planck constant `ħ`, in J s.
    pub reduced_planck: f64,
    /// Elementary charge `e`, in C.
    pub elementary_charge: f64,
    /// Electron mass `m_e`, in kg.
    pub electron_mass: f64,
    /// Vacuum electric permittivity `ε0`, in F/m.
    pub electric_vacuum_permittivity: f64,
    /// Boltzmann constant `k_B`, in J/K.
    pub boltzmann_constant: f64,
    /// Fine-structure constant `α`, dimensionless.
    pub fine_constant: f64,
}

/// The CODATA 2022 recommended values of the fundamental constants.
///
/// Source: <https://physics.nist.gov/cuu/Constants/>.
pub const CODATA_2022: FundamentalConstantsSI = FundamentalConstantsSI {
    speed_of_light: 299_792_458.0,
    reduced_planck: 6.626_070_15e-34 / std::f64::consts::TAU,
    elementary_charge: 1.602_176_634e-19,
    electron_mass: 9.109_383_713_9e-31,
    electric_vacuum_permittivity: 8.854_187_818_8e-12,
    boltzmann_constant: 1.380_649e-23,
    fine_constant: 0.007_297_352_564_3,
};

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use num_traits::Pow;

    use super::*;

    const BASE_DIMENSIONS: [Dimension; 7] = [
        Dimension::MASS,
        Dimension::LENGTH,
        Dimension::TIME,
        Dimension::CHARGE,
        Dimension::TEMPERATURE,
        Dimension::AMOUNT,
        Dimension::LUMINOUS_INTENSITY,
    ];

    #[test]
    fn test_pow_ratio() {
        assert_approx_eq!(pow_ratio(8.0, Ratio8::new(2, 3)), 4.0, 1e-15);
        assert_approx_eq!(pow_ratio(4.0, Ratio8::new(-1, 2)), 0.5, 1e-15);
        assert_eq!(pow_ratio(3.0, Ratio8::from_integer(0)), 1.0);
    }

    #[test]
    fn test_unit_system_table() {
        // distinct primes, so a factor taken from the wrong field changes the result
        let table = UnitSystemTable {
            mass_kg: 2.0,
            length_m: 3.0,
            time_s: 5.0,
            charge_c: 7.0,
            temperature_k: 11.0,
            amount_mol: 13.0,
            luminous_intensity_cd: 17.0,
        };

        let expected = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0];
        for (dimension, expected) in BASE_DIMENSIONS.into_iter().zip(expected) {
            assert_approx_eq!(table.as_si(dimension), expected, 1e-15, "{dimension}");
            assert_approx_eq!(table.from_si(dimension), 1.0 / expected, 1e-15, "{dimension}");
        }

        assert_eq!(table.as_si(Dimension::DIMENSIONLESS), 1.0);
        // M L^2 t^-2 = 2 * 3^2 / 5^2
        assert_approx_eq!(table.as_si(Dimension::ENERGY), 18.0 / 25.0, 1e-15);
        assert_approx_eq!(table.from_si(Dimension::ENERGY), 25.0 / 18.0, 1e-15);
        // L^(-3/2) = 1 / (3 sqrt(3))
        let length_pow = Dimension::LENGTH.pow(Ratio8::new(-3, 2));
        assert_approx_eq!(table.as_si(length_pow), 1.0 / (3.0 * 3f64.sqrt()), 1e-15);
    }

    #[test]
    fn test_si_table() {
        for dimension in BASE_DIMENSIONS
            .into_iter()
            .chain([Dimension::ENERGY, Dimension::MAGNETIC_DIPOLE])
        {
            assert_eq!(SI_TABLE.as_si(dimension), 1.0, "{dimension}");
            assert_eq!(UnitSystemTable::default().as_si(dimension), 1.0, "{dimension}");
        }
    }

    #[test]
    fn test_codata_constants() {
        // fine-structure constant alpha = e^2 / (4 pi eps0 hbar c), consistency of the set
        let c = &CODATA_2022;
        let alpha = c.elementary_charge.powi(2)
            / (4.0 * std::f64::consts::PI * c.electric_vacuum_permittivity * c.reduced_planck * c.speed_of_light);
        assert_approx_eq!(alpha, c.fine_constant, 1e-9);
    }
}
