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

pub fn pow_ratio(value: f64, exp: Ratio8) -> f64 {
    value.powf(*exp.numer() as f64 / *exp.denom() as f64)
}

/// A unit system, defined by the SI size of each of its base units.
///
/// For atomic units, `mass_kg` is the electron mass in kilograms and `length_m` the Bohr radius
/// in meters.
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
    pub fn as_si(&self, dimension: Dimension) -> f64 {
        pow_ratio(self.mass_kg, dimension.mass)
            * pow_ratio(self.length_m, dimension.length)
            * pow_ratio(self.time_s, dimension.time)
            * pow_ratio(self.charge_c, dimension.charge)
            * pow_ratio(self.temperature_k, dimension.temperature)
            * pow_ratio(self.amount_mol, dimension.amount)
            * pow_ratio(self.luminous_intensity_cd, dimension.luminous_intensity)
    }

    pub fn from_si(&self, dimension: Dimension) -> f64 {
        1. / self.as_si(dimension)
    }
}

impl Default for UnitSystemTable {
    /// Default conversion from SI to SI
    fn default() -> Self {
        SI_TABLE
    }
}

pub const SI_TABLE: UnitSystemTable = UnitSystemTable {
    mass_kg: 1.,
    length_m: 1.,
    time_s: 1.,
    charge_c: 1.,
    temperature_k: 1.,
    amount_mol: 1.,
    luminous_intensity_cd: 1.,
};

#[derive(Debug, Clone, Copy)]
pub struct FundamentalConstantsSI {
    pub speed_of_light: f64,
    pub reduced_planck: f64,
    pub elementary_charge: f64,
    pub electron_mass: f64,
    pub electric_vacuum_permittivity: f64,
    pub boltzmann_constant: f64,
    pub fine_constant: f64,
}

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
