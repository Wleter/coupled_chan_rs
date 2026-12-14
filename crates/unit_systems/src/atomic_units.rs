//! Hartree atomic units, ready to use (feature `au`).
//!
//! This module provides everything needed to convert input values to atomic units:
//!
//! 1. the unit system, [`ATOMIC_UNITS_TABLE`];
//! 2. a registry of common units, [`unit_registry`];
//! 3. a global converter combining the two, [`units_converter`].
//!
//! All items are re-exported at the crate root.
//!
//! # Available units
//!
//! | Quantity         | Unit names                                   |
//! |------------------|----------------------------------------------|
//! | `Energy`         | `au`, `Hartree`, `Kelvin`, `eV`, `cm_inv`, `Hz`, `kHz`, `MHz`, `GHz`, `THz` |
//! | `Mass`           | `m_e`, `u`                                   |
//! | `Length`         | `nm`, `pm`, `bohr`, `Angstrom`               |
//! | `MagneticField`  | `Gauss`, `Tesla`                             |
//! | `MagneticDipole` | `mu_bohr`, `mu_nuclear`                      |
//! | `ElectricField`  | `V/m`, `V/cm`, `kV/cm`                       |
//! | `ElectricDipole` | `D`, `Debye`                                 |
//!
//! Energies given as a temperature (`Kelvin`), wave number (`cm_inv`) or frequency (`Hz`, ...)
//! are converted with `k_B`, `h c` and `h`. Constants are from [`CODATA_2022`].
//!
//! # Examples
//!
//! ```
//! use unit_systems::atomic_units::units_converter;
//! use unit_systems::quantities::Scalar;
//! use unit_systems::quantities::phys_quantities::Length;
//!
//! let r = Scalar::new(1.0, Length, "Angstrom");
//! let r_au = units_converter().scalar_value(&r);
//! assert!((r_au - 1.889_726_125).abs() < 1e-8);
//! ```

use std::f64::consts::{
    PI,
    TAU,
};
use std::sync::{
    LazyLock,
    RwLock,
    RwLockReadGuard,
};

use crate::dimension::Dimension;
use crate::quantities::phys_quantities::*;
use crate::quantities::{
    Unit,
    UnitRegistry,
    UnitsConverter,
};
use crate::{
    CODATA_2022,
    FundamentalConstantsSI,
    UnitSystemTable,
};

/// Returns the Hartree atomic units table for the given fundamental constants.
///
/// The base units are:
///
/// | Base quantity | Unit                                          |
/// |---------------|-----------------------------------------------|
/// | mass          | electron mass `m_e`                           |
/// | charge        | elementary charge `e`                         |
/// | length        | Bohr radius `a_0 = 4π ε0 ħ^2 / (m_e e^2)`      |
/// | time          | `ħ / E_h`, with Hartree energy `E_h = ħ^2 / (m_e a_0^2)` |
/// | others        | SI units (size `1.0`)                         |
pub const fn atomic_units_table(constants: &FundamentalConstantsSI) -> UnitSystemTable {
    // defining constants
    let hbar = constants.reduced_planck;
    let e = constants.elementary_charge;
    let m_e = constants.electron_mass;
    let permittivity = 4.0 * PI * constants.electric_vacuum_permittivity;

    let bohr = permittivity * hbar * hbar / (m_e * e * e);
    let hartree_energy = hbar * hbar / (m_e * bohr * bohr);
    let atomic_time = hbar / hartree_energy;

    UnitSystemTable {
        mass_kg: m_e,
        length_m: bohr,
        time_s: atomic_time,
        charge_c: e,
        temperature_k: 1.0,
        amount_mol: 1.0,
        luminous_intensity_cd: 1.0,
    }
}

/// The Hartree atomic units table for [`CODATA_2022`].
pub const ATOMIC_UNITS_TABLE: UnitSystemTable = atomic_units_table(&CODATA_2022);

/// Returns the energy units, see [Available units](self#available-units).
pub fn energy_units() -> Vec<Unit> {
    let kelvin = CODATA_2022.boltzmann_constant;
    let hz = TAU * CODATA_2022.reduced_planck;
    let cm_inv = 100.0 * hz * CODATA_2022.speed_of_light;
    // derived from the same constants as ATOMIC_UNITS_TABLE, so that "au" converts to exactly 1
    let hartree = ATOMIC_UNITS_TABLE.as_si(Dimension::ENERGY);

    vec![
        Unit::new("au", hartree),
        Unit::new("Hartree", hartree),
        Unit::new("Kelvin", kelvin),
        Unit::new("eV", CODATA_2022.elementary_charge),
        Unit::new("cm_inv", cm_inv),
        Unit::new("Hz", hz),
        Unit::new("kHz", 1e3 * hz),
        Unit::new("MHz", 1e6 * hz),
        Unit::new("GHz", 1e9 * hz),
        Unit::new("THz", 1e12 * hz),
    ]
}

/// Returns the mass units, see [Available units](self#available-units).
pub fn mass_units() -> Vec<Unit> {
    vec![
        Unit::new("m_e", CODATA_2022.electron_mass),
        Unit::new("u", 1.660_539_068_92e-27),
    ]
}

/// Returns the length units, see [Available units](self#available-units).
pub fn length_units() -> Vec<Unit> {
    vec![
        Unit::new("nm", 1e-9),
        Unit::new("pm", 1e-12),
        Unit::new("bohr", ATOMIC_UNITS_TABLE.length_m),
        Unit::new("Angstrom", 1e-10),
    ]
}

/// Returns the magnetic field units, see [Available units](self#available-units).
pub fn b_field_units() -> Vec<Unit> {
    vec![Unit::new("Gauss", 1e-4), Unit::new("Tesla", 1.)]
}

/// Returns the magnetic dipole units, see [Available units](self#available-units).
pub fn magnetic_moment_units() -> Vec<Unit> {
    vec![
        Unit::new("mu_bohr", 9.274_010_065_7e-24),
        Unit::new("mu_nuclear", 5.050_783_739_3e-27),
    ]
}

/// Returns the electric field units, see [Available units](self#available-units).
pub fn e_field_units() -> Vec<Unit> {
    vec![Unit::new("V/m", 1.0), Unit::new("V/cm", 1e2), Unit::new("kV/cm", 1e5)]
}

/// Returns the electric dipole units, see [Available units](self#available-units).
pub fn electric_dipole_units() -> Vec<Unit> {
    let debye = 1e-21 / CODATA_2022.speed_of_light;

    vec![Unit::new("D", debye), Unit::new("Debye", debye)]
}

/// Returns a registry with all [available units](self#available-units).
pub fn unit_registry() -> UnitRegistry {
    let mut registry = UnitRegistry::default();
    registry.extend(Energy, &energy_units());
    registry.extend(Mass, &mass_units());
    registry.extend(Length, &length_units());
    registry.extend(MagneticField, &b_field_units());
    registry.extend(MagneticDipole, &magnetic_moment_units());
    registry.extend(ElectricField, &e_field_units());
    registry.extend(ElectricDipole, &electric_dipole_units());

    registry
}

/// The global converter to atomic units, using [`unit_registry`].
///
/// Access it with [`units_converter`].
pub static UNITS_CONVERTER: LazyLock<RwLock<UnitsConverter>> = LazyLock::new(|| {
    RwLock::new(UnitsConverter {
        registry: unit_registry(),
        target_unit_system: ATOMIC_UNITS_TABLE,
    })
});

/// Returns the global converter to atomic units, [`UNITS_CONVERTER`].
///
/// # Panics
///
/// Panics if the lock is poisoned, i.e. a thread panicked while writing to the converter.
pub fn units_converter<'a>() -> RwLockReadGuard<'a, UnitsConverter> {
    UNITS_CONVERTER
        .read()
        .expect("Could not obtain atomic_units::UNITS_CONVERTER")
}

/// JSON schema for [`Scalar`](crate::quantities::Scalar) (feature `schemars`).
///
/// A scalar is a two-element array `[number, string]`. If the quantity has
/// [available units](super#available-units), the string must be one of their names; otherwise
/// any string is allowed.
#[cfg(feature = "schemars")]
pub mod schemars {
    use crate::quantities::{
        PhysQuantity,
        Scalar,
    };

    impl<Q: PhysQuantity> schemars::JsonSchema for Scalar<Q> {
        fn schema_name() -> std::borrow::Cow<'static, str> {
            format!("Scalar<{:?}>", Q::default()).into()
        }

        fn schema_id() -> std::borrow::Cow<'static, str> {
            format!("{} Scalar<{:?}>", module_path!(), Q::default()).into()
        }

        fn json_schema(_gen: &mut schemars::SchemaGenerator) -> schemars::Schema {
            let converter = super::units_converter();
            let units: Option<Vec<&str>> = converter
                .registry
                .get_checked::<Q>()
                .map(|u| u.iter().map(|x| x.name).collect());

            if let Some(units) = units {
                schemars::json_schema!({
                    "maxItems": 2,
                    "minItems": 2,
                    "prefixItems": [
                        {
                            "format": "double",
                            "type": "number"
                        },
                        {
                            "enum": units,
                            "type": "string"
                        }
                    ],
                    "type": "array"
                })
            } else {
                schemars::json_schema!({
                    "maxItems": 2,
                    "minItems": 2,
                    "prefixItems": [
                        {
                            "format": "double",
                            "type": "number"
                        },
                        {
                            "type": "string"
                        }
                    ],
                    "type": "array"
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;
    #[cfg(feature = "schemars")]
    use crate::quantities::Inv;
    use crate::quantities::{
        PhysQuantity,
        Power,
        Scalar,
    };

    #[test]
    pub fn test_units() {
        let val = 10.0;
        let registry = unit_registry();
        let system = &ATOMIC_UNITS_TABLE;

        let energy_cm_inv = Scalar::new(val, Energy, "cm_inv");
        let energy_hartree = energy_cm_inv.in_unit_system(&registry, system);
        assert_approx_eq!(energy_hartree, val * 4.5563352529132e-6, 1e-5);

        let c6_au = Scalar::new(val, Energy * Power::<_, 6>(Length), "au * bohr^6");
        println!("{c6_au:?}");
        assert_approx_eq!(val, c6_au.in_unit_system(&registry, system), 1e-5);
    }

    #[test]
    fn test_atomic_units_consistency() {
        let registry = unit_registry();
        let system = &ATOMIC_UNITS_TABLE;

        // the atomic units of the registry are the units of the table
        assert_approx_eq!(Scalar::new(1.0, Energy, "au").in_unit_system(&registry, system), 1.0, 1e-14);
        assert_approx_eq!(Scalar::new(1.0, Length, "bohr").in_unit_system(&registry, system), 1.0, 1e-14);
        assert_approx_eq!(Scalar::new(1.0, Mass, "m_e").in_unit_system(&registry, system), 1.0, 1e-14);

        // CODATA 2022 recommended values, https://physics.nist.gov/cuu/Constants/
        assert_approx_eq!(system.as_si(Dimension::ENERGY), 4.359_744_722_206_0e-18, 1e-9);
        assert_approx_eq!(system.length_m, 5.291_772_105_44e-11, 1e-9);
        assert_approx_eq!(system.time_s, 2.418_884_326_585_7e-17, 1e-9);
        // eV-hartree and kelvin-hartree relationships
        assert_approx_eq!(
            Scalar::new(1.0, Energy, "eV").in_unit_system(&registry, system),
            3.674_932_217_566_5e-2,
            1e-9
        );
        assert_approx_eq!(
            Scalar::new(1.0, Energy, "Kelvin").in_unit_system(&registry, system),
            3.166_811_563_455_6e-6,
            1e-9
        );
    }

    #[test]
    fn test_fractional_power_units() {
        let registry = unit_registry();
        let system = &ATOMIC_UNITS_TABLE;

        // the form printed by `Debug` of `Power<Length, -1, 2>` and used in schema names
        let scalar = Scalar::new(2.0, Power::<_, -1, 2>(Length), "bohr^(-1/2)");
        assert_approx_eq!(scalar.in_unit_system(&registry, system), 2.0, 1e-14);

        // 1 Angstrom^(-3/2) = (1e-10 / a_0)^(-3/2) bohr^(-3/2)
        let scalar = Scalar::new(1.0, Power::<_, -3, 2>(Length), "Angstrom^-3/2");
        let expected = (1e-10 / 5.291_772_105_44e-11f64).powf(-1.5);
        assert_approx_eq!(scalar.in_unit_system(&registry, system), expected, 1e-9);
    }

    /// Returns the atomic-unit value of one `unit` of `Q`.
    fn one_in_au<Q: PhysQuantity>(quantity: Q, unit: &str) -> f64 {
        Scalar::new(1.0, quantity, unit).in_unit_system(&unit_registry(), &ATOMIC_UNITS_TABLE)
    }

    #[test]
    fn test_registered_units() {
        // CODATA 2022 recommended values, https://physics.nist.gov/cuu/Constants/
        let bohr_m = 5.291_772_105_44e-11;
        let hartree_hz = 6.579_683_920_499_9e15;
        let au_magnetic_field_t = 2.350_517_570_77e5;
        let au_electric_field_v_m = 5.142_206_751_12e11;
        let au_electric_dipole_c_m = 8.478_353_619_8e-30;
        let bohr_magneton_au = 0.5;
        let proton_electron_mass_ratio = 1_836.152_673_426;
        let atomic_mass_unit_m_e = 1_822.888_486;

        let cases = [
            (one_in_au(Energy, "Hartree"), 1.0),
            (one_in_au(Energy, "Hz"), 1.0 / hartree_hz),
            (one_in_au(Energy, "kHz"), 1e3 / hartree_hz),
            (one_in_au(Energy, "MHz"), 1e6 / hartree_hz),
            (one_in_au(Energy, "GHz"), 1e9 / hartree_hz),
            (one_in_au(Energy, "THz"), 1e12 / hartree_hz),
            (one_in_au(Mass, "u"), atomic_mass_unit_m_e),
            (one_in_au(Length, "nm"), 1e-9 / bohr_m),
            (one_in_au(Length, "pm"), 1e-12 / bohr_m),
            (one_in_au(Length, "Angstrom"), 1e-10 / bohr_m),
            (one_in_au(MagneticField, "Tesla"), 1.0 / au_magnetic_field_t),
            (one_in_au(MagneticField, "Gauss"), 1e-4 / au_magnetic_field_t),
            (one_in_au(MagneticDipole, "mu_bohr"), bohr_magneton_au),
            (
                one_in_au(MagneticDipole, "mu_nuclear"),
                bohr_magneton_au / proton_electron_mass_ratio,
            ),
            (one_in_au(ElectricField, "V/m"), 1.0 / au_electric_field_v_m),
            (one_in_au(ElectricField, "V/cm"), 1e2 / au_electric_field_v_m),
            (one_in_au(ElectricField, "kV/cm"), 1e5 / au_electric_field_v_m),
            // 1 D = 1e-21 / c C m (definition)
            (
                one_in_au(ElectricDipole, "Debye"),
                1e-21 / 299_792_458.0 / au_electric_dipole_c_m,
            ),
            (one_in_au(ElectricDipole, "D"), 1e-21 / 299_792_458.0 / au_electric_dipole_c_m),
        ];
        for (i, (value, expected)) in cases.into_iter().enumerate() {
            assert_approx_eq!(value, expected, 1e-9, "case {i}");
        }
    }

    #[test]
    fn test_compound_units_in_au() {
        // each factor converts independently: K * Angstrom^6 = (K in au) * (Angstrom in au)^6
        let kelvin_au = 3.166_811_563_455_6e-6;
        let angstrom_au: f64 = 1e-10 / 5.291_772_105_44e-11;
        let c6 = Scalar::new(2.0, Energy * Power::<_, 6>(Length), "Kelvin * Angstrom^6");
        let expected = 2.0 * kelvin_au * angstrom_au.powi(6);
        assert_approx_eq!(units_converter().scalar_value(&c6), expected, 1e-9);

        // mu_bohr / Gauss is an energy per field over field: (0.5 au) / (1e-4 T in au)
        let ratio = Scalar::new(1.0, MagneticDipole / MagneticField, "mu_bohr / Gauss");
        let expected = 0.5 / (1e-4 / 2.350_517_570_77e5);
        assert_approx_eq!(units_converter().scalar_value(&ratio), expected, 1e-9);
    }

    #[cfg(feature = "schemars")]
    #[test]
    fn test_scalar_schema() {
        let schema = ::schemars::schema_for!(Scalar<Length>);
        let units = &schema.get("prefixItems").expect("prefixItems")[1]["enum"];
        let expected: Vec<_> = length_units().iter().map(|u| u.name).collect();
        assert_eq!(units.as_array().map(|a| a.len()), Some(expected.len()));
        for (unit, expected) in units.as_array().unwrap().iter().zip(expected) {
            assert_eq!(unit.as_str(), Some(expected));
        }

        // compound quantities have no registered units, so any string is accepted
        let schema = ::schemars::schema_for!(Scalar<Inv<Length>>);
        let unit = &schema.get("prefixItems").expect("prefixItems")[1];
        assert!(unit.get("enum").is_none());
        assert_eq!(unit["type"].as_str(), Some("string"));
    }
}
