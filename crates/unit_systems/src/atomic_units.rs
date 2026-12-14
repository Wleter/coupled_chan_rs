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

pub const ATOMIC_UNITS_TABLE: UnitSystemTable = atomic_units_table(&CODATA_2022);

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

pub fn mass_units() -> Vec<Unit> {
    vec![
        Unit::new("m_e", CODATA_2022.electron_mass),
        Unit::new("u", 1.660_539_068_92e-27),
    ]
}

pub fn length_units() -> Vec<Unit> {
    vec![
        Unit::new("nm", 1e-9),
        Unit::new("pm", 1e-12),
        Unit::new("bohr", ATOMIC_UNITS_TABLE.length_m),
        Unit::new("Angstrom", 1e-10),
    ]
}

pub fn b_field_units() -> Vec<Unit> {
    vec![Unit::new("Gauss", 1e-4), Unit::new("Tesla", 1.)]
}

pub fn magnetic_moment_units() -> Vec<Unit> {
    vec![
        Unit::new("mu_bohr", 9.274_010_065_7e-24),
        Unit::new("mu_nuclear", 5.050_783_739_3e-27),
    ]
}

pub fn e_field_units() -> Vec<Unit> {
    vec![Unit::new("V/m", 1.0), Unit::new("V/cm", 1e2), Unit::new("kV/cm", 1e5)]
}

pub fn electric_dipole_units() -> Vec<Unit> {
    let debye = 1e-21 / CODATA_2022.speed_of_light;

    vec![Unit::new("D", debye), Unit::new("Debye", debye)]
}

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

pub static UNITS_CONVERTER: LazyLock<RwLock<UnitsConverter>> = LazyLock::new(|| {
    RwLock::new(UnitsConverter {
        registry: unit_registry(),
        target_unit_system: ATOMIC_UNITS_TABLE,
    })
});

pub fn units_converter<'a>() -> RwLockReadGuard<'a, UnitsConverter> {
    UNITS_CONVERTER
        .read()
        .expect("Could not obtain atomic_units::UNITS_CONVERTER")
}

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
    use crate::quantities::{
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
}
