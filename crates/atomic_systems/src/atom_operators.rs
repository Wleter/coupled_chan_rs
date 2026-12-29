use serde::Deserialize;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::{
    Energy,
    MagneticDipole,
};

pub const ELECTRON_G_FACTOR: f64 = -2.002_319_304_360_92;

pub fn electron_g_e() -> Scalar<MagneticDipole> {
    Scalar::new(ELECTRON_G_FACTOR, MagneticDipole, "mu_bohr")
}

/// The parameters of the internal structure of an atom.
#[derive(Debug, Clone, PartialEq, cc_system::Parameters, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct AtomParams {
    /// hyperfine constant, the factor of `s · i`
    pub a_hifi: Scalar<Energy>,
    /// g-factor of the electronic spin, that of the free electron by default; the energy in a field
    /// `B` is `-g_e B m_s`
    pub g_e: Scalar<MagneticDipole>,
    /// g-factor of the nuclear spin; the energy in a field `B` is `-g_n B m_i`
    pub g_n: Scalar<MagneticDipole>,
}

impl Default for AtomParams {
    fn default() -> Self {
        Self {
            a_hifi: Default::default(),
            g_e: electron_g_e(),
            g_n: Default::default(),
        }
    }
}
