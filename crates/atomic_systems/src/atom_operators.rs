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

#[derive(Debug, Clone, PartialEq, cc_system::graph::GraphParameters, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
/// Atom's internal structure parameters data struct
pub struct AtomParams {
    /// hyperfine structure of an atom
    pub a_hifi: Scalar<Energy>,
    /// electron g-factor of an atom in magnetic dipole units,
    /// defaults to free electron g-factor
    pub g_e: Scalar<MagneticDipole>,
    /// nuclear g-factor of an atom in magnetic dipole units,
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
