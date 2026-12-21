use serde::Deserialize;
use spin_algebra::angular::{
    Angular,
    angular_range,
};
use spin_algebra::get_spin_basis;

#[derive(Clone, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
/// Options of orbital parity (-1)^l
pub enum OrbitalParity {
    #[default]
    All,
    Even,
    Odd,
}

impl OrbitalParity {
    /// Returns whether the orbital angular momentum `l` has the parity.
    pub fn allows(&self, l: u32) -> bool {
        match self {
            OrbitalParity::All => true,
            OrbitalParity::Even => l.is_multiple_of(2),
            OrbitalParity::Odd => !l.is_multiple_of(2),
        }
    }
}

/// Recipe of orbital angular momentum l of a system
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum OrbitalRecipe {
    /// Single l is inserted into the basis
    /// as |l 0>
    Single(u32),
    /// l = 0..=l_max is inserted into the basis
    /// as |l 0>
    LMax(u32),
    /// l = 0..=l_max, m = -l..=l is inserted into the basis
    /// as |l m>
    LMaxProjections(u32),
}

impl Default for OrbitalRecipe {
    fn default() -> Self {
        Self::Single(0)
    }
}

impl OrbitalRecipe {
    pub fn basis(&self) -> Vec<Angular> {
        match self {
            OrbitalRecipe::Single(ang_l) => vec![Angular::new(*ang_l, 0)],
            OrbitalRecipe::LMax(l_max) => angular_range(*l_max),
            OrbitalRecipe::LMaxProjections(l_max) => (0..=*l_max)
                .flat_map(|l| get_spin_basis(l).into_iter().map(|x| x.into()))
                .collect(),
        }
    }

    pub fn magnitudes(&self) -> Vec<u32> {
        match self {
            OrbitalRecipe::Single(ang_l) => vec![*ang_l],
            OrbitalRecipe::LMax(l_max) | OrbitalRecipe::LMaxProjections(l_max) => (0..=*l_max).collect(),
        }
    }
}
