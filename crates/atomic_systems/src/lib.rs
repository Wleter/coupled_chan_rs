use serde::{
    Deserialize,
    Serialize,
};

pub mod atom;
pub mod atom_operators;
pub mod diatom;
pub mod interactions;
pub mod microwave;
pub mod operator_mel;
pub mod orbital;
pub mod particle;
pub mod rotor;
pub mod rotor_atom;
pub mod rotor_rotor;
pub mod selection;
pub mod tram;

/// The parity of states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Parity {
    All,
    #[default]
    Even,
    Odd,
}

/// The symmetry of the states of a pair under their exchange
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExchangeSymmetry {
    /// Distinguishable pair, without exchange symmetry.
    Distinguishable,
    /// Identical bosons, in states symmetric under the exchange.
    Bosons,
    /// Identical fermions, in states antisymmetric under the exchange.
    Fermions,
}

impl ExchangeSymmetry {
    /// Returns the eigenvalue of the exchange in the allowed states, `None` for distinguishable
    /// pair.
    pub fn sign(self) -> Option<i32> {
        match self {
            Self::Distinguishable => None,
            Self::Bosons => Some(1),
            Self::Fermions => Some(-1),
        }
    }
}

/// A non-negative integer or half-integer, e.g. `1.5`.
#[derive(schemars::JsonSchema)]
#[allow(unused)]
pub struct HalfU32Scheme(#[schemars(extend("multipleOf" = 0.5), range(min = 0))] f64);

/// An integer or half-integer, e.g. `-1.5`.
#[derive(schemars::JsonSchema)]
#[allow(unused)]
pub struct HalfI32Scheme(#[schemars(extend("multipleOf" = 0.5))] f64);
