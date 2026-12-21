use serde::{
    Deserialize,
    Serialize,
};

pub mod atom;
pub mod atom_operators;
pub mod diatom;
pub mod interactions;
pub mod operator_mel;
pub mod orbital;
pub mod rotor;
pub mod rotor_atom;
pub mod rotor_rotor;
pub mod tram;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Parity {
    All,
    #[default]
    Even,
    Odd,
}

#[derive(schemars::JsonSchema)]
#[allow(unused)]
pub struct HalfU32Scheme(#[schemars(extend("multipleOf" = 0.5), range(min = 0))] f64);

#[derive(schemars::JsonSchema)]
#[allow(unused)]
pub struct HalfI32Scheme(#[schemars(extend("multipleOf" = 0.5))] f64);
