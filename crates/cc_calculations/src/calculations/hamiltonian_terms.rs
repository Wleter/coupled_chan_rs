use serde::{
    Deserialize,
    Serialize,
};
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;

#[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct HamiltonianTermsInput {
    pub term_name: Option<Box<str>>,
    pub distance: Option<Scalar<Length>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OperatorData {
    pub matrix: Vec<Vec<f64>>,
    pub coupling: f64,
}
