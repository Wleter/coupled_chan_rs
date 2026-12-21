use serde::Deserialize;
use unit_systems::quantities::Scalar;
use unit_systems::quantities::phys_quantities::Length;

#[derive(Clone, Default, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct AdiabatsInput {
    pub distance: Scalar<Length>,
    pub entrance: Option<usize>,
}
