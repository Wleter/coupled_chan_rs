//! Selection of the states of a colliding pair by their conserved quantities.

use cc_system::Parameters;
use serde::Deserialize;
use spin_algebra::half_integer::HalfI32;

use crate::orbital::OrbitalParity;

/// A selection of states by their total projection and the parity of `l`.
///
/// Meant to be flattened into the basis recipe of a problem. The default selects all states.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct StateSelection {
    /// total projection of the selected states, all if absent
    #[serde(default)]
    #[schemars(with = "Option<crate::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
    /// parity of `l` of the selected states
    #[serde(default)]
    pub l_parity: OrbitalParity,
}

impl StateSelection {
    /// Returns whether a state of the total projection `projection` and the orbital angular
    /// momentum `l` is selected.
    pub fn allows(&self, projection: HalfI32, l: u32) -> bool {
        self.projection.is_none_or(|m| projection == m) && self.l_parity.allows(l)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use spin_algebra::hi32;

    use super::*;

    #[derive(Deserialize)]
    struct Recipe {
        n_max: u32,
        #[serde(flatten)]
        selection: StateSelection,
    }

    /// Returns the selection flattened into a recipe with the fields `selection`.
    fn flattened(mut selection: serde_json::Value) -> serde_json::Result<StateSelection> {
        selection["n_max"] = json!(3);
        let recipe: Recipe = serde_json::from_value(selection)?;
        assert_eq!(recipe.n_max, 3);

        Ok(recipe.selection)
    }

    #[test]
    fn test_flattened() {
        assert_eq!(flattened(json!({})).unwrap(), StateSelection::default());
        for (value, projection) in [(json!(-0.5), hi32!(-1 / 2)), (json!(2), hi32!(2)), (json!(2.0), hi32!(2))] {
            let expected = StateSelection {
                projection: Some(projection),
                l_parity: OrbitalParity::Odd,
            };
            assert_eq!(
                flattened(json!({ "projection": value, "l_parity": "odd" })).unwrap(),
                expected
            );
        }
        assert!(flattened(json!({ "l_parity": "evn" })).is_err());
    }

    #[test]
    fn test_allows() {
        let all = StateSelection::default();
        assert!(all.allows(hi32!(3 / 2), 1) && all.allows(hi32!(0), 2));

        let selection = StateSelection {
            projection: Some(hi32!(1)),
            l_parity: OrbitalParity::Even,
        };
        assert!(selection.allows(hi32!(1), 2));
        assert!(!selection.allows(hi32!(1), 1));
        assert!(!selection.allows(hi32!(-1), 2));
    }
}
