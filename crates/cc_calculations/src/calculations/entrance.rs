use std::collections::BTreeMap;

use anyhow::{
    Context,
    Result,
    ensure,
};
use cc_system::{
    AsymptoticStates,
    NameForm,
    QuantumNumber,
};
use serde::Deserialize;

/// The entrance channel in the input of a calculation.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
pub enum Entrance {
    /// index of the channel, counted from 0 in the order of `l`, then of the threshold
    Index(usize),
    /// name of the channel
    Name(EntranceName),
}

/// The name of the entrance channel: the numbers of the channel by their fields
/// ([`ChannelNames::find`](cc_system::ChannelNames::find)), or a state prepared by the problem
/// ([`PreparedChannels::index`](cc_system::PreparedChannels::index)).
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
pub enum EntranceName {
    /// quantum numbers of the channel, e.g. `l`, `m_l` and `f`, `m_f` of each atom, without those
    /// of zero spins of a molecule;
    /// those of the relative motion can be left out for the lowest `l`
    Labels(#[schemars(with = "BTreeMap<String, atomic_systems::HalfI32Scheme>")] BTreeMap<Box<str>, QuantumNumber>),
    /// quantum numbers of the relative motion and the energy level of each particle, counted from
    /// 0; those of the relative motion can be left out for the lowest `l`
    Levels(#[schemars(with = "BTreeMap<String, i32>")] BTreeMap<Box<str>, QuantumNumber>),
    /// state of the particles that the problem gives under the name `name`, with quantum numbers of
    /// the relative motion, e.g. `l` and `m_l`, which can be left out for the lowest `l`
    Prepared {
        /// name of the state; a wrong one gives an error with the available names
        name: Box<str>,
        #[serde(flatten)]
        #[schemars(with = "BTreeMap<String, atomic_systems::HalfI32Scheme>")]
        relative: BTreeMap<Box<str>, QuantumNumber>,
    },
}

impl Default for Entrance {
    fn default() -> Self {
        Self::Index(0)
    }
}

impl From<usize> for Entrance {
    fn from(index: usize) -> Self {
        Self::Index(index)
    }
}

impl Entrance {
    /// Returns the index of the channel among `states`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no such channel, or a name or a prepared state is given but
    /// `states` have none.
    pub fn index(&self, states: &AsymptoticStates) -> Result<usize> {
        let (form, name) = match self {
            Self::Index(index) => {
                let channels = states.eigenstates.states.len();
                ensure!(
                    *index < channels,
                    "entrance channel {index} out of range, there are {channels} channels"
                );

                return Ok(*index);
            }
            Self::Name(EntranceName::Labels(name)) => (NameForm::Labels, name),
            Self::Name(EntranceName::Levels(name)) => (NameForm::Levels, name),
            Self::Name(EntranceName::Prepared { name, relative }) => {
                let prepared = (states.prepared.as_ref()).context("the problem does not give prepared states")?;

                return prepared.index(name, relative).context("invalid entrance channel");
            }
        };
        let names = (states.names.as_ref()).context("the channels have no names, give the index of the entrance channel")?;

        names.find(form, name).context("invalid entrance channel")
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::toy::{
        Params,
        default_toy,
        toy,
    };

    fn entrance(value: serde_json::Value) -> Entrance {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn test_index() {
        let params = Params {
            named: true,
            ..Default::default()
        };
        let states = toy(params, Default::default()).system.asymptotic_states();
        let index = |value| entrance(value).index(&states);

        assert_eq!(index(json!(5)).unwrap(), 5);
        assert_eq!(index(json!({ "type": "labels", "l": 1, "k": 0.5, "s": 0 })).unwrap(), 4);
        assert_eq!(
            index(json!({ "type": "levels", "l": 1, "level": 2, "level_s": 0 })).unwrap(),
            5
        );
        assert_eq!(index(json!({ "type": "levels", "level": 2, "level_s": 0 })).unwrap(), 2);

        let message = |value| format!("{:#}", index(value).unwrap_err());
        assert_eq!(message(json!(6)), "entrance channel 6 out of range, there are 6 channels");
        assert_eq!(
            message(json!({ "type": "labels", "l": 0, "k": 0.5 })),
            "invalid entrance channel: missing field s of a channel, expected l, k, s"
        );
    }

    #[test]
    fn test_prepared_state() {
        let params = Params {
            prepared: true,
            ..Default::default()
        };
        let states = toy(params, Default::default()).system.asymptotic_states();
        let index = |value| entrance(value).index(&states);

        assert_eq!(index(json!({ "type": "prepared", "name": "lowest" })).unwrap(), 0);
        assert_eq!(index(json!({ "type": "prepared", "name": "lowest", "l": 1 })).unwrap(), 3);
        let error = index(json!({ "type": "prepared", "name": "highest" })).unwrap_err();
        assert_eq!(
            format!("{error:#}"),
            "invalid entrance channel: no prepared state highest in the basis, there are: lowest (l = 0), \
             lowest (l = 1)"
        );
    }

    #[test]
    fn test_index_without_names() {
        let states = default_toy().system.asymptotic_states();
        let name = entrance(json!({ "type": "levels", "level": 0, "level_s": 0 }));

        assert_eq!(
            name.index(&states).unwrap_err().to_string(),
            "the channels have no names, give the index of the entrance channel"
        );
        let prepared = entrance(json!({ "type": "prepared", "name": "lowest" }));
        assert_eq!(
            prepared.index(&states).unwrap_err().to_string(),
            "the problem does not give prepared states"
        );
    }
}
