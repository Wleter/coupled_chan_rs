use std::sync::Arc;

use anyhow::Result;
use cc_dataset::arrow_array::ArrayRef;
use cc_dataset::arrow_schema::DataType;
use cc_dataset::list_type;
use cc_system::{
    AsymptoticStates,
    System,
};
use coupled_chan::coupling::Levels;

use crate::calculations::channel_record::{
    ChannelRow,
    channels_row,
    channels_type,
    fields_row,
    fields_type,
};
use crate::dependence::SingleCalc;
use crate::record::{
    Record,
    float_list_row,
};

/// Energies in atomic units, as a [`Record`] the list `energies`.
#[derive(Clone, Debug)]
pub struct EnergyLevelsData(pub Vec<f64>);

impl Record for EnergyLevelsData {
    fn columns() -> Vec<(&'static str, DataType)> {
        vec![("energies", list_type(DataType::Float64))]
    }

    fn row(&self) -> Vec<ArrayRef> {
        vec![float_list_row(Some(self.0.iter().copied()))]
    }
}

/// The channels at infinite distance, as a [`Record`] with the columns:
///
/// - `energies`: their thresholds in atomic units;
/// - `channels`, `channel_fields`: as in [`ScatteringData`](super::scattering::ScatteringData), but
///   of all channels and without `momentum`.
#[derive(Clone, Debug)]
pub struct ThresholdsData(pub Arc<AsymptoticStates>);

impl Record for ThresholdsData {
    fn columns() -> Vec<(&'static str, DataType)> {
        vec![
            ("energies", list_type(DataType::Float64)),
            ("channels", channels_type(false)),
            ("channel_fields", fields_type()),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let AsymptoticStates { eigenstates, names } = &*self.0;
        let Levels { l, asymptote } = &eigenstates.levels;
        let channels: Vec<_> = (l.iter().zip(asymptote).zip(&eigenstates.states).enumerate())
            .map(|(index, ((&l, &threshold), &state))| ChannelRow {
                index,
                state,
                l,
                threshold,
            })
            .collect();

        vec![
            float_list_row(Some(asymptote.iter().copied())),
            channels_row(&channels, None, names.as_ref()),
            fields_row(names.as_ref()),
        ]
    }
}

/// The thresholds of the channels: the eigenvalues of the asymptotic Hamiltonian, block by block.
pub struct EnergyLevelsCalc;

impl<I> SingleCalc<I> for EnergyLevelsCalc {
    type Input = ();
    type Data = ThresholdsData;

    fn calculate(&self, system: &mut System<I>, _input: &mut ()) -> impl IntoIterator<Item = Result<ThresholdsData>> {
        [Ok(ThresholdsData(system.asymptotic_states()))]
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::SQRT_2;

    use cc_dataset::arrow_array::Array;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::{
        Float64Type,
        UInt32Type,
    };
    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::record::test_utils::{
        list,
        record_batch,
    };
    use crate::toy::{
        Params,
        default_toy,
        single,
        toy,
    };

    #[test]
    fn test_energy_levels() {
        let mut toy = default_toy();
        let levels = single(EnergyLevelsCalc.calculate(&mut toy.system, &mut ())).unwrap();

        // blocks l = 0, 1: B (l + 1) + mixing · {-√2, 0, √2}
        let expected: Vec<f64> = [1.0, 2.0]
            .into_iter()
            .flat_map(|rotation| [-SQRT_2, 0.0, SQRT_2].map(|flip| 2.0 * rotation + 0.25 * flip))
            .collect();
        assert_approx_eq!(iter => levels.0.eigenstates.levels.asymptote, expected, 1e-14);
    }

    /// The names in `channel_states` of the toy: `[l, k, s]` with `k = level - 1/2`.
    #[test]
    fn test_record() {
        let params = Params {
            named: true,
            ..Default::default()
        };
        let mut system = toy(params, Default::default()).system;
        let row = record_batch(&single(EnergyLevelsCalc.calculate(&mut system, &mut ())).unwrap());

        let fields = row["channel_fields"].as_list::<i32>().value(0);
        assert_eq!(
            fields.as_string::<i32>().iter().flatten().collect::<Vec<_>>(),
            ["l", "k", "s"]
        );

        let channels = row["channels"].as_list::<i32>().value(0);
        let channels = channels.as_struct();
        assert!(channels.column_by_name("momentum").is_none());
        let thresholds = channels["threshold"].as_primitive::<Float64Type>();
        assert_eq!(thresholds.values().to_vec(), list(&row, "energies"));
        let degeneracies = channels["degeneracy"].as_primitive::<UInt32Type>();
        assert_eq!(degeneracies.values().to_vec(), [1, 1, 1, 3, 3, 3]);

        let (labels, levels) = (channels["label"].as_list::<i32>(), channels["levels"].as_list::<i32>());
        assert_eq!(labels.len(), 6);
        for i in 0..6 {
            let (l, level) = (i / 3, i % 3);
            let label = labels.value(i);
            assert_eq!(
                label.as_primitive::<Float64Type>().values()[..],
                [l as f64, level as f64 - 0.5, 0.0]
            );
            assert_eq!(levels.value(i).as_primitive::<UInt32Type>().values()[..], [level as u32, 0]);
        }
    }
}
