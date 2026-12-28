use std::sync::Arc;

use anyhow::Result;
use cc_dataset::arrow_array::ArrayRef;
use cc_dataset::arrow_schema::Field;
use cc_system::{
    AsymptoticStates,
    System,
};
use coupled_chan::coupling::Levels;
use unit_systems::quantities::phys_quantities::Energy;

use crate::calculations::channel_record::{
    ChannelRow,
    channels_row,
    channels_type,
    label_fields,
};
use crate::dependence::SingleCalc;
use crate::record::{
    ColumnValue,
    Record,
    with_quantity,
};

/// Energies in atomic units.
#[derive(Clone, Debug, Record)]
pub struct EnergyLevelsData {
    #[record(quantity = Energy)]
    pub energies: Vec<f64>,
}

/// The channels at infinite distance, as a [`Record`] with the columns:
///
/// - `energies`: their thresholds in atomic units;
/// - `channels`, `channel_fields`, `signs_given`: as in
///   [`ScatteringData`](super::scattering::ScatteringData), but of all channels and without
///   `momentum`.
#[derive(Clone, Debug)]
pub struct ThresholdsData(pub Arc<AsymptoticStates>);

impl Record for ThresholdsData {
    fn columns() -> Vec<Field> {
        vec![
            with_quantity(Vec::<f64>::field("energies"), Energy),
            Field::new("channels", channels_type(false), true),
            Option::<Vec<Box<str>>>::field("channel_fields"),
            bool::field("signs_given"),
        ]
    }

    fn row(&self) -> Vec<ArrayRef> {
        let states = &*self.0;
        let eigenstates = &states.eigenstates;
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
            asymptote.to_row(),
            channels_row(&channels, None, Some(states)),
            label_fields(Some(states)).to_row(),
            states.signs_given.to_row(),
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
        assert!(row["signs_given"].as_boolean().value(0));
        assert_eq!(channels["mixed"].as_boolean().true_count(), 0);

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

    /// Channels named by energy, of which those with one `l` have equal thresholds without
    /// `mixing`.
    #[test]
    fn test_mixed_channels() {
        for (mixing, mixed) in [(0.25, 0), (0.0, 6)] {
            let params = Params {
                named: true,
                by_energy: true,
                mixing,
                ..Default::default()
            };
            let mut system = toy(params, Default::default()).system;
            let row = record_batch(&single(EnergyLevelsCalc.calculate(&mut system, &mut ())).unwrap());

            assert!(!row["signs_given"].as_boolean().value(0));
            let channels = row["channels"].as_list::<i32>().value(0);
            assert_eq!(channels.as_struct()["mixed"].as_boolean().true_count(), mixed);
        }
    }
}
