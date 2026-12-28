//! Asymptotic channels and their names in the datasets.

use std::sync::Arc;

use cc_dataset::arrow_array::{
    ArrayRef,
    BooleanArray,
    Float64Array,
    StructArray,
    UInt32Array,
    new_null_array,
};
use cc_dataset::arrow_schema::{
    DataType,
    Field,
    Fields,
};
use cc_dataset::{
    list_row,
    list_rows,
    list_type,
};
use cc_system::{
    AsymptoticStates,
    ChannelName,
    NameForm,
};
use coupled_chan::asymptotic::AsymptoticChannel;

/// An asymptotic channel in the column `channels`.
pub(crate) struct ChannelRow {
    /// Position among all channels, open and closed.
    pub index: usize,
    /// Number of the state of the separated particles, see [`AsymptoticChannel::state`].
    pub state: usize,
    pub l: u32,
    pub threshold: f64,
}

impl From<&AsymptoticChannel> for ChannelRow {
    fn from(channel: &AsymptoticChannel) -> Self {
        Self {
            index: channel.index,
            state: channel.state,
            l: channel.l,
            threshold: channel.threshold,
        }
    }
}

/// Returns the type of the column `channels`: a list of channels with the numbers in [`ChannelRow`]
/// and, for scattering, `momentum`.
///
/// `mixed` is [`AsymptoticStates::mixed`], null if the states are not known.
///
/// The numbers from the name of a channel are null if the channels have no names: `degeneracy`,
/// `label` (the [`numbers`](ChannelName::numbers) by the labels of the particles, whose fields are
/// in the column of [`label_fields`]) and `levels` (the energy level of each particle).
pub(crate) fn channels_type(with_momentum: bool) -> DataType {
    list_type(DataType::Struct(channel_fields(with_momentum)))
}

fn channel_fields(with_momentum: bool) -> Fields {
    let mut fields = vec![
        Field::new("index", DataType::UInt32, false),
        Field::new("state", DataType::UInt32, false),
        Field::new("l", DataType::UInt32, false),
        Field::new("threshold", DataType::Float64, false),
    ];
    if with_momentum {
        fields.push(Field::new("momentum", DataType::Float64, false));
    }
    fields.extend([
        Field::new("mixed", DataType::Boolean, true),
        Field::new("degeneracy", DataType::UInt32, true),
        Field::new("label", list_type(DataType::Float64), true),
        Field::new("levels", list_type(DataType::UInt32), true),
    ]);

    fields.into()
}

/// Returns a row of the column of type [`channels_type`] with `channels`, their `momenta` if the
/// type has them, and what `states` have at the indices of the channels: whether they are mixed and
/// their names.
pub(crate) fn channels_row(
    channels: &[ChannelRow],
    momenta: Option<Vec<f64>>,
    states: Option<&AsymptoticStates>,
) -> ArrayRef {
    let fields = channel_fields(momenta.is_some());
    let numbers =
        |number: fn(&ChannelRow) -> u32| Arc::new(UInt32Array::from_iter_values(channels.iter().map(number))) as ArrayRef;
    let thresholds = Float64Array::from_iter_values(channels.iter().map(|x| x.threshold));

    let mut columns = vec![
        numbers(|x| x.index as u32),
        numbers(|x| x.state as u32),
        numbers(|x| x.l),
        Arc::new(thresholds),
    ];
    if let Some(momenta) = momenta {
        columns.push(Arc::new(Float64Array::from(momenta)));
    }
    let mixed = channels.iter().map(|x| states.map(|states| states.mixed[x.index]));
    columns.push(Arc::new(BooleanArray::from_iter(mixed)));

    if let Some(names) = states.and_then(|x| x.names.as_ref()) {
        let names: Vec<&ChannelName> = channels.iter().map(|x| &names.names()[x.index]).collect();
        let degeneracies = UInt32Array::from_iter_values(names.iter().map(|x| x.degeneracy));

        let labels: Vec<_> = names.iter().map(|x| x.numbers(NameForm::Labels)).collect();
        let label_values = Float64Array::from_iter_values(labels.iter().flatten().map(|x| x.value()));
        let levels = names.iter().flat_map(|x| x.particles.each_ref().map(|x| x.level));

        columns.extend([
            Arc::new(degeneracies),
            list_rows(Arc::new(label_values), labels.iter().map(|x| Some(x.len()))),
            list_rows(Arc::new(UInt32Array::from_iter_values(levels)), names.iter().map(|_| Some(2))),
        ]);
    } else {
        let missing = fields[columns.len()..].iter();
        columns.extend(missing.map(|field| new_null_array(field.data_type(), channels.len())));
    }

    list_row(Arc::new(StructArray::new(fields, columns, None)))
}

/// Returns the fields of the labels of channels for the column `channel_fields`, `None` without
/// names.
pub(crate) fn label_fields(states: Option<&AsymptoticStates>) -> Option<Vec<Box<str>>> {
    (states?.names.as_ref()).map(|names| names.fields(NameForm::Labels))
}
