use std::collections::{
    BTreeMap,
    HashSet,
};
use std::error::Error;
use std::fmt;

use spin_algebra::half_integer::HalfI32;

/// A quantum number of an asymptotic channel, an integer or a half-integer.
pub type QuantumNumber = HalfI32;

/// A state of one of the separated particles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParticleState {
    /// Number of the energy level among all states of the particle, counted from 0.
    pub level: u32,
    /// Quantum numbers of the state, e.g. `f` and `m_f` of an atom.
    pub labels: Vec<QuantumNumber>,
}

/// The name of an asymptotic channel: the relative motion and the states of both particles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelName {
    /// Quantum numbers of the relative motion, e.g. `l` and `m_l`.
    pub relative: Vec<QuantumNumber>,
    pub particles: [ParticleState; 2],
    /// Number of equivalent channels this one stands for, itself included: 1, unless channels that
    /// differ only by a projection would give the same results and only one of them is in the
    /// basis, e.g. `2l + 1` for a conserved `l` with `m_l = 0` alone.
    pub degeneracy: u32,
}

impl ChannelName {
    /// Returns the numbers of the name in the given form, in the order of
    /// [`ChannelNames::fields`].
    pub fn numbers(&self, form: NameForm) -> Vec<QuantumNumber> {
        [self.relative.clone(), self.states(form).concat()].concat()
    }

    fn states(&self, form: NameForm) -> [Vec<QuantumNumber>; 2] {
        self.particles.each_ref().map(|state| match form {
            NameForm::Labels => state.labels.clone(),
            NameForm::Levels => vec![QuantumNumber::from(state.level as i32)],
        })
    }
}

/// How the states of the particles are given in the name of a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameForm {
    /// By [`ParticleState::labels`].
    Labels,
    /// By [`ParticleState::level`].
    Levels,
}

/// The names of the numbers in the names of channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameFields {
    /// Fields of [`ChannelName::relative`].
    pub relative: Vec<Box<str>>,
    /// Fields of the [`ParticleState::labels`] of each particle.
    pub labels: [Vec<Box<str>>; 2],
    /// Field of the [`ParticleState::level`] of each particle.
    pub levels: [Box<str>; 2],
}

impl NameFields {
    /// Returns the fields of a name in the given form: first of the relative motion, then of the
    /// particles.
    pub fn fields(&self, form: NameForm) -> Vec<Box<str>> {
        let states = match form {
            NameForm::Labels => self.labels.concat(),
            NameForm::Levels => self.levels.to_vec(),
        };

        [self.relative.clone(), states].concat()
    }
}

/// The names of all asymptotic channels, in the order of the channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelNames {
    fields: NameFields,
    names: Vec<ChannelName>,
    identical: bool,
}

impl ChannelNames {
    /// Creates the names of channels, whose numbers are named by `fields`.
    ///
    /// For `identical` particles both orders of their states name the same channel. The states of
    /// each name must then be in ascending lexicographic order of their labels. Swapping them
    /// multiplies the channel by `±(-1)^l`, so an order that depends on anything else, such as
    /// the energies, could change the relative phases of partial waves between calculations.
    ///
    /// # Panics
    ///
    /// Panics if a name does not match `fields`, two fields or two channels have the same name in
    /// either form, or the states of identical particles are not ordered.
    pub fn new(fields: NameFields, names: Vec<ChannelName>, identical: bool) -> Self {
        for name in &names {
            let [a, b] = &name.particles;
            assert!(
                name.relative.len() == fields.relative.len()
                    && a.labels.len() == fields.labels[0].len()
                    && b.labels.len() == fields.labels[1].len(),
                "{name:?} does not match {fields:?}"
            );
            assert!(
                !identical || a.labels <= b.labels,
                "states of identical particles in {name:?} are not ordered by their labels"
            );
        }

        let names = Self {
            fields,
            names,
            identical,
        };
        for form in [NameForm::Labels, NameForm::Levels] {
            let mut fields = HashSet::new();
            for field in names.fields(form) {
                assert!(fields.insert(field.clone()), "two fields {field}");
            }
            let mut numbers = HashSet::new();
            for name in &names.names {
                assert!(
                    numbers.insert(name.numbers(form)),
                    "two channels {}",
                    names.display(form, name)
                );
            }
        }

        names
    }

    /// Returns the names with name `order[i]` at position `i`.
    pub(crate) fn reordered(&self, order: &[usize]) -> Self {
        Self {
            fields: self.fields.clone(),
            names: order.iter().map(|&i| self.names[i].clone()).collect(),
            identical: self.identical,
        }
    }

    /// Returns the names in the order of the channels.
    pub fn names(&self) -> &[ChannelName] {
        &self.names
    }

    /// Returns the names of the [`numbers`](ChannelName::numbers) of a channel in the given form:
    /// first of the relative motion, then of the particles.
    pub fn fields(&self, form: NameForm) -> Vec<Box<str>> {
        self.fields.fields(form)
    }

    /// Returns the index of the first channel with the given `name`, the numbers of the channel by
    /// their [`fields`](Self::fields).
    ///
    /// Fields of the relative motion can be left out, which allows any of their values: with blocks
    /// of channels in ascending order of `l`, a name without `l` gives the lowest one.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` has an unknown field or lacks one of a particle, or there is no
    /// such channel.
    pub fn find(&self, form: NameForm, name: &BTreeMap<Box<str>, QuantumNumber>) -> Result<usize, ChannelNameError> {
        let fields = self.fields(form);
        let (relative_fields, state_fields) = fields.split_at(self.fields.relative.len());

        if let Some(field) = name.keys().find(|x| !fields.contains(x)) {
            let field = field.clone();
            return Err(ChannelNameError::UnknownField { field, fields });
        }
        if let Some(field) = state_fields.iter().find(|x| !name.contains_key(*x)) {
            let field = field.clone();
            return Err(ChannelNameError::MissingField { field, fields });
        }

        let states: Vec<_> = state_fields.iter().map(|x| name[x]).collect();
        let has_states = |channel: &ChannelName| {
            let [a, b] = channel.states(form);
            states == [&a[..], &b].concat() || (self.identical && states == [b, a].concat())
        };
        let has_relative = |channel: &ChannelName| {
            (relative_fields.iter().zip(&channel.relative)).all(|(field, x)| name.get(field).is_none_or(|y| x == y))
        };
        if let Some(index) = self.names.iter().position(|x| has_states(x) && has_relative(x)) {
            return Ok(index);
        }

        let with_states: Vec<_> = self.names.iter().filter(|x| has_states(x)).collect();
        let has_states = !with_states.is_empty();
        let available = if has_states {
            with_states
        } else {
            self.names.iter().collect()
        };
        let given = fields.iter().filter_map(|x| Some((x, *name.get(x)?)));

        Err(ChannelNameError::UnknownChannel {
            name: display_numbers(given),
            has_states,
            available: available.into_iter().map(|x| self.display(form, x)).collect(),
        })
    }

    /// Returns the factor of the cross sections from channel `index` due to the exchange symmetry:
    /// 2 for identical particles in the same state, otherwise 1.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range.
    pub fn exchange_factor(&self, index: usize) -> u32 {
        let [a, b] = &self.names[index].particles;

        if self.identical && a.labels == b.labels { 2 } else { 1 }
    }

    /// Returns the name of the channel `index` as text, with the labels of the particles, e.g.
    /// `(l = 0, f = 1/2)`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range.
    pub fn text(&self, index: usize) -> String {
        self.display(NameForm::Labels, &self.names[index])
    }

    /// Returns the numbers of `name` with their fields.
    fn display(&self, form: NameForm, name: &ChannelName) -> String {
        display_numbers(self.fields(form).iter().zip(name.numbers(form)))
    }
}

/// Returns the numbers as text, e.g. `(l = 0, f = 1/2)`.
pub(crate) fn display_numbers<'a>(numbers: impl Iterator<Item = (&'a Box<str>, QuantumNumber)>) -> String {
    let numbers: Vec<_> = numbers.map(|(field, x)| format!("{field} = {x}")).collect();

    format!("({})", numbers.join(", "))
}

/// The error type for finding a channel by its name.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChannelNameError {
    /// The name has a field that is not one of `fields`.
    UnknownField { field: Box<str>, fields: Vec<Box<str>> },

    /// The name lacks a field of a particle.
    MissingField { field: Box<str>, fields: Vec<Box<str>> },

    /// No channel has the name.
    UnknownChannel {
        name: String,
        /// Whether there are channels with these states of the particles.
        has_states: bool,
        /// The channels with these states, or all channels if there are none.
        available: Vec<String>,
    },
}

/// Largest number of available channels listed in the message of an error.
const MAX_LISTED: usize = 20;

impl fmt::Display for ChannelNameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownField { field, fields } => {
                write!(f, "unknown field {field} of a channel, expected {}", fields.join(", "))
            }
            Self::MissingField { field, fields } => {
                write!(f, "missing field {field} of a channel, expected {}", fields.join(", "))
            }
            Self::UnknownChannel {
                name,
                has_states,
                available,
            } => {
                let kind = if *has_states { "channels of these states" } else { "channels" };
                let listed = &available[..available.len().min(MAX_LISTED)];
                write!(f, "no channel {name} in the basis, {kind}: {}", listed.join(", "))?;
                if available.len() > MAX_LISTED {
                    write!(f, " and {} more", available.len() - MAX_LISTED)?;
                }

                Ok(())
            }
        }
    }
}

impl Error for ChannelNameError {}

#[cfg(test)]
mod tests {
    use spin_algebra::hi32;

    use super::*;

    fn state(level: u32, f: QuantumNumber, m_f: QuantumNumber) -> ParticleState {
        ParticleState {
            level,
            labels: vec![f, m_f],
        }
    }

    fn down() -> ParticleState {
        state(1, hi32!(1 / 2), hi32!(-1 / 2))
    }

    fn up() -> ParticleState {
        state(0, hi32!(1 / 2), hi32!(1 / 2))
    }

    fn name(relative: [i32; 2], a: ParticleState, b: ParticleState) -> ChannelName {
        ChannelName {
            relative: relative.map(QuantumNumber::from).to_vec(),
            particles: [a, b],
            degeneracy: 1,
        }
    }

    fn fields() -> NameFields {
        NameFields {
            relative: vec!["l".into(), "m_l".into()],
            labels: [vec!["f_a".into(), "m_f_a".into()], vec!["f_b".into(), "m_f_b".into()]],
            levels: ["level_a".into(), "level_b".into()],
        }
    }

    /// Channels of two atoms in the two lowest levels of Li-6 in a magnetic field, where the level
    /// of `m_f = 1/2` is below that of `m_f = -1/2`.
    fn names(identical: bool) -> ChannelNames {
        let names = vec![
            name([0, 0], down(), up()),
            name([1, 0], down(), up()),
            name([1, 0], up(), up()),
            name([1, 1], down(), up()),
        ];

        ChannelNames::new(fields(), names, identical)
    }

    /// The name with the given fields, of doubled numbers.
    fn given(doubled: &[(&str, i32)]) -> BTreeMap<Box<str>, QuantumNumber> {
        (doubled.iter())
            .map(|&(field, x)| (field.into(), QuantumNumber::from_doubled(x)))
            .collect()
    }

    #[test]
    fn test_find() {
        for names in [names(true), names(false)] {
            assert_eq!(*names.fields(NameForm::Labels).join(", "), *"l, m_l, f_a, m_f_a, f_b, m_f_b");
            assert_eq!(*names.fields(NameForm::Levels).join(", "), *"l, m_l, level_a, level_b");
            let half = hi32!(1 / 2);
            assert_eq!(
                names.names()[3].numbers(NameForm::Labels),
                [hi32!(1), hi32!(1), half, -half, half, half]
            );
            assert_eq!(
                names.names()[3].numbers(NameForm::Levels),
                [1, 1, 1, 0].map(QuantumNumber::from)
            );

            for (index, name) in names.names().iter().enumerate() {
                for form in [NameForm::Labels, NameForm::Levels] {
                    let name = names.fields(form).into_iter().zip(name.numbers(form)).collect();
                    assert_eq!(names.find(form, &name), Ok(index));
                }
            }
        }
    }

    #[test]
    fn test_find_swapped() {
        let labels = given(&[("l", 2), ("m_l", 2), ("f_a", 1), ("m_f_a", 1), ("f_b", 1), ("m_f_b", -1)]);
        let levels = given(&[("l", 2), ("m_l", 2), ("level_a", 0), ("level_b", 2)]);

        assert_eq!(names(true).find(NameForm::Labels, &labels), Ok(3));
        assert_eq!(names(true).find(NameForm::Levels, &levels), Ok(3));
        assert!(names(false).find(NameForm::Labels, &labels).is_err());
        assert!(names(false).find(NameForm::Levels, &levels).is_err());
    }

    #[test]
    fn test_exchange_factor() {
        assert_eq!([0, 1, 2, 3].map(|i| names(true).exchange_factor(i)), [1, 1, 2, 1]);
        assert_eq!([0, 1, 2, 3].map(|i| names(false).exchange_factor(i)), [1, 1, 1, 1]);
    }

    #[test]
    fn test_find_any_relative_motion() {
        let names = names(true);
        let find = |doubled: &[(&str, i32)]| names.find(NameForm::Levels, &given(doubled));

        assert_eq!(find(&[("level_a", 2), ("level_b", 0)]), Ok(0));
        assert_eq!(find(&[("level_a", 0), ("level_b", 0)]), Ok(2));
        assert_eq!(find(&[("l", 2), ("level_a", 2), ("level_b", 0)]), Ok(1));
        assert_eq!(find(&[("m_l", 2), ("level_a", 2), ("level_b", 0)]), Ok(3));
    }

    #[test]
    fn test_find_errors() {
        let names = names(true);
        let message = |form, doubled: &[(&str, i32)]| names.find(form, &given(doubled)).unwrap_err().to_string();

        assert_eq!(
            message(NameForm::Levels, &[("f_a", 1), ("level_a", 0), ("level_b", 0)]),
            "unknown field f_a of a channel, expected l, m_l, level_a, level_b"
        );
        assert_eq!(
            message(NameForm::Levels, &[("l", 0), ("level_a", 0)]),
            "missing field level_b of a channel, expected l, m_l, level_a, level_b"
        );
        // the states exist, but not with this partial wave
        assert_eq!(
            message(
                NameForm::Labels,
                &[("l", 0), ("f_a", 1), ("m_f_a", 1), ("f_b", 1), ("m_f_b", 1)]
            ),
            "no channel (l = 0, f_a = 1/2, m_f_a = 1/2, f_b = 1/2, m_f_b = 1/2) in the basis, channels of these \
             states: (l = 1, m_l = 0, f_a = 1/2, m_f_a = 1/2, f_b = 1/2, m_f_b = 1/2)"
        );
        assert_eq!(
            message(NameForm::Levels, &[("level_a", 2), ("level_b", 2)]),
            "no channel (level_a = 1, level_b = 1) in the basis, channels: \
             (l = 0, m_l = 0, level_a = 1, level_b = 0), (l = 1, m_l = 0, level_a = 1, level_b = 0), \
             (l = 1, m_l = 0, level_a = 0, level_b = 0), (l = 1, m_l = 1, level_a = 1, level_b = 0)"
        );
    }

    #[test]
    fn test_error_lists_few_channels() {
        let channels = (0..25).map(|l| name([l, 0], up(), up())).collect();
        let error = ChannelNames::new(fields(), channels, true)
            .find(NameForm::Levels, &given(&[("l", 50), ("level_a", 0), ("level_b", 0)]))
            .unwrap_err()
            .to_string();

        assert!(
            error.ends_with("(l = 19, m_l = 0, level_a = 0, level_b = 0) and 5 more"),
            "{error}"
        );
    }

    #[test]
    #[should_panic(expected = "two channels (l = 0, m_l = 0, f_a = 1/2")]
    fn test_duplicate_names() {
        ChannelNames::new(fields(), vec![name([0, 0], up(), up()), name([0, 0], up(), up())], true);
    }

    #[test]
    #[should_panic(expected = "two fields f_a")]
    fn test_duplicate_fields() {
        let labels = [vec!["f_a".into(), "m_f_a".into()], vec!["f_a".into(), "m_f_b".into()]];
        ChannelNames::new(NameFields { labels, ..fields() }, vec![], false);
    }

    #[test]
    #[should_panic(expected = "are not ordered by their labels")]
    fn test_unordered_identical_particles() {
        ChannelNames::new(fields(), vec![name([0, 0], up(), down())], true);
    }

    #[test]
    #[should_panic(expected = "does not match")]
    fn test_wrong_number_of_labels() {
        let short = ParticleState {
            level: 0,
            labels: vec![hi32!(1 / 2)],
        };
        ChannelNames::new(fields(), vec![name([0, 0], up(), short)], false);
    }
}
