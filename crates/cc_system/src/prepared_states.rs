use std::collections::{
    BTreeMap,
    HashSet,
};
use std::ops::Range;

use coupled_chan::coupling::Eigenstates;
use coupled_chan::multi_channel::Matrix;

use crate::channel_names::QuantumNumber;

/// Smallest squared overlap of a prepared state with its channel. Above 1/2, a state has at most
/// one such channel.
const MIN_WEIGHT: f64 = 0.5;

/// States in which the particles can be prepared, given by a problem that does not name all of its
/// channels: e.g. both molecules in the dressed state that is shielded.
///
/// Each one is found among the channels, which come from diagonalising the asymptotic Hamiltonian.
/// It can be approximate, as long as it is mostly one channel.
#[derive(Clone, Debug)]
pub struct PreparedStates {
    /// What the numbers in [`PreparedState::relative`] are, e.g. `l` and `m_l`.
    pub relative_fields: Vec<Box<str>>,
    /// The states. Those of one block should be orthogonal.
    pub states: Vec<PreparedState>,
}

/// A state of the separated particles with one relative motion.
#[derive(Clone, Debug)]
pub struct PreparedState {
    /// The name of the state of the particles, the same for all of their relative motions.
    pub name: Box<str>,
    /// Quantum numbers of the relative motion, e.g. `l` and `m_l`.
    pub relative: Vec<QuantumNumber>,
    /// Index of the block of the channel layout that has the state.
    pub block: usize,
    /// The state expanded in the states of the block, of any nonzero norm.
    pub vector: Vec<f64>,
}

/// The channels of the [`PreparedStates`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedChannels {
    /// As in [`PreparedStates`].
    pub relative_fields: Vec<Box<str>>,
    /// The channel of every prepared state, in the order of the states.
    pub channels: Vec<PreparedChannel>,
}

/// The channel of a [`PreparedState`].
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedChannel {
    /// As in [`PreparedState`].
    pub name: Box<str>,
    /// As in [`PreparedState`].
    pub relative: Vec<QuantumNumber>,
    /// Index of the channel, `None` if no channel has more than a half of the state.
    pub index: Option<usize>,
    /// Squared overlap of the normalised state with the channel. If `index` is `None`, it is that
    /// with the channel it would have, which is at most 1/2.
    pub weight: f64,
}

impl PreparedChannels {
    /// Finds the channels of `prepared` among `eigenstates`, whose `blocks` have the given indices.
    ///
    /// Eigenstates of equal energy are arbitrary up to a rotation among them, which is used to make
    /// them the prepared states:
    ///
    /// 1. The level of a prepared state is the one with the largest part of it, of all eigenstates
    ///    of its block with this energy.
    /// 2. Its channel is this part, orthogonal to the channels of the prepared states before it.
    /// 3. The other eigenstates of the level are chosen orthogonal to these channels, which come
    ///    first in the level.
    ///
    /// The channels have the sign of the prepared states. They are no longer `mixed`, and neither
    /// is the other eigenstate of a level if there is only one.
    ///
    /// # Panics
    ///
    /// Panics if two states have the same name and relative motion, or a state does not match the
    /// `blocks` or is zero.
    pub(crate) fn find(
        prepared: &PreparedStates,
        blocks: &[Range<usize>],
        eigenstates: &mut Eigenstates,
        mixed: &mut [bool],
    ) -> Self {
        let mut names = HashSet::new();
        // the channels found in each level, as coefficients of its eigenstates
        let mut found: BTreeMap<usize, (Range<usize>, Vec<Vec<f64>>)> = BTreeMap::new();

        let channels = (prepared.states.iter())
            .map(|state| {
                let PreparedState { name, relative, .. } = state;
                assert!(
                    relative.len() == prepared.relative_fields.len(),
                    "the relative motion {relative:?} of the prepared state {name} does not match its fields"
                );
                assert!(
                    names.insert((name, relative)),
                    "two prepared states {name} with the relative motion {relative:?}"
                );

                let (level, mut coefs) = largest_part(state, blocks, eigenstates);
                let (_, others) = found.entry(level.start).or_insert_with(|| (level.clone(), vec![]));
                remove_projections(&mut coefs, others);

                let weight = dot(&coefs, &coefs);
                let index = (weight > MIN_WEIGHT).then(|| {
                    others.push(normalised(coefs));

                    level.start + others.len() - 1
                });

                PreparedChannel {
                    name: name.clone(),
                    relative: relative.clone(),
                    index,
                    weight,
                }
            })
            .collect();

        for (level, coefs) in found.into_values().filter(|(_, coefs)| !coefs.is_empty()) {
            let others = level.start + coefs.len()..level.end;
            mixed[level.clone()].fill(false);
            if others.len() > 1 {
                mixed[others].fill(true);
            }

            let rotation = completed(coefs);
            let rotated = eigenstates.transformation.subcols(level.start, level.len()) * rotation;
            eigenstates
                .transformation
                .subcols_mut(level.start, level.len())
                .copy_from(rotated);
        }

        Self {
            relative_fields: prepared.relative_fields.clone(),
            channels,
        }
    }
}

/// Returns the indices of the eigenstates of the level with the largest part of the normalised
/// `state`, and the coefficients of this part.
fn largest_part(state: &PreparedState, blocks: &[Range<usize>], eigenstates: &Eigenstates) -> (Range<usize>, Vec<f64>) {
    let PreparedState { name, vector, .. } = state;
    let block = (blocks.get(state.block).filter(|block| block.len() == vector.len()))
        .unwrap_or_else(|| panic!("the prepared state {name} does not match the channel layout"));
    assert!(dot(vector, vector) > 0.0, "the prepared state {name} is zero");

    let vector = normalised(vector.clone());
    let coefs: Vec<f64> = (block.clone())
        .map(|i| {
            let eigenstate = eigenstates.transformation.col(i);

            block.clone().zip(&vector).map(|(row, x)| eigenstate[row] * x).sum()
        })
        .collect();

    // thresholds of a block are ascending, so the eigenstates of a level are neighbours
    let mut start = block.start;
    (eigenstates.states[block.clone()].chunk_by(|a, b| a == b))
        .map(|level| {
            let range = start..start + level.len();
            start = range.end;
            let part = coefs[range.start - block.start..range.end - block.start].to_vec();

            (range, part)
        })
        .max_by(|(_, a), (_, b)| dot(a, a).total_cmp(&dot(b, b)))
        .expect("a nonzero state is in a block that is not empty")
}

/// Returns the orthogonal matrix whose first columns are the orthonormal `columns`.
///
/// Every other column is the unit vector with the largest part orthogonal to the previous ones,
/// reduced to this part.
fn completed(mut columns: Vec<Vec<f64>>) -> Matrix {
    let size = columns[0].len();
    while columns.len() < size {
        let column = (0..size)
            .map(|i| {
                let mut unit = vec![0.0; size];
                unit[i] = 1.0;
                remove_projections(&mut unit, &columns);

                unit
            })
            .max_by(|a, b| dot(a, a).total_cmp(&dot(b, b)))
            .expect("there are fewer columns than rows");

        columns.push(normalised(column));
    }

    Matrix::from_fn(size, size, |i, j| columns[j][i])
}

/// Makes `vector` orthogonal to the orthonormal `others`.
fn remove_projections(vector: &mut [f64], others: &[Vec<f64>]) {
    // the second pass removes the rounding errors of the first one
    for other in others.iter().chain(others) {
        let projection = dot(vector, other);
        for (x, y) in vector.iter_mut().zip(other) {
            *x -= projection * y;
        }
    }
}

fn normalised(mut vector: Vec<f64>) -> Vec<f64> {
    let norm = dot(&vector, &vector).sqrt();
    for x in &mut vector {
        *x /= norm;
    }

    vector
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use coupled_chan::coupling::AngularBlocks;

    use super::*;
    use crate::channel_states::AsymptoticStates;
    use crate::system::{
        Channels,
        SystemBuilder,
    };
    use crate::{
        GraphBuilder,
        derived,
    };

    /// Orthonormal vectors without zero elements: the columns of a reflection `1 - 2 w wᵀ / w²`.
    fn vectors() -> [[f64; 4]; 4] {
        let w = [1.0, 2.0, 3.0, 4.0];
        let element = |i: usize, j: usize| f64::from(u8::from(i == j)) - 2.0 * w[i] * w[j] / 30.0;

        [0, 1, 2, 3].map(|j| [0, 1, 2, 3].map(|i| element(i, j)))
    }

    /// Two blocks with the eigenstates [`vectors`] of the given `energies`.
    fn hamiltonian(energies: [f64; 4]) -> AngularBlocks {
        let v = vectors();
        let block = Matrix::from_fn(4, 4, |i, j| (0..4).map(|k| energies[k] * v[k][i] * v[k][j]).sum());

        AngularBlocks {
            l: vec![0, 2],
            blocks: vec![block.clone(), block],
        }
    }

    /// The state `Σ_k coefs[k] v_k` of [`vectors`] in the partial wave of `block`.
    fn state(name: &str, block: usize, m_l: i32, coefs: [f64; 4]) -> PreparedState {
        let v = vectors();

        PreparedState {
            name: name.into(),
            relative: [2 * block as i32, m_l].map(QuantumNumber::from).to_vec(),
            block,
            vector: (0..4).map(|i| (0..4).map(|k| coefs[k] * v[k][i]).sum()).collect(),
        }
    }

    fn prepared(states: Vec<PreparedState>) -> PreparedStates {
        PreparedStates {
            relative_fields: vec!["l".into(), "m_l".into()],
            states,
        }
    }

    /// Checks that the channels are orthonormal eigenstates of `hamiltonian` and that the channel
    /// `index` is the vector `k` of [`vectors`] with its sign.
    fn check(hamiltonian: &AngularBlocks, states: &AsymptoticStates, expected: &[(usize, usize)]) {
        let Eigenstates {
            levels,
            transformation: u,
            ..
        } = &states.eigenstates;
        let residual = hamiltonian.as_matrix() * u - u * levels.as_matrix();
        assert!(residual.norm_max() < 1e-14, "{residual:?}");
        let deviation = u.transpose() * u - Matrix::identity(8, 8);
        assert!(deviation.norm_max() < 1e-14, "{deviation:?}");

        for &(index, k) in expected {
            let offset = index / 4 * 4;
            for (i, x) in vectors()[k].iter().enumerate() {
                let y = u[(offset + i, index)];
                assert!((x - y).abs() < 1e-14, "channel {index}, element {i}: {y} instead of {x}");
            }
        }
    }

    /// States in a level of two, with a small part in other levels, are the channels themselves, in
    /// the order in which they are given.
    #[test]
    fn test_equal_energies() {
        let hamiltonian = hamiltonian([0.0, 1.0, 1.0, 2.0]);
        let prepared = prepared(vec![
            state("upper", 0, 2, [0.1, 0.0, 1.0, 0.0]),
            state("upper", 0, 0, [0.0, 3.0, 0.0, 0.3]),
            state("upper", 1, 0, [0.0, -1.0, 0.0, 0.0]),
        ]);
        let states = AsymptoticStates::with_prepared(&hamiltonian, &prepared);

        check(&hamiltonian, &states, &[(1, 2), (2, 1)]);
        assert_eq!(states.mixed, [false; 8]);
        assert_eq!(states.eigenstates.states, [0, 1, 1, 2, 0, 1, 1, 2]);

        let channels = &states.prepared.as_ref().unwrap().channels;
        let indices: Vec<_> = channels.iter().map(|x| x.index).collect();
        assert_eq!(indices, [Some(1), Some(2), Some(5)]);
        for (channel, weight) in channels.iter().zip([1.0 / 1.01, 1.0 / 1.01, 1.0]) {
            assert!((channel.weight - weight).abs() < 1e-14, "{channel:?}");
        }
        // the sign is that of the prepared state
        let u = &states.eigenstates.transformation;
        assert!((u[(4, 5)] + vectors()[1][0]).abs() < 1e-14);
    }

    /// The rest of a level stays an arbitrary mixture if it has several states.
    #[test]
    fn test_rest_of_level() {
        let hamiltonian = hamiltonian([0.0, 1.0, 1.0, 1.0]);
        let prepared = prepared(vec![state("upper", 0, 0, [0.0, 0.0, 1.0, 0.0])]);
        let states = AsymptoticStates::with_prepared(&hamiltonian, &prepared);

        check(&hamiltonian, &states, &[(1, 2)]);
        assert_eq!(states.mixed, [false, false, true, true, false, true, true, true]);
    }

    /// A state that is mostly in no single channel has none, and the channels do not change.
    #[test]
    fn test_unclear_state() {
        let hamiltonian = hamiltonian([0.0, 1.0, 1.0, 2.0]);
        let unclear = state("upper", 0, 0, [1.0, 0.8, 0.0, 1.1]);
        // the second of two equal states has nothing left
        let same = || [0.0, 1.0, 0.0, 0.0];
        let prepared = prepared(vec![unclear, state("a", 1, 0, same()), state("b", 1, 0, same())]);
        let states = AsymptoticStates::with_prepared(&hamiltonian, &prepared);

        let channels = &states.prepared.as_ref().unwrap().channels;
        let indices: Vec<_> = channels.iter().map(|x| x.index).collect();
        assert_eq!(indices, [None, Some(5), None]);
        assert!((channels[0].weight - 1.21 / 2.85).abs() < 1e-14, "{:?}", channels[0]);
        assert!(channels[2].weight < 1e-14, "{:?}", channels[2]);

        check(&hamiltonian, &states, &[(5, 1)]);
        let unnamed = AsymptoticStates::unnamed(&hamiltonian);
        let block = |states: &AsymptoticStates| states.eigenstates.transformation.subcols(0, 4).to_owned();
        assert_eq!(block(&states), block(&unnamed));
        assert_eq!(states.mixed[..4], unnamed.mixed[..4]);
    }

    /// The states of a system follow its inputs, and are left out where the node is `None`.
    #[test]
    fn test_system() {
        let mut graph = GraphBuilder::new();
        let energy = graph.input(1.0);
        let is_prepared = graph.input(true);
        let channels = graph.derived(|_| Channels::new(vec![0, 2], vec![4, 4]));
        let one = graph.derived(|_| 1.0);
        let blocks = derived!(graph, no_eq, |energy| hamiltonian([0.0, 1.0, *energy, 2.0]));
        let states = derived!(graph, no_eq, |is_prepared| {
            is_prepared.then(|| prepared(vec![state("upper", 1, 0, [0.0, 0.0, 1.0, 0.0])]))
        });

        let mut builder = SystemBuilder::new(graph, (), channels, one);
        builder.asymptotic_term("particles", one, blocks);
        builder.prepared_states(states);
        let mut system = builder.build();

        for (value, index) in [(1.0, 5), (3.0, 7), (-1.0, 4)] {
            system.set(energy, value);
            let states = system.asymptotic_states();
            assert_eq!(states.prepared.as_ref().unwrap().channels[0].index, Some(index));
            assert!(states.names.is_none());
        }

        system.set(is_prepared, false);
        assert!(system.asymptotic_states().prepared.is_none());
    }

    #[test]
    #[should_panic(expected = "two prepared states upper")]
    fn test_equal_names() {
        let state = || state("upper", 0, 0, [1.0, 0.0, 0.0, 0.0]);
        AsymptoticStates::with_prepared(&hamiltonian([0.0, 1.0, 2.0, 3.0]), &prepared(vec![state(), state()]));
    }

    #[test]
    #[should_panic(expected = "the prepared state upper does not match the channel layout")]
    fn test_state_of_another_layout() {
        let mut state = state("upper", 0, 0, [1.0, 0.0, 0.0, 0.0]);
        state.vector.pop();
        AsymptoticStates::with_prepared(&hamiltonian([0.0, 1.0, 2.0, 3.0]), &prepared(vec![state]));
    }
}
