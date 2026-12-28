use std::collections::BTreeMap;

use coupled_chan::asymptotic::level_numbers;
use coupled_chan::coupling::{
    AngularBlocks,
    Eigenstates,
    Levels,
};
use coupled_chan::multi_channel::Matrix;
use hilbert_space::factor_space::{
    Basis,
    ProductState,
};
use hilbert_space::faer::linalg::kron::kron;

use crate::channel_names::{
    ChannelName,
    ChannelNames,
    NameFields,
    NameForm,
    ParticleState,
    QuantumNumber,
};

/// Largest elements of `UᵀU - 1`, and of the off-diagonal part of `UᵀHU` relative to the largest
/// element of `H`, of the eigenstates `U` of `H`: far above the rounding errors, far below the
/// effect of a term missing in the Hamiltonian that `U` was calculated from. Also the largest
/// squared norm of a state that the basis does not contain.
const EIGENSTATE_TOLERANCE: f64 = 1e-10;

/// The asymptotic channels of a problem that names them: products of the states of the separated
/// particles and of their relative motion.
#[derive(Clone, Debug)]
pub struct ChannelStates {
    /// For each block of the channel layout, the channels as columns, expanded in the states of the
    /// block.
    pub blocks: Vec<Matrix>,
    /// The names of the channels, block by block, in the order of the columns.
    pub names: ChannelNames,
}

/// Returns the channels of a pair of separated particles `a` and `b`, named by their states.
///
/// The eigenstates of each particle are the columns of `vectors`, with the names `names`. The
/// channels follow from them in these steps:
///
/// 1. The states of the pair are the products `V = v_a ⊗ v_b`, each named by its two states.
/// 2. `transformation` is `T = ⟨basis state|row of v_a, row of v_b⟩`: its rows are the states of
///    `basis`, its columns the pairs of rows of `v_a` and `v_b`, with the row of `v_b` varying
///    fastest. The states of the pair in the basis are `U = T V`.
/// 3. For `identical` particles the products `(i, j)` and `(j, i)` give the same channel, and the
///    one with the labels in ascending order is kept.
/// 4. Every relative motion in the basis, e.g. `|l m_l⟩`, with every state of the pair is a
///    channel, unless the basis does not contain it, e.g. because of its total projection.
///
/// `relative` gives the quantum numbers of the relative motion of a basis state and the
/// [`ChannelName::degeneracy`] of its channels. `fields` names the numbers. The channels of a pair
/// have the same phases for every relative motion, as `V` does not depend on it.
///
/// The basis of `identical` particles must contain only states with their exchange symmetry. It
/// contains a half of the product `|i⟩|j⟩` of different states, the other one has the opposite
/// symmetry, so these channels are multiplied by `√2`.
///
/// # Panics
///
/// Panics if the sizes of `basis`, `transformation`, `names` and `vectors` do not match, `basis` is
/// not one of product states, or the names are not valid ([`ChannelNames::new`]).
pub fn named_channels<K>(
    basis: &Basis<K>,
    relative: impl Fn(ProductState) -> (Vec<QuantumNumber>, u32),
    transformation: &Matrix,
    names: [&[ParticleState]; 2],
    vectors: [&Matrix; 2],
    identical: bool,
    fields: NameFields,
) -> ChannelStates {
    // V, a pair of states in every column
    let [v_a, v_b] = vectors;
    assert!(
        names.map(<[_]>::len) == vectors.map(|v| v.ncols()),
        "every state of a particle needs one name"
    );
    let mut products = Matrix::zeros(v_a.nrows() * v_b.nrows(), v_a.ncols() * v_b.ncols());
    kron(products.as_mut(), v_a.as_ref(), v_b.as_ref());
    let pairs = names[0].iter().flat_map(|a| names[1].iter().map(move |b| [a, b]));

    // U = T V, with its rows in the order of the basis
    assert_eq!(
        transformation.nrows(),
        basis.len(),
        "the transformation needs a row for every basis state"
    );
    let states = transformation * products;

    // the columns of U that are channels, with their norms
    let pairs: Vec<(usize, [&ParticleState; 2], f64)> = (pairs.enumerate())
        .filter(|(_, [a, b])| !identical || a.labels <= b.labels)
        .map(|(column, [a, b])| {
            let is_half = identical && a.labels != b.labels;

            (column, [a, b], if is_half { f64::sqrt(2.0) } else { 1.0 })
        })
        .collect();

    let mut channel_names = Vec::with_capacity(basis.len());
    let blocks = (basis.blocks().iter())
        .map(|block| {
            let mut motions: BTreeMap<_, Vec<usize>> = BTreeMap::new();
            for row in block.range() {
                motions.entry(relative(basis.element(row))).or_default().push(row);
            }

            let mut channels: Vec<(&[usize], usize, f64)> = vec![];
            for ((numbers, degeneracy), rows) in &motions {
                for &(column, particles, norm) in &pairs {
                    let norm_squared: f64 = rows.iter().map(|&row| (norm * states[(row, column)]).powi(2)).sum();
                    if norm_squared < EIGENSTATE_TOLERANCE {
                        continue;
                    }
                    channels.push((rows, column, norm));
                    channel_names.push(ChannelName {
                        relative: numbers.clone(),
                        particles: particles.map(Clone::clone),
                        degeneracy: *degeneracy,
                    });
                }
            }

            let mut channel_states = Matrix::zeros(block.len(), channels.len());
            for (i, (rows, column, norm)) in channels.into_iter().enumerate() {
                for &row in rows {
                    channel_states[(row - block.offset(), i)] = norm * states[(row, column)];
                }
            }

            channel_states
        })
        .collect();

    ChannelStates {
        blocks,
        names: ChannelNames::new(fields, channel_names, identical),
    }
}

/// The channels at infinite distance, in ascending order of their thresholds in each block of the
/// channel layout.
///
/// Channels of a block with equal thresholds are in the order of the labels in their names, if they
/// have names, and otherwise in arbitrary order.
#[derive(Clone, Debug)]
pub struct AsymptoticStates {
    pub eigenstates: Eigenstates,
    /// The names of the channels, or `None` if the problem does not give them.
    pub names: Option<ChannelNames>,
}

impl AsymptoticStates {
    /// Diagonalises `hamiltonian`, which gives channels without names.
    pub(crate) fn unnamed(hamiltonian: &AngularBlocks) -> Self {
        Self {
            eigenstates: hamiltonian.eigenstates(),
            names: None,
        }
    }

    /// Returns the channels `channels` with their thresholds under `hamiltonian`.
    ///
    /// # Panics
    ///
    /// Panics if `channels` do not match the blocks of `hamiltonian` or are not its eigenstates.
    pub(crate) fn named(hamiltonian: &AngularBlocks, channels: &ChannelStates) -> Self {
        let ChannelStates { blocks, names } = channels;
        let size = hamiltonian.size();
        let shapes = |blocks: &[Matrix]| blocks.iter().map(|x| (x.nrows(), x.ncols())).collect::<Vec<_>>();
        assert!(
            shapes(blocks) == shapes(&hamiltonian.blocks) && names.names().len() == size,
            "channel states do not match the channel layout"
        );

        let thresholds = thresholds(hamiltonian, blocks);
        let levels = level_numbers(&thresholds);
        let labels: Vec<_> = names.names().iter().map(|x| x.numbers(NameForm::Labels)).collect();

        let mut order = Vec::with_capacity(size);
        let mut l = Vec::with_capacity(size);
        for (block, &l_block) in blocks.iter().zip(&hamiltonian.l) {
            let offset = order.len();
            order.extend(offset..offset + block.ncols());
            order[offset..].sort_by_key(|&i| (levels[i], &labels[i]));
            l.resize(order.len(), l_block);
        }

        let channels = AngularBlocks {
            l: hamiltonian.l.clone(),
            blocks: blocks.clone(),
        }
        .as_matrix();
        let states = state_numbers(names, &levels);

        Self {
            eigenstates: Eigenstates {
                levels: Levels {
                    l,
                    asymptote: order.iter().map(|&i| thresholds[i]).collect(),
                },
                transformation: Matrix::from_fn(size, size, |i, j| channels[(i, order[j])]),
                states: order.iter().map(|&i| states[i]).collect(),
            },
            names: Some(names.reordered(&order)),
        }
    }
}

/// Returns the energies of the eigenstates `blocks` of `hamiltonian`.
///
/// # Panics
///
/// Panics if they are not orthonormal eigenstates up to [`EIGENSTATE_TOLERANCE`].
fn thresholds(hamiltonian: &AngularBlocks, blocks: &[Matrix]) -> Vec<f64> {
    let scale = hamiltonian.blocks.iter().fold(0.0, |max: f64, x| max.max(x.norm_max()));

    let mut thresholds = Vec::with_capacity(hamiltonian.size());
    for (h, u) in hamiltonian.blocks.iter().zip(blocks) {
        let deviation = u.transpose() * u - Matrix::identity(u.ncols(), u.ncols());
        assert!(
            deviation.norm_max() <= EIGENSTATE_TOLERANCE,
            "channel states are not orthonormal, deviation {:e}",
            deviation.norm_max()
        );

        let mut energies = u.transpose() * h * u;
        for i in 0..energies.nrows() {
            thresholds.push(energies[(i, i)]);
            energies[(i, i)] = 0.0;
        }
        assert!(
            energies.norm_max() <= EIGENSTATE_TOLERANCE * scale,
            "channel states are not eigenstates of the asymptotic terms, coupling {:e} of energies up to {scale:e}",
            energies.norm_max()
        );
    }

    thresholds
}

/// Returns the number of the pair of particle states of each channel in `names`, in ascending order
/// of the numbers `levels` of their thresholds, then of their labels.
fn state_numbers(names: &ChannelNames, levels: &[usize]) -> Vec<usize> {
    let pairs: Vec<Vec<QuantumNumber>> = (names.names().iter())
        .map(|name| name.particles.each_ref().map(|x| x.labels.clone()).concat())
        .collect();

    // thresholds of a pair differ by rounding between blocks, so its lowest level is taken
    let mut pair_levels = BTreeMap::new();
    for (pair, &level) in pairs.iter().zip(levels) {
        let lowest = pair_levels.entry(pair).or_insert(level);
        *lowest = level.min(*lowest);
    }
    let mut ordered: Vec<_> = pair_levels.into_iter().map(|(pair, level)| (level, pair)).collect();
    ordered.sort();
    let numbers: BTreeMap<_, _> = ordered.into_iter().enumerate().map(|(i, (_, pair))| (pair, i)).collect();

    pairs.iter().map(|pair| numbers[pair]).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use hilbert_space::factor_mel;
    use hilbert_space::factor_operator::FactorOperator;
    use hilbert_space::factor_space::{
        Basis,
        FactorId,
        FactorSpace,
    };

    use super::*;
    use crate::{
        Channels,
        GraphBuilder,
        NameFields,
        Parameters,
        ParticleState,
        System,
        SystemBuilder,
        derived,
    };

    const MIXING: f64 = 0.3;

    /// The splitting of the states 0 and 1 of the particles `a` and `b`, and the one of `a` that
    /// the named channels are calculated with, if they are given.
    #[derive(Clone, Copy, Parameters)]
    struct Params {
        splitting_a: f64,
        splitting_b: f64,
        named_splitting_a: Option<f64>,
    }

    impl Params {
        fn named(splitting_a: f64, splitting_b: f64) -> Self {
            Self {
                splitting_a,
                splitting_b,
                named_splitting_a: Some(splitting_a),
            }
        }
    }

    /// The Hamiltonian `[[0, x], [x, splitting]]` of a particle with `x = MIXING`.
    fn particle(id: FactorId<u8>, splitting: f64) -> FactorOperator {
        factor_mel!([id], |[s]| match (s.bra, s.ket) {
            (0, 0) => 0.0,
            (1, 1) => splitting,
            _ => MIXING,
        })
    }

    /// The energies of the two eigenstates of [`particle`], ascending, and their vectors.
    fn particle_states(splitting: f64) -> [(f64, [f64; 2]); 2] {
        [-1.0, 1.0].map(|sign| {
            let energy = splitting / 2.0 + sign * (splitting / 2.0).hypot(MIXING);
            let norm = energy.hypot(MIXING);

            (energy, [MIXING / norm, energy / norm])
        })
    }

    /// The channels of the eigenstates of both particles in the partial waves `l`, labelled by
    /// their numbers and by `l`.
    fn channel_states(
        basis: &Basis<i32>,
        l: FactorId<i32>,
        transformation: &Matrix,
        splittings: [f64; 2],
        identical: bool,
    ) -> ChannelStates {
        let names = [0, 1].map(|k| ParticleState {
            level: k as u32,
            labels: vec![QuantumNumber::from(k)],
        });
        let [v_a, v_b] = splittings.map(|splitting| {
            let states = particle_states(splitting);
            Matrix::from_fn(2, 2, |i, k| states[k].1[i])
        });
        let fields = NameFields {
            relative: vec!["l".into()],
            labels: [vec!["a".into()], vec!["b".into()]],
            levels: ["level_a".into(), "level_b".into()],
        };

        named_channels(
            basis,
            |x| (vec![QuantumNumber::from(x[l])], 1),
            transformation,
            [&names, &names],
            [&v_a, &v_b],
            identical,
            fields,
        )
    }

    /// Two particles with two states each, in the partial waves 0 and 1.
    fn system(params: Params) -> System<ParamsInputs> {
        let mut space = FactorSpace::new();
        let l = space.push_factor(vec![0_i32, 1]);
        let a = space.push_factor(vec![0_u8, 1]);
        let b = space.push_factor(vec![0_u8, 1]);
        let basis = Arc::new(space).select(|_| true, |x| x[l]);

        let mut graph = GraphBuilder::new();
        let inputs = params.add_inputs(&mut graph);
        let ParamsInputs {
            splitting_a,
            splitting_b,
            named_splitting_a,
        } = inputs;

        let layout = Channels::of_basis(&basis, |&l| l as u32);
        let channels = graph.derived(move |_| layout.clone());
        let one = graph.derived(|_| 1.0);
        let operator_basis = basis.clone();
        let blocks = derived!(graph, no_eq, |channels, splitting_a, splitting_b| {
            let hamiltonian = particle(a, *splitting_a) + particle(b, *splitting_b);
            channels.angular_blocks(hamiltonian.assemble_blocks(&operator_basis))
        });
        let states = derived!(graph, no_eq, |named_splitting_a, splitting_b| {
            // the basis states are the products of the states of the particles
            let transformation = Matrix::from_fn(basis.len(), 4, |row, pair| {
                let x = basis.element(row);
                if (x[a] as usize, x[b] as usize) == (pair / 2, pair % 2) {
                    1.0
                } else {
                    0.0
                }
            });

            named_splitting_a
                .map(|splitting_a| channel_states(&basis, l, &transformation, [splitting_a, *splitting_b], false))
        });

        let mut builder = SystemBuilder::new(graph, inputs, channels, one);
        builder.asymptotic_term("particles", one, blocks);
        builder.channel_states(states);

        builder.build()
    }

    /// The labels `[l, a, b]` of the channels, in their order.
    fn labels(states: &AsymptoticStates) -> Vec<[i32; 3]> {
        (states.names.as_ref().unwrap().names().iter())
            .map(|name| {
                let numbers = name.numbers(NameForm::Labels);
                [0, 1, 2].map(|i| numbers[i].double_value() / 2)
            })
            .collect()
    }

    #[test]
    fn test_named_states() {
        // the thresholds of the pairs (0, 1) and (1, 0) cross at equal splittings
        let orders = [
            (1.0, 2.0, [[0, 0], [1, 0], [0, 1], [1, 1]]),
            (2.0, 1.0, [[0, 0], [0, 1], [1, 0], [1, 1]]),
        ];
        for (splitting_a, splitting_b, order) in orders {
            let mut system = system(Params::named(splitting_a, splitting_b));
            let hamiltonian = system.asymptotic().as_matrix();
            let states = system.asymptotic_states();
            let Eigenstates {
                levels,
                transformation: u,
                states: numbers,
            } = &states.eigenstates;

            let expected: Vec<_> = [0, 1].into_iter().flat_map(|l| order.map(|[a, b]| [l, a, b])).collect();
            assert_eq!(labels(&states), expected);
            assert_eq!(levels.l, [0, 0, 0, 0, 1, 1, 1, 1]);
            assert_eq!(*numbers, [0, 1, 2, 3, 0, 1, 2, 3]);

            for (threshold, [_, a, b]) in levels.asymptote.iter().zip(expected) {
                let energy = particle_states(splitting_a)[a as usize].0 + particle_states(splitting_b)[b as usize].0;
                assert!((threshold - energy).abs() < 1e-14, "{threshold} != {energy}");
            }
            let residual = &hamiltonian * u - u * levels.as_matrix();
            assert!(residual.norm_max() < 1e-14, "{residual:?}");
        }
    }

    #[test]
    fn test_degenerate_states() {
        let mut system = system(Params::named(1.0, 1.0));
        let states = system.asymptotic_states();

        // (0, 1) and (1, 0) have equal thresholds, but are different states, ordered by the labels
        assert_eq!(labels(&states)[..4], [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]]);
        assert_eq!(states.eigenstates.states, [0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(level_numbers(&states.eigenstates.levels.asymptote), [0, 1, 1, 2, 0, 1, 1, 2]);
    }

    /// Two identical particles in the states `|00⟩`, `|11⟩`, `(|01⟩ ± |10⟩)/√2`, of which the
    /// symmetric ones have `l = 0` and the antisymmetric one `l = 1`.
    #[test]
    fn test_identical_particles() {
        let half = f64::sqrt(0.5);
        let pairs = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, half, half, 0.0],
            [0.0, half, -half, 0.0],
        ];
        let mut space = FactorSpace::new();
        let l = space.push_factor(vec![0_i32, 1]);
        let pair = space.push_factor(vec![0_usize, 1, 2, 3]);
        let basis = Arc::new(space).select(|x| (x[pair] == 3) == (x[l] == 1), |x| x[l]);
        let transformation = Matrix::from_fn(basis.len(), 4, |row, column| pairs[basis.element(row)[pair]][column]);

        let channels = channel_states(&basis, l, &transformation, [1.0, 1.0], true);

        let labels: Vec<_> = (channels.names.names().iter()).map(|x| x.numbers(NameForm::Labels)).collect();
        let expected = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1]].map(|x| x.map(QuantumNumber::from).to_vec());
        assert_eq!(labels, expected);

        // (v_0 v_1ᵀ ± v_1 v_0ᵀ)/√2 in the products of the states of the particles
        let [(_, v_0), (_, v_1)] = particle_states(1.0);
        let state = |x: [f64; 2], y: [f64; 2], sign: f64| {
            let element = |i: usize, j: usize| half * (x[i] * y[j] + sign * y[i] * x[j]);
            let products = [element(0, 0), element(0, 1), element(1, 0), element(1, 1)];

            pairs.map(|pair| pair.iter().zip(products).map(|(x, y)| x * y).sum::<f64>())
        };
        for (block, column, expected) in [(0, 1, &state(v_0, v_1, 1.0)[..3]), (1, 0, &state(v_0, v_1, -1.0)[3..])] {
            for (i, x) in expected.iter().enumerate() {
                let y = channels.blocks[block][(i, column)];
                assert!((x - y).abs() < 1e-15, "{x} != {y}");
            }
        }
    }

    #[test]
    fn test_unnamed_states() {
        let mut system = system(Params::named(1.0, 2.0));
        let named = system.asymptotic_states();

        system.set(system.inputs().named_splitting_a, None);
        let unnamed = system.asymptotic_states();

        assert!(unnamed.names.is_none());
        assert_eq!(unnamed.eigenstates.states, named.eigenstates.states);
        let thresholds = |states: &AsymptoticStates| states.eigenstates.levels.asymptote.clone();
        for (x, y) in thresholds(&unnamed).iter().zip(thresholds(&named)) {
            assert!((x - y).abs() < 1e-14, "{x} != {y}");
        }
    }

    #[test]
    #[should_panic(expected = "channel states are not eigenstates of the asymptotic terms")]
    fn test_states_of_another_hamiltonian() {
        let params = Params {
            named_splitting_a: Some(1.0 + 1e-6),
            ..Params::named(1.0, 2.0)
        };

        system(params).asymptotic_states();
    }

    #[test]
    #[should_panic(expected = "channel states are not orthonormal")]
    fn test_states_not_orthonormal() {
        let hamiltonian = AngularBlocks {
            l: vec![0],
            blocks: vec![Matrix::identity(1, 1)],
        };

        thresholds(&hamiltonian, &[Matrix::from_fn(1, 1, |_, _| 1.1)]);
    }

    #[test]
    #[should_panic(expected = "channel states do not match the channel layout")]
    fn test_states_of_another_layout() {
        let mut system = system(Params::named(1.0, 2.0));
        let mut hamiltonian = AngularBlocks::clone(&system.asymptotic());
        let states = system.asymptotic_states();
        let channels = ChannelStates {
            blocks: hamiltonian.blocks.clone(),
            names: states.names.clone().unwrap(),
        };
        hamiltonian.l.pop();
        hamiltonian.blocks.pop();

        AsymptoticStates::named(&hamiltonian, &channels);
    }
}
