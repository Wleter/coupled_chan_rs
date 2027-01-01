//! A toy system and helpers for the tests of the calculations.

use std::f64::consts::{
    FRAC_1_SQRT_2,
    SQRT_2,
};
use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

use anyhow::Result;
use cc_system::{
    ChannelEnergies,
    ChannelName,
    ChannelNames,
    ChannelStates,
    Channels,
    GraphBuilder,
    NameFields,
    Node,
    Parameters,
    ParticleState,
    PreparedState,
    PreparedStates,
    QuantumNumber,
    System,
    SystemBuilder,
    derived,
};
use coupled_chan::{
    AsymptoteDep,
    DynInteraction,
    Interaction,
};
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
};
use hilbert_space::faer::Mat;
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};

#[derive(Parameters)]
pub struct Params {
    pub l_max: u32,
    pub m_max: i32,
    pub b_field: f64,
    pub mixing: f64,
    pub depth: f64,
    pub red_mass: f64,
    /// Whether the channels have the names of [`channel_states`], for `mixing > 0` and `m_max = 1`.
    pub named: bool,
    /// Whether the names are given by the energies, instead of the states. Read once, when the
    /// system is built.
    pub by_energy: bool,
    /// Whether the channels have no names, but the lowest state of every block is given as the
    /// prepared state `lowest`. Read once, when the system is built.
    pub prepared: bool,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            l_max: 1,
            m_max: 1,
            b_field: 2.0,
            mixing: 0.25,
            depth: -3.0,
            red_mass: 2.0,
            named: false,
            by_energy: false,
            prepared: false,
        }
    }
}

struct Constant(f64);

impl Interaction for Constant {
    fn value(&self, _r: f64) -> f64 {
        self.0
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        AsymptoteDep::Const
    }
}

/// `l + 1`.
pub fn rotation(l: FactorId<u32>) -> FactorOperator {
    factor_diag_mel!([l], |[l]| (l + 1) as f64)
}

/// Couples `m` and `m ± 1` with unit elements.
pub fn flip(m: FactorId<i32>) -> FactorOperator {
    factor_mel!([m], |[m]| if (m.bra - m.ket).abs() == 1 { 1.0 } else { 0.0 })
}

/// `1 + m / 2`.
pub fn well(m: FactorId<i32>) -> FactorOperator {
    factor_diag_mel!([m], |[m]| 1.0 + 0.5 * m as f64)
}

/// The toy system with handles to its basis and factors.
pub struct Toy {
    pub system: System<ParamsInputs>,
    pub basis: Node<Basis<u32>>,
    pub l: FactorId<u32>,
    pub m: FactorId<i32>,
}

/// Returns a system of states `|l m⟩` with `l ≤ l_max` and `|m| ≤ m_max`, blocked by `l`, with
/// the asymptotic terms `rotation`, `b_field · rotation` and `mixing`, `mixing · flip`, and the
/// radial term `well`, `depth · well` for all `r`. `builds` counts the constructions of its
/// basis.
pub fn toy(params: Params, builds: Arc<AtomicUsize>) -> Toy {
    let mut space = FactorSpace::new();
    let l = space.push_factor(vec![0_u32, 1, 2]);
    let m = space.push_factor(vec![-1_i32, 0, 1]);
    let space = Arc::new(space);

    let (by_energy, prepared) = (params.by_energy, params.prepared);
    let mut graph = GraphBuilder::new();
    let inputs = params.add_inputs(&mut graph);
    let ParamsInputs {
        l_max,
        m_max,
        b_field,
        mixing,
        depth,
        red_mass,
        named,
        by_energy: _,
        prepared: _,
    } = inputs;

    let basis = derived!(graph, no_eq, |l_max, m_max| {
        builds.fetch_add(1, Ordering::Relaxed);
        space.select(|s| s[l] <= *l_max && s[m].abs() <= *m_max, |s| s[l])
    });
    let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));
    let rotation_blocks = derived!(graph, no_eq, |channels, basis| channels
        .angular_blocks(rotation(l).assemble_blocks(&basis)));
    let flip_blocks = derived!(graph, no_eq, |channels, basis| channels
        .angular_blocks(flip(m).assemble_blocks(&basis)));
    let well_masking = derived!(graph, no_eq, |basis| well(m).assemble(&basis));
    let curve = derived!(graph, no_eq, |depth| DynInteraction::new(Constant(*depth)));

    let states = derived!(graph, no_eq, |channels, named| named.then(|| channel_states(&channels)));

    let prepared_states = derived!(graph, no_eq, |channels| Some(lowest_states(&channels)));

    let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
    builder.asymptotic_term("rotation", b_field, rotation_blocks);
    builder.asymptotic_term("mixing", mixing, flip_blocks);
    builder.radial_term("well", well_masking, curve);
    if prepared {
        builder.prepared_states(prepared_states);
    } else if by_energy {
        let energies = derived!(builder.graph(), no_eq, |states, b_field, mixing| {
            let names = Option::as_ref(&states)?.names.clone();
            let energies = (names.names().iter())
                .map(|name| {
                    let (l, k) = (name.relative[0].value(), name.particles[0].level);

                    *b_field * (l + 1.0) + *mixing * SQRT_2 * (k as f64 - 1.0)
                })
                .collect();

            Some(ChannelEnergies { energies, names })
        });
        builder.channel_energies(energies);
    } else {
        builder.channel_states(states);
    }

    Toy {
        system: builder.build(),
        basis,
        l,
        m,
    }
}

/// Returns the eigenstates of `flip` in every block of `channels`, with the labels `k = -1/2, 1/2,
/// 3/2` of their levels, and a second particle with the only state `s = 0`.
fn channel_states(channels: &Channels) -> ChannelStates {
    let half = FRAC_1_SQRT_2;
    let eigenstates = [[0.5, -half, 0.5], [half, 0.0, -half], [0.5, half, 0.5]];
    let state = |level, label| ParticleState {
        level,
        labels: vec![label],
    };
    let names = (channels.l().iter())
        .flat_map(|&l| {
            (0..3).map(move |k| ChannelName {
                relative: vec![QuantumNumber::from(l as i32)],
                particles: [
                    state(k, QuantumNumber::from_doubled(2 * k as i32 - 1)),
                    state(0, QuantumNumber::from(0)),
                ],
                degeneracy: 2 * l + 1,
            })
        })
        .collect();
    let fields = NameFields {
        relative: vec!["l".into()],
        labels: [vec!["k".into()], vec!["s".into()]],
        levels: ["level".into(), "level_s".into()],
    };

    ChannelStates {
        blocks: vec![Mat::from_fn(3, 3, |i, k| eigenstates[k][i]); channels.l().len()],
        names: ChannelNames::new(fields, names, false),
    }
}

/// Returns the lowest eigenstate of `flip` in every block of `channels`.
fn lowest_states(channels: &Channels) -> PreparedStates {
    let states = (channels.l().iter().enumerate())
        .map(|(block, &l)| PreparedState {
            name: "lowest".into(),
            relative: vec![QuantumNumber::from(l as i32)],
            exchange_factor: 2,
            block,
            vector: vec![0.5, -FRAC_1_SQRT_2, 0.5],
        })
        .collect();

    PreparedStates {
        relative_fields: vec!["l".into()],
        states,
    }
}

/// The toy system with the default parameters.
pub fn default_toy() -> Toy {
    toy(Params::default(), Arc::new(AtomicUsize::new(0)))
}

/// Returns the only result of a calculation; panics on none or more than one.
pub fn single<D>(results: impl IntoIterator<Item = Result<D>>) -> Result<D> {
    let mut results = results.into_iter();
    let result = results.next().expect("one result");
    assert!(results.next().is_none(), "more than one result");

    result
}

/// The lowest asymptotic level of the default toy system (block `l = 0`): `B - √2 mixing`.
pub const THRESHOLD: f64 = 2.0 - 0.25 * SQRT_2;

/// Returns `H + V + L² / 2μr²` of the default toy system at `r`, assembled directly.
pub fn effective_hamiltonian(toy: &mut Toy, r: f64) -> Mat<f64> {
    let params = Params::default();
    let basis = toy.system.get(toy.basis);
    let centrifugal = factor_diag_mel!([toy.l], |[l]| (l * (l + 1)) as f64).assemble(&basis);

    params.b_field * rotation(toy.l).assemble(&basis)
        + params.mixing * flip(toy.m).assemble(&basis)
        + params.depth * well(toy.m).assemble(&basis)
        + (1.0 / (2.0 * params.red_mass * r * r)) * centrifugal
}

/// Returns a system with the inputs `inputs` of `graph`, one channel and no terms, for tests that
/// only change inputs.
pub fn system_of_inputs<I>(mut graph: GraphBuilder, inputs: I) -> System<I> {
    let channels = graph.derived(|_| {
        let mut space = FactorSpace::new();
        let l = space.push_factor(vec![0_u32]);

        Channels::of_basis(&Arc::new(space).select(|_| true, |x| x[l]), |&l| l)
    });
    let red_mass = graph.derived(|_| 1.0);

    SystemBuilder::new(graph, inputs, channels, red_mass).build()
}
