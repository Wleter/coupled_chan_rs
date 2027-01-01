use std::collections::HashSet;
use std::sync::Arc;

use coupled_chan::coupling::AngularBlocks;
use coupled_chan::coupling::masked::Masked;
use coupled_chan::multi_channel::Matrix;
use coupled_chan::{
    Composite,
    DynInteraction,
};
use hilbert_space::factor_space::Basis;
use incremental_graph::{
    Graph,
    GraphBuilder,
    Input,
    Node,
};

use crate::channel_states::{
    AsymptoticStates,
    ChannelEnergies,
    ChannelStates,
};
use crate::prepared_states::PreparedStates;
use crate::{
    Coupling,
    Parameters,
};

/// The layout of the channels: consecutive blocks of channels, each with one partial wave `l`.
///
/// Asymptotic terms are block diagonal in this layout ([`AngularBlocks`]) and radial maskings
/// are matrices on all channels in the same order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Channels {
    l: Vec<u32>,
    sizes: Vec<usize>,
}

impl Channels {
    /// Creates the layout of blocks with the partial waves `l` and the numbers of channels
    /// `sizes`.
    ///
    /// # Panics
    ///
    /// Panics if `l` and `sizes` have different lengths.
    pub fn new(l: Vec<u32>, sizes: Vec<usize>) -> Self {
        assert_eq!(l.len(), sizes.len(), "every block has one l and one size");

        Self { l, sizes }
    }

    /// Creates the layout of the blocks of `basis`, where `l(key)` is the partial wave of the
    /// block with key `key`.
    pub fn of_basis<K>(basis: &Basis<K>, l: impl Fn(&K) -> u32) -> Self {
        let blocks = basis.blocks();

        Self::new(
            blocks.iter().map(|block| l(block.key())).collect(),
            blocks.iter().map(|block| block.len()).collect(),
        )
    }

    /// Returns the partial wave of each block.
    pub fn l(&self) -> &[u32] {
        &self.l
    }

    /// Returns the number of channels of each block.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// Returns the number of channels.
    pub fn size(&self) -> usize {
        self.sizes.iter().sum()
    }

    /// Returns `blocks`, one matrix per block of the layout in the same order, as
    /// [`AngularBlocks`].
    ///
    /// # Panics
    ///
    /// Panics if the number of matrices or the shape of one of them does not match the layout.
    pub fn angular_blocks(&self, blocks: Vec<Matrix>) -> AngularBlocks {
        let blocks = AngularBlocks {
            l: self.l.clone(),
            blocks,
        };
        self.check_blocks(&blocks, "matrices");

        blocks
    }

    /// Returns zero [`AngularBlocks`] of this layout.
    pub fn zero_blocks(&self) -> AngularBlocks {
        AngularBlocks {
            l: self.l.clone(),
            blocks: self.sizes.iter().map(|&n| Matrix::zeros(n, n)).collect(),
        }
    }

    fn check_blocks(&self, blocks: &AngularBlocks, what: &str) {
        let sizes = blocks.blocks.iter().map(|block| (block.nrows(), block.ncols()));
        assert!(
            blocks.l == self.l && sizes.eq(self.sizes.iter().map(|&n| (n, n))),
            "{what} do not match the channel layout {self:?}"
        );
    }
}

/// A term `factor · blocks` of the asymptotic Hamiltonian.
#[derive(Clone, Debug)]
pub struct AsymptoticTerm {
    pub name: Box<str>,
    pub factor: f64,
    pub blocks: Arc<AngularBlocks>,
}

/// A term `curve(r) · masking` of the radial coupling.
#[derive(Clone, Debug)]
pub struct RadialTerm {
    pub name: Box<str>,
    pub masking: Arc<Matrix>,
    pub curve: DynInteraction,
}

/// The node that names all or some of the asymptotic channels of a system.
#[derive(Clone, Copy)]
enum NamedChannels {
    States(Node<Option<ChannelStates>>),
    Energies(Node<Option<ChannelEnergies>>),
    Prepared(Node<Option<PreparedStates>>),
}

/// A builder of a [`System`]: a [`GraphBuilder`] together with the problem's input handles `I`,
/// the channel layout, the reduced mass, and the registered Hamiltonian terms.
///
/// Terms are registered either one at a time from separate factor and matrix nodes, so that a
/// change of the factor does not recompute the matrix, or as a node holding a list of terms, for
/// terms whose number depends on input values. The system keeps the registration order (and the
/// order within lists).
pub struct SystemBuilder<I> {
    graph: GraphBuilder,
    inputs: I,
    channels: Node<Channels>,
    red_mass: Node<f64>,
    asymptotic: Vec<Node<Vec<AsymptoticTerm>>>,
    radial: Vec<Node<Vec<RadialTerm>>>,
    named_channels: Option<NamedChannels>,
}

impl<I> SystemBuilder<I> {
    /// Creates a builder of a system on `graph` with the input handles `inputs`, the channel
    /// layout `channels` and the reduced mass `red_mass` (in atomic units, like all values of
    /// the system).
    pub fn new(graph: GraphBuilder, inputs: I, channels: Node<Channels>, red_mass: impl Into<Node<f64>>) -> Self {
        Self {
            graph,
            inputs,
            channels,
            red_mass: red_mass.into(),
            asymptotic: Vec::new(),
            radial: Vec::new(),
            named_channels: None,
        }
    }

    /// Returns the graph builder, for adding nodes the terms are computed from.
    pub fn graph(&mut self) -> &mut GraphBuilder {
        &mut self.graph
    }

    /// Returns the input handles.
    pub fn inputs(&self) -> &I {
        &self.inputs
    }

    /// Returns the channel layout node.
    pub fn channels(&self) -> Node<Channels> {
        self.channels
    }

    /// Registers the asymptotic term `factor · blocks` named `name`.
    pub fn asymptotic_term(&mut self, name: &str, factor: impl Into<Node<f64>>, blocks: Node<AngularBlocks>) {
        let name: Box<str> = name.into();
        let factor = factor.into();
        let term = self.graph.derived_no_eq(move |cx| {
            vec![AsymptoticTerm {
                name: name.clone(),
                factor: *cx.get(factor),
                blocks: cx.get(blocks),
            }]
        });

        self.asymptotic.push(term);
    }

    /// Registers the asymptotic terms in the list `terms`.
    pub fn asymptotic_terms(&mut self, terms: Node<Vec<AsymptoticTerm>>) {
        self.asymptotic.push(terms);
    }

    /// Registers the radial term `curve(r) · masking` named `name`.
    pub fn radial_term(&mut self, name: &str, masking: Node<Matrix>, curve: Node<DynInteraction>) {
        let name: Box<str> = name.into();
        let term = self.graph.derived_no_eq(move |cx| {
            vec![RadialTerm {
                name: name.clone(),
                masking: cx.get(masking),
                curve: DynInteraction::clone(&cx.get(curve)),
            }]
        });

        self.radial.push(term);
    }

    /// Registers the radial terms in the list `terms`.
    pub fn radial_terms(&mut self, terms: Node<Vec<RadialTerm>>) {
        self.radial.push(terms);
    }

    /// Sets the named asymptotic channels, eigenstates of the sum of the asymptotic terms.
    ///
    /// For the values of the inputs at which the node is `None`, or if none of this,
    /// [`Self::channel_energies`] and [`Self::prepared_states`] is called, the channels are found
    /// by diagonalising the asymptotic Hamiltonian and have no names. The latest call of these
    /// three replaces the earlier ones.
    pub fn channel_states(&mut self, states: Node<Option<ChannelStates>>) {
        self.named_channels = Some(NamedChannels::States(states));
    }

    /// Sets the names of the asymptotic channels by their energies, the eigenvalues of the sum of
    /// the asymptotic terms.
    ///
    /// The channels are found by diagonalising the asymptotic Hamiltonian, so their signs are
    /// arbitrary and channels of equal energy are mixed ([`AsymptoticStates::mixed`]). For
    /// consistent signs give the states ([`Self::channel_states`]). Where the node is `None`, the
    /// channels have no names.
    pub fn channel_energies(&mut self, energies: Node<Option<ChannelEnergies>>) {
        self.named_channels = Some(NamedChannels::Energies(energies));
    }

    /// Sets the states in which the particles can be prepared, for a problem that does not name all
    /// of its channels.
    ///
    /// The channels are found by diagonalising the asymptotic Hamiltonian and have no names, except
    /// that those of the prepared states are known ([`AsymptoticStates::prepared`]). Where the node
    /// is `None`, they are not.
    pub fn prepared_states(&mut self, states: Node<Option<PreparedStates>>) {
        self.named_channels = Some(NamedChannels::Prepared(states));
    }

    /// Returns the system with the terms registered so far.
    ///
    /// The term lists, the asymptotic sum and the coupling of the system are computed on
    /// request; they panic if two asymptotic or two radial terms have the same name, or if
    /// a term does not match the channel layout. The asymptotic states panic if the given
    /// channel states or energies do not match the layout or are not eigenstates or eigenvalues of
    /// the asymptotic terms, up to rounding errors, or if prepared states do not match the layout.
    pub fn build(mut self) -> System<I> {
        let channels = self.channels;

        let lists = self.asymptotic;
        let asymptotic_terms = self.graph.derived_no_eq(move |cx| {
            let channels = cx.get(channels);
            let terms: Vec<AsymptoticTerm> = lists.iter().flat_map(|&list| cx.get(list).to_vec()).collect();
            check_unique_names("asymptotic", terms.iter().map(|term| &term.name));
            for term in &terms {
                channels.check_blocks(&term.blocks, &format!("blocks of asymptotic term {}", term.name));
            }

            terms
        });

        let asymptotic = self.graph.derived_no_eq(move |cx| {
            let mut sum = cx.get(channels).zero_blocks();
            for term in cx.get(asymptotic_terms).iter().filter(|term| term.factor != 0.0) {
                sum += term.blocks.scale(term.factor);
            }

            sum
        });

        let named_channels = self.named_channels;
        let asymptotic_states = self.graph.derived_no_eq(move |cx| {
            let hamiltonian = cx.get(asymptotic);
            let named = match named_channels {
                Some(NamedChannels::States(states)) => {
                    (cx.get(states).as_ref().as_ref()).map(|channels| AsymptoticStates::named(&hamiltonian, channels))
                }
                Some(NamedChannels::Energies(energies)) => (cx.get(energies).as_ref().as_ref())
                    .map(|channels| AsymptoticStates::named_by_energy(&hamiltonian, channels)),
                Some(NamedChannels::Prepared(states)) => (cx.get(states).as_ref().as_ref())
                    .map(|prepared| AsymptoticStates::with_prepared(&hamiltonian, prepared)),
                None => None,
            };

            named.unwrap_or_else(|| AsymptoticStates::unnamed(&hamiltonian))
        });

        let lists = self.radial;
        let radial_terms = self.graph.derived_no_eq(move |cx| {
            let size = cx.get(channels).size();
            let terms: Vec<RadialTerm> = lists.iter().flat_map(|&list| cx.get(list).to_vec()).collect();
            check_unique_names("radial", terms.iter().map(|term| &term.name));
            for term in &terms {
                assert!(
                    term.masking.nrows() == size && term.masking.ncols() == size,
                    "masking of radial term {} does not match the {size} channels",
                    term.name
                );
            }

            terms
        });

        let coupling = self.graph.derived_no_eq(move |cx| {
            let terms = cx.get(radial_terms);
            let nonzero = terms
                .iter()
                .filter(|term| term.masking.col_iter().any(|column| column.iter().any(|&x| x != 0.0)))
                .map(|term| Masked::new(term.curve.clone(), Matrix::clone(&term.masking)))
                .collect();

            Composite::new(nonzero)
        });

        System {
            graph: self.graph.build(),
            inputs: self.inputs,
            outputs: Outputs {
                channels,
                red_mass: self.red_mass,
                asymptotic_terms,
                asymptotic,
                asymptotic_states,
                radial_terms,
                coupling,
            },
        }
    }
}

fn check_unique_names<'a>(kind: &str, names: impl Iterator<Item = &'a Box<str>>) {
    let mut seen = HashSet::new();
    for name in names {
        assert!(seen.insert(name), "two {kind} terms named {name}");
    }
}

#[derive(Clone, Copy, Debug)]
struct Outputs {
    channels: Node<Channels>,
    red_mass: Node<f64>,
    asymptotic_terms: Node<Vec<AsymptoticTerm>>,
    asymptotic: Node<AngularBlocks>,
    asymptotic_states: Node<AsymptoticStates>,
    radial_terms: Node<Vec<RadialTerm>>,
    coupling: Node<Coupling>,
}

/// A coupled-channel system on a [`Graph`]: the asymptotic Hamiltonian `Σ factor · blocks`, the
/// radial coupling `Σ curve(r) · masking` and the reduced mass, computed from the problem's
/// inputs `I` and recomputed only where inputs changed.
///
/// Cloning is cheap and gives an independent system that keeps the values computed so far.
#[derive(Clone)]
pub struct System<I> {
    graph: Graph,
    inputs: I,
    outputs: Outputs,
}

impl<I> System<I> {
    /// Returns the input handles.
    pub fn inputs(&self) -> &I {
        &self.inputs
    }

    /// Returns the current value of `node`; see [`Graph::get`].
    pub fn get<T: Send + Sync + 'static>(&mut self, node: impl Into<Node<T>>) -> Arc<T> {
        self.graph.get(node)
    }

    /// Sets the value of `input`; see [`Graph::set`].
    pub fn set<T: PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, value: T) {
        self.graph.set(input, value)
    }

    /// Modifies the value of `input` in place with `f`; see [`Graph::update`].
    pub fn update<T: Clone + PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, f: impl FnOnce(&mut T)) {
        self.graph.update(input, f)
    }

    /// Returns a view that reads and changes only the inputs of the system.
    pub fn inputs_mut(&mut self) -> SystemInputs<'_, I> {
        SystemInputs {
            graph: &mut self.graph,
            inputs: &self.inputs,
        }
    }

    /// Computes all outputs of the system, so that clones made afterwards share them instead of
    /// computing them each.
    pub fn compute_outputs(&mut self) {
        let Outputs {
            channels,
            red_mass,
            asymptotic_terms,
            asymptotic,
            asymptotic_states,
            radial_terms,
            coupling,
        } = self.outputs;

        self.graph.get(channels);
        self.graph.get(red_mass);
        self.graph.get(asymptotic_terms);
        self.graph.get(asymptotic);
        self.graph.get(asymptotic_states);
        self.graph.get(radial_terms);
        self.graph.get(coupling);
    }

    /// Returns the channel layout.
    pub fn channels(&mut self) -> Arc<Channels> {
        self.graph.get(self.outputs.channels)
    }

    /// Returns the reduced mass in atomic units.
    pub fn red_mass(&mut self) -> f64 {
        *self.graph.get(self.outputs.red_mass)
    }

    /// Returns the asymptotic terms in registration order.
    pub fn asymptotic_terms(&mut self) -> Arc<Vec<AsymptoticTerm>> {
        self.graph.get(self.outputs.asymptotic_terms)
    }

    /// Returns the asymptotic Hamiltonian, the sum of the asymptotic terms (terms with a zero
    /// factor are skipped).
    pub fn asymptotic(&mut self) -> Arc<AngularBlocks> {
        self.graph.get(self.outputs.asymptotic)
    }

    /// Returns the channels at infinite distance: the eigenstates of the asymptotic Hamiltonian.
    pub fn asymptotic_states(&mut self) -> Arc<AsymptoticStates> {
        self.graph.get(self.outputs.asymptotic_states)
    }

    /// Returns the radial terms in registration order.
    pub fn radial_terms(&mut self) -> Arc<Vec<RadialTerm>> {
        self.graph.get(self.outputs.radial_terms)
    }

    /// Returns the radial coupling, the sum of the radial terms (terms with a zero masking are
    /// skipped).
    pub fn coupling(&mut self) -> Arc<Coupling> {
        self.graph.get(self.outputs.coupling)
    }
}

/// A view of a [`System`] that reads and changes its inputs and cannot request derived values.
///
/// Changing several inputs through it never recomputes anything in between: derived values are
/// computed only when requested from the system afterwards, from all changed inputs at once.
pub struct SystemInputs<'a, I> {
    graph: &'a mut Graph,
    inputs: &'a I,
}

impl<I> SystemInputs<'_, I> {
    /// Returns the input handles.
    pub fn handles(&self) -> &I {
        self.inputs
    }

    /// Returns the current value of `input`.
    pub fn get<T: Send + Sync + 'static>(&mut self, input: Input<T>) -> Arc<T> {
        self.graph.get(input)
    }

    /// Returns copies of the current values of the parameters with the handles `inputs`; see
    /// [`Parameters::read_inputs`].
    pub fn read<P: Parameters>(&mut self, inputs: P::Inputs) -> P {
        P::read_inputs(inputs, self.graph)
    }

    /// Sets the value of `input`; see [`Graph::set`].
    pub fn set<T: PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, value: T) {
        self.graph.set(input, value)
    }

    /// Modifies the value of `input` in place with `f`; see [`Graph::update`].
    pub fn update<T: Clone + PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, f: impl FnOnce(&mut T)) {
        self.graph.update(input, f)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{
        AtomicUsize,
        Ordering,
    };

    use coupled_chan::coupling::RCoupling;
    use coupled_chan::{
        AsymptoteDep,
        Interaction,
    };
    use hilbert_space::factor_operator::FactorOperator;
    use hilbert_space::factor_space::{
        FactorId,
        FactorSpace,
    };
    use hilbert_space::{
        factor_diag_mel,
        factor_mel,
    };

    use super::*;
    use crate::derived;

    #[derive(Parameters)]
    struct Params {
        l_max: u32,
        b_field: f64,
        g_factor: f64,
        depth: f64,
        red_mass: f64,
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

    fn zeeman(m: FactorId<i32>) -> FactorOperator {
        factor_diag_mel!([m], |[m]| m as f64)
    }

    fn quadratic(m: FactorId<i32>) -> FactorOperator {
        factor_diag_mel!([m], |[m]| (m * m) as f64)
    }

    fn flip(m: FactorId<i32>) -> FactorOperator {
        factor_mel!([m], |[m]| if (m.bra - m.ket).abs() == 1 { 1.0 } else { 0.0 })
    }

    /// Nodes of a toy problem: a partial wave `l ≤ l_max` and a projection `m ∈ {-1, 0, 1}`,
    /// blocked by `l`, with asymptotic terms `g B m` and `B² m²` and radial terms `depth · flip`
    /// and `depth · 0`.
    struct Toy {
        builder: SystemBuilder<ParamsInputs>,
        basis: Node<Basis<u32>>,
        m: FactorId<i32>,
        /// Number of assemblies of the Zeeman blocks.
        assemblies: Arc<AtomicUsize>,
        zeeman_factor: Node<f64>,
        zeeman_blocks: Node<AngularBlocks>,
        quadratic_factor: Node<f64>,
        quadratic_blocks: Node<AngularBlocks>,
        masking: Node<Matrix>,
        zero_masking: Node<Matrix>,
        curve: Node<DynInteraction>,
    }

    fn toy() -> Toy {
        let mut space = FactorSpace::new();
        let l = space.push_factor(vec![0_u32, 1, 2]);
        let m = space.push_factor(vec![-1_i32, 0, 1]);
        let space = Arc::new(space);

        let params = Params {
            l_max: 1,
            b_field: 2.0,
            g_factor: 0.5,
            depth: -3.0,
            red_mass: 7.0,
        };
        let mut graph = GraphBuilder::new();
        let inputs = params.add_inputs(&mut graph);
        let ParamsInputs {
            l_max,
            b_field,
            g_factor,
            depth,
            red_mass,
        } = inputs;

        let basis = derived!(graph, no_eq, |l_max| space.select(|s| s[l] <= *l_max, |s| s[l]));
        let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));

        let assemblies = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&assemblies);
        let zeeman_blocks = derived!(graph, no_eq, |channels, basis| {
            counter.fetch_add(1, Ordering::Relaxed);
            channels.angular_blocks(zeeman(m).assemble_blocks(&basis))
        });
        let quadratic_blocks = derived!(graph, no_eq, |channels, basis| channels
            .angular_blocks(quadratic(m).assemble_blocks(&basis)));
        let masking = derived!(graph, no_eq, |basis| flip(m).assemble(&basis));
        let zero_masking = derived!(graph, no_eq, |basis| FactorOperator::zero().assemble(&basis));

        let zeeman_factor = derived!(graph, |g_factor, b_field| *g_factor * *b_field);
        let quadratic_factor = derived!(graph, |b_field| b_field.powi(2));
        let curve = derived!(graph, no_eq, |depth| DynInteraction::new(Constant(*depth)));

        Toy {
            builder: SystemBuilder::new(graph, inputs, channels, red_mass),
            basis,
            m,
            assemblies,
            zeeman_factor,
            zeeman_blocks,
            quadratic_factor,
            quadratic_blocks,
            masking,
            zero_masking,
            curve,
        }
    }

    /// Returns the toy system with all its terms, its basis node and its projection factor.
    fn toy_system() -> (System<ParamsInputs>, Node<Basis<u32>>, FactorId<i32>, Arc<AtomicUsize>) {
        let mut toy = toy();
        toy.builder.asymptotic_term("zeeman", toy.zeeman_factor, toy.zeeman_blocks);
        toy.builder
            .asymptotic_term("quadratic", toy.quadratic_factor, toy.quadratic_blocks);
        toy.builder.radial_term("flip", toy.masking, toy.curve);
        toy.builder.radial_term("zero", toy.zero_masking, toy.curve);

        (toy.builder.build(), toy.basis, toy.m, toy.assemblies)
    }

    /// Checks the outputs of the toy system against matrices assembled directly in its basis.
    fn assert_outputs(system: &mut System<ParamsInputs>, basis: Node<Basis<u32>>, m: FactorId<i32>) {
        let basis = system.get(basis);
        let b_field = *system.get(system.inputs().b_field);
        let g_factor = *system.get(system.inputs().g_factor);
        let depth = *system.get(system.inputs().depth);

        let expected = (g_factor * b_field) * zeeman(m).assemble(&basis) + b_field.powi(2) * quadratic(m).assemble(&basis);
        assert_eq!(system.asymptotic().as_matrix(), expected);

        let coupling = system.coupling();
        assert_eq!(coupling.components.len(), 1);
        assert_eq!(coupling.value(1.5), depth * flip(m).assemble(&basis));
    }

    #[test]
    #[should_panic(expected = "every block has one l and one size")]
    fn test_channels_lengths() {
        Channels::new(vec![0, 2], vec![1]);
    }

    #[test]
    fn test_system_outputs() {
        let (mut system, basis, m, _) = toy_system();

        let channels = system.channels();
        assert_eq!(channels.l(), [0, 1]);
        assert_eq!(channels.sizes(), [3, 3]);
        assert_eq!(system.red_mass(), 7.0);

        let names: Vec<Box<str>> = system.asymptotic_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["zeeman".into(), "quadratic".into()]);
        let names: Vec<Box<str>> = system.radial_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["flip".into(), "zero".into()]);

        assert_outputs(&mut system, basis, m);
    }

    #[test]
    fn test_system_recomputation() {
        let (mut system, basis, m, assemblies) = toy_system();
        assert_outputs(&mut system, basis, m);
        assert_eq!(assemblies.load(Ordering::Relaxed), 1);

        system.set(system.inputs().b_field, 3.0);
        system.set(system.inputs().depth, -1.0);
        assert_outputs(&mut system, basis, m);
        assert_eq!(assemblies.load(Ordering::Relaxed), 1);

        system.set(system.inputs().l_max, 2);
        assert_outputs(&mut system, basis, m);
        assert_eq!(assemblies.load(Ordering::Relaxed), 2);
        assert_eq!(system.channels().sizes(), [3, 3, 3]);
    }

    #[test]
    fn test_system_term_list() {
        let mut toy = toy();
        let (zeeman_factor, zeeman_blocks) = (toy.zeeman_factor, toy.zeeman_blocks);
        let l_max = toy.builder.inputs().l_max;
        // one term per partial wave up to `l_max`, a count that depends on an input
        let terms = derived!(toy.builder.graph(), no_eq, |l_max, zeeman_factor, zeeman_blocks| {
            (0..=*l_max)
                .map(|l| AsymptoticTerm {
                    name: format!("zeeman_{l}").into(),
                    factor: l as f64 * *zeeman_factor,
                    blocks: Arc::clone(&zeeman_blocks),
                })
                .collect()
        });
        toy.builder.asymptotic_terms(terms);
        let mut system = toy.builder.build();

        let basis = system.get(toy.basis);
        assert_eq!(system.asymptotic_terms().len(), 2);
        // factors 0 · g B and 1 · g B
        assert_eq!(system.asymptotic().as_matrix(), 1.0 * zeeman(toy.m).assemble(&basis));

        system.set(system.inputs().l_max, 2);
        let basis = system.get(toy.basis);
        assert_eq!(system.asymptotic_terms().len(), 3);
        assert_eq!(system.asymptotic().as_matrix(), 3.0 * zeeman(toy.m).assemble(&basis));
    }

    #[test]
    #[should_panic(expected = "two asymptotic terms named zeeman")]
    fn test_system_duplicate_names() {
        let mut toy = toy();
        toy.builder.asymptotic_term("zeeman", toy.zeeman_factor, toy.zeeman_blocks);
        toy.builder
            .asymptotic_term("zeeman", toy.quadratic_factor, toy.quadratic_blocks);

        toy.builder.build().asymptotic();
    }

    #[test]
    #[should_panic(expected = "blocks of asymptotic term wrong do not match the channel layout")]
    fn test_system_layout_mismatch() {
        let mut toy = toy();
        let wrong = toy.builder.graph().derived_no_eq(|_| {
            vec![AsymptoticTerm {
                name: "wrong".into(),
                factor: 1.0,
                blocks: Arc::new(AngularBlocks {
                    l: vec![0],
                    blocks: vec![Matrix::zeros(3, 3)],
                }),
            }]
        });
        toy.builder.asymptotic_terms(wrong);

        toy.builder.build().asymptotic();
    }

    #[test]
    #[should_panic(expected = "masking of radial term flip does not match the 6 channels")]
    fn test_system_masking_mismatch() {
        let mut toy = toy();
        let masking = toy.builder.graph().derived_no_eq(|_| Matrix::zeros(3, 3));
        toy.builder.radial_term("flip", masking, toy.curve);

        toy.builder.build().coupling();
    }
}
