//! Hamiltonian terms from operators of a structure.

use std::sync::Arc;

use coupled_chan::DynInteraction;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorSpace,
};
use incremental_graph::{
    GraphBuilder,
    Input,
    Node,
    derived,
};
use unit_systems::atomic_units;
use unit_systems::quantities::{
    PhysQuantity,
    Scalar,
};

use crate::system::{
    Channels,
    RadialTerm,
    System,
    SystemBuilder,
};

/// A space and the handles `S` of its factors, which give the operators on them.
pub type Structure<S> = (Arc<FactorSpace>, S);

/// Returns the node of the structure of `recipe`, whose factors `push` adds to an empty space.
pub fn structure_node<R: Send + Sync + 'static, S: Send + Sync + 'static>(
    graph: &mut GraphBuilder,
    recipe: impl Into<Node<R>>,
    push: impl Fn(&mut FactorSpace, &R) -> S + Send + Sync + 'static,
) -> Node<Structure<S>> {
    let recipe = recipe.into();

    derived!(graph, no_eq, |recipe| {
        let mut space = FactorSpace::new();
        let handles = push(&mut space, &recipe);

        (Arc::new(space), handles)
    })
}

/// Returns the value of `scalar` in atomic units.
///
/// # Panics
///
/// Panics if the unit of the scalar is not known.
pub fn au<Q: PhysQuantity>(scalar: &Scalar<Q>) -> f64 {
    atomic_units::units_converter().scalar_value(scalar)
}

/// A number computed on a graph, in atomic units.
///
/// Implemented for nodes and inputs of numbers already in atomic units, for inputs with units
/// ([`Scalar`]), and for pairs, which are the product of their elements.
pub trait ScalarSource {
    /// Returns the node of the number in atomic units, adding it to `graph` if needed.
    fn au_node(self, graph: &mut GraphBuilder) -> Node<f64>;
}

impl ScalarSource for Node<f64> {
    fn au_node(self, _graph: &mut GraphBuilder) -> Node<f64> {
        self
    }
}

impl ScalarSource for Input<f64> {
    fn au_node(self, _graph: &mut GraphBuilder) -> Node<f64> {
        self.into()
    }
}

/// The node panics if the unit of the scalar is not known.
impl<Q: PhysQuantity + Send + Sync> ScalarSource for Input<Scalar<Q>> {
    fn au_node(self, graph: &mut GraphBuilder) -> Node<f64> {
        let scalar = self;

        derived!(graph, |scalar| au(&scalar))
    }
}

impl<A: ScalarSource, B: ScalarSource> ScalarSource for (A, B) {
    fn au_node(self, graph: &mut GraphBuilder) -> Node<f64> {
        let a = self.0.au_node(graph);
        let b = self.1.au_node(graph);

        derived!(graph, |a, b| *a * *b)
    }
}

/// A builder of a [`System`] from operators of a structure with factor handles `S`, assembled in a
/// basis blocked by the partial wave `l`.
///
/// Each term is a factor or a curve times an operator. The matrices of the operators are separate
/// nodes, so they are assembled again only if the structure or the basis changes, not with the
/// factors and the curves. Terms of another form are registered on the underlying
/// [`SystemBuilder`], see [`system`](HamiltonianBuilder::system).
///
/// # Examples
///
/// A projection `m` with the energy `g B m`, coupled to `m ± 1` by the potential `-1 / r^6`:
///
/// ```
/// use cc_system::{
///     GraphBuilder,
///     HamiltonianBuilder,
///     Parameters,
///     derived,
///     structure_node,
/// };
/// use coupled_chan::DynInteraction;
/// use coupled_chan::dispersion::PowerLaw;
/// use hilbert_space::factor_space::{
///     FactorId,
///     FactorSpace,
/// };
/// use hilbert_space::{
///     factor_diag_mel,
///     factor_mel,
/// };
///
/// #[derive(Parameters)]
/// struct Params {
///     m_max: i32,
///     b_field: f64,
///     g_factor: f64,
///     red_mass: f64,
/// }
///
/// struct Projection {
///     m: FactorId<i32>,
/// }
///
/// let params = Params {
///     m_max: 1,
///     b_field: 2.0,
///     g_factor: 0.5,
///     red_mass: 10.0,
/// };
/// let mut graph = GraphBuilder::new();
/// let inputs = params.add_inputs(&mut graph);
///
/// let structure = structure_node(
///     &mut graph,
///     inputs.m_max,
///     |space: &mut FactorSpace, &m_max| Projection {
///         m: space.push_factor((-m_max..=m_max).collect()),
///     },
/// );
/// // a single block of `l = 0`
/// let basis = derived!(graph, no_eq, |structure| structure
///     .0
///     .select(|_| true, |_| 0));
/// let curve = graph.derived_no_eq(|_| DynInteraction::new(PowerLaw::new(-1.0, -6)));
///
/// let mut builder = HamiltonianBuilder::new(graph, inputs, structure, basis, inputs.red_mass);
/// builder.asymptotic_term("zeeman", (inputs.g_factor, inputs.b_field), |p| {
///     factor_diag_mel!([p.m], |[m]| m as f64)
/// });
/// builder.radial_term("coupling", curve, |p| {
///     factor_mel!([p.m], |[m]| if (m.bra - m.ket).abs() == 1 {
///         1.0
///     } else {
///         0.0
///     })
/// });
/// let mut system = builder.build();
///
/// assert_eq!(system.asymptotic().blocks[0][(0, 0)], -1.0);
/// system.set(inputs.b_field, 6.0);
/// assert_eq!(system.asymptotic().blocks[0][(0, 0)], -3.0);
/// ```
pub struct HamiltonianBuilder<I, S> {
    system: SystemBuilder<I>,
    structure: Node<Structure<S>>,
    basis: Node<Basis<u32>>,
}

impl<I, S: Send + Sync + 'static> HamiltonianBuilder<I, S> {
    /// Creates a builder of a system on `graph` with the input handles `inputs`, the reduced mass
    /// `red_mass` and the states of `basis` as channels, with the key `l` of their block as the
    /// partial wave.
    ///
    /// Operators of `structure` have to be assemblable in `basis`: it is a basis of the space of
    /// `structure`, or of a space in which some of its factors are replaced.
    pub fn new(
        mut graph: GraphBuilder,
        inputs: I,
        structure: Node<Structure<S>>,
        basis: Node<Basis<u32>>,
        red_mass: impl ScalarSource,
    ) -> Self {
        let channels = derived!(graph, |basis| Channels::of_basis(&basis, |&l| l));
        let red_mass = red_mass.au_node(&mut graph);

        Self {
            system: SystemBuilder::new(graph, inputs, channels, red_mass),
            structure,
            basis,
        }
    }

    /// Returns the graph builder, for adding nodes the terms are computed from.
    pub fn graph(&mut self) -> &mut GraphBuilder {
        self.system.graph()
    }

    /// Returns the builder of the system, for registering terms from nodes of their matrices, lists
    /// of terms and channel states.
    pub fn system(&mut self) -> &mut SystemBuilder<I> {
        &mut self.system
    }

    /// Registers the asymptotic term `factor · operator` named `name`.
    ///
    /// The operator has to conserve `l`: its elements between blocks are not included.
    pub fn asymptotic_term(
        &mut self,
        name: &str,
        factor: impl ScalarSource,
        operator: impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
    ) {
        let (structure, basis, channels) = (self.structure, self.basis, self.system.channels());
        let graph = self.system.graph();
        let factor = factor.au_node(graph);
        let blocks = derived!(graph, no_eq, |structure, basis, channels| {
            channels.angular_blocks(operator(&structure.1).assemble_blocks(&basis))
        });

        self.system.asymptotic_term(name, factor, blocks);
    }

    /// Registers the radial term `curve(r) · operator` named `name`.
    pub fn radial_term(
        &mut self,
        name: &str,
        curve: Node<DynInteraction>,
        operator: impl Fn(&S) -> FactorOperator + Send + Sync + 'static,
    ) {
        let (structure, basis) = (self.structure, self.basis);
        let masking = derived!(self.system.graph(), no_eq, |structure, basis| {
            operator(&structure.1).assemble(&basis)
        });

        self.system.radial_term(name, masking, curve);
    }

    /// Registers a radial term `curve(r) · operator(key)` named `name(key)` for each of `keys`,
    /// with its curve at the same position in `curves`.
    ///
    /// The keys can depend on the inputs, e.g. the total spins of a recipe.
    ///
    /// # Panics
    ///
    /// The system panics on computing its radial terms if the numbers of keys and curves differ.
    pub fn radial_family<K: Send + Sync + 'static>(
        &mut self,
        keys: Node<Vec<K>>,
        name: impl Fn(&K) -> String + Send + Sync + 'static,
        curves: Node<Vec<DynInteraction>>,
        operator: impl Fn(&S, &K) -> FactorOperator + Send + Sync + 'static,
    ) {
        let (structure, basis) = (self.structure, self.basis);
        let graph = self.system.graph();
        let maskings = derived!(graph, no_eq, |structure, basis, keys| {
            (keys.iter())
                .map(|key| Arc::new(operator(&structure.1, key).assemble(&basis)))
                .collect::<Vec<_>>()
        });
        let terms = derived!(graph, no_eq, |keys, maskings, curves| {
            assert_eq!(
                keys.len(),
                curves.len(),
                "a family of radial terms needs a curve for every key"
            );

            (keys.iter().zip(maskings.iter()).zip(curves.iter()))
                .map(|((key, masking), curve)| RadialTerm {
                    name: name(key).into(),
                    masking: Arc::clone(masking),
                    curve: curve.clone(),
                })
                .collect::<Vec<_>>()
        });

        self.system.radial_terms(terms);
    }

    /// Returns the system with the terms registered so far, see [`SystemBuilder::build`].
    pub fn build(self) -> System<I> {
        self.system.build()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{
        AtomicUsize,
        Ordering,
    };

    use cc_math_utils::assert_approx_eq;
    use coupled_chan::coupling::RCoupling;
    use coupled_chan::dispersion::PowerLaw;
    use coupled_chan::multi_channel::Matrix;
    use hilbert_space::factor_space::FactorId;
    use hilbert_space::{
        factor_diag_mel,
        factor_mel,
    };
    use unit_systems::quantities::phys_quantities::Energy;

    use super::*;
    use crate::Parameters;

    #[derive(Parameters)]
    struct Params {
        l_max: u32,
        energy: Scalar<Energy>,
        scaling: f64,
        depths: Vec<f64>,
        red_mass: f64,
    }

    #[derive(Clone, Copy)]
    struct Handles {
        l: FactorId<u32>,
        m: FactorId<i32>,
    }

    fn projection(h: &Handles) -> FactorOperator {
        factor_diag_mel!([h.m], |[m]| m as f64)
    }

    /// Couples states with `|m - m'| = step`, of all `l`.
    fn flip(h: &Handles, step: i32) -> FactorOperator {
        factor_mel!([h.l, h.m], |[_l, m]| if (m.bra - m.ket).abs() == step { 1.0 } else { 0.0 })
    }

    struct Toy {
        builder: HamiltonianBuilder<ParamsInputs, Handles>,
        /// The steps `0, 1, …`, one for each of `depths`.
        keys: Node<Vec<i32>>,
        /// The curves `depth / r`.
        curves: Node<Vec<DynInteraction>>,
    }

    /// States `|l m⟩` with `l ≤ l_max` and `|m| ≤ 1`, without terms.
    fn toy() -> Toy {
        let params = Params {
            l_max: 1,
            // the hartree in cm⁻¹, CODATA 2022
            energy: Scalar::new(219_474.631_363_14, Energy, "cm_inv"),
            scaling: 3.0,
            depths: vec![-2.0, 5.0],
            red_mass: 7.0,
        };
        let mut graph = GraphBuilder::new();
        let inputs = params.add_inputs(&mut graph);
        let depths = inputs.depths;

        let structure = structure_node(&mut graph, inputs.l_max, |space: &mut FactorSpace, &l_max| Handles {
            l: space.push_factor((0..=l_max).collect()),
            m: space.push_factor(vec![-1, 0, 1]),
        });
        let basis = derived!(graph, no_eq, |structure| {
            let (space, handles) = &*structure;
            space.select(|_| true, |x| x[handles.l])
        });
        let keys = derived!(graph, |depths| (0..depths.len() as i32).collect::<Vec<_>>());
        let curves = derived!(graph, no_eq, |depths| {
            (depths.iter())
                .map(|&depth| DynInteraction::new(PowerLaw::new(depth, -1)))
                .collect::<Vec<_>>()
        });

        Toy {
            builder: HamiltonianBuilder::new(graph, inputs, structure, basis, inputs.red_mass),
            keys,
            curves,
        }
    }

    /// Returns the matrix with the elements `element(m, m')` for `l = l'` or, if `all_l`, any `l`.
    fn expected(l_max: usize, all_l: bool, element: impl Fn(i32, i32) -> f64) -> Matrix {
        let n = 3 * (l_max + 1);
        Matrix::from_fn(n, n, |i, j| {
            if all_l || i / 3 == j / 3 {
                element((i % 3) as i32 - 1, (j % 3) as i32 - 1)
            } else {
                0.0
            }
        })
    }

    #[test]
    fn test_asymptotic_term() {
        let Toy { mut builder, .. } = toy();
        let inputs = *builder.system().inputs();
        builder.asymptotic_term("projection", (inputs.energy, inputs.scaling), projection);
        let mut system = builder.build();

        assert_eq!(system.channels().l(), [0, 1]);
        assert_eq!(system.red_mass(), 7.0);
        // an energy of 1 hartree
        let matrix = |l_max, factor| expected(l_max, false, |m, n| if m == n { factor * m as f64 } else { 0.0 });
        assert_approx_eq!(mat => system.asymptotic().as_matrix(), matrix(1, 3.0), 1e-9);

        system.set(inputs.scaling, -0.5);
        system.set(inputs.l_max, 2);
        assert_approx_eq!(mat => system.asymptotic().as_matrix(), matrix(2, -0.5), 1e-9);
    }

    /// The matrices are assembled again with the basis, not with the curves.
    #[test]
    fn test_radial_terms() {
        let Toy {
            mut builder,
            keys,
            curves,
        } = toy();
        let inputs = *builder.system().inputs();
        let assemblies = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&assemblies);
        let curve = builder.graph().derived_no_eq(|_| DynInteraction::new(PowerLaw::new(1.0, -1)));
        builder.radial_term("double", curve, |h| flip(h, 2));
        builder.radial_family(
            keys,
            |step| format!("step_{step}"),
            curves,
            move |h, &step| {
                counter.fetch_add(1, Ordering::Relaxed);
                flip(h, step)
            },
        );
        let mut system = builder.build();

        let names: Vec<Box<str>> = system.radial_terms().iter().map(|term| term.name.clone()).collect();
        assert_eq!(names, ["double", "step_0", "step_1"].map(Box::<str>::from));
        // elements by `|m - m'|`, at r = 2
        let matrix = |l_max, steps: [f64; 3]| expected(l_max, true, |m, n| steps[(m - n).unsigned_abs() as usize] / 2.0);
        assert_eq!(system.coupling().value(2.0), matrix(1, [-2.0, 5.0, 1.0]));
        assert_eq!(assemblies.load(Ordering::Relaxed), 2);

        system.set(inputs.depths, vec![4.0, 3.0]);
        assert_eq!(system.coupling().value(2.0), matrix(1, [4.0, 3.0, 1.0]));
        assert_eq!(assemblies.load(Ordering::Relaxed), 2);

        system.set(inputs.l_max, 0);
        assert_eq!(system.coupling().value(2.0), matrix(0, [4.0, 3.0, 1.0]));
        assert_eq!(assemblies.load(Ordering::Relaxed), 4);
    }

    #[test]
    #[should_panic(expected = "a family of radial terms needs a curve for every key")]
    fn test_radial_family_missing_curve() {
        let Toy { mut builder, curves, .. } = toy();
        let keys = builder.graph().derived(|_| vec![0, 1, 2]);
        builder.radial_family(keys, |step| step.to_string(), curves, |h, &step| flip(h, step));

        builder.build().radial_terms();
    }
}
