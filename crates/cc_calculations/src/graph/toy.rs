//! A toy system for the tests of the graph calculations.

use std::sync::Arc;
use std::sync::atomic::{
    AtomicUsize,
    Ordering,
};

use cc_system::graph::{
    Channels,
    GraphBuilder,
    GraphParameters,
    Node,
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
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};

#[derive(GraphParameters)]
pub struct Params {
    pub l_max: u32,
    pub m_max: i32,
    pub b_field: f64,
    pub mixing: f64,
    pub depth: f64,
    pub red_mass: f64,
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

    let mut graph = GraphBuilder::new();
    let inputs = params.add_inputs(&mut graph);
    let ParamsInputs {
        l_max,
        m_max,
        b_field,
        mixing,
        depth,
        red_mass,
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

    let mut builder = SystemBuilder::new(graph, inputs, channels, red_mass);
    builder.asymptotic_term("rotation", b_field, rotation_blocks);
    builder.asymptotic_term("mixing", mixing, flip_blocks);
    builder.radial_term("well", well_masking, curve);

    Toy {
        system: builder.build(),
        basis,
        l,
        m,
    }
}
