//! The library crates for defining coupled-channel problems and their calculations, as one
//! dependency.
//!
//! A crate that defines a [`Problem`](cc_calculations::Problem) depends on this crate, which
//! re-exports each library crate as a module of the same name. The [`prelude`] has the items that
//! nearly every problem needs:
//!
//! - [`cc_calculations`]: the problem trait, modifiers of the inputs and the calculations;
//! - [`cc_system`]: the graph of the inputs and the builders of a Hamiltonian on it;
//! - [`hilbert_space`]: spaces, bases and operators;
//! - [`spin_algebra`]: angular momenta and their operators;
//! - [`atomic_systems`]: structures of atoms and molecules, their operators and interactions;
//! - [`coupled_chan`]: interactions, couplings, propagators and the S-matrix;
//! - [`unit_systems`]: input values with units.
//!
//! The derives of [`Parameters`](cc_system::Parameters), [`Scan`](cc_calculations::Scan) and
//! [`Record`](cc_calculations::Record) work without `cc_system` and `cc_calculations` as
//! dependencies. Input types also derive `serde::Deserialize` and `schemars::JsonSchema`, so the
//! crate needs `serde` and `schemars` as dependencies of its own.
//!
//! The attribute `#[parameter(scan)]` on a field of the inputs lets calculations scan it, see
//! [`Scan`](cc_calculations::Scan); [`Problem`](cc_calculations::Problem#modifiers) has the steps for
//! modifiers that do more than set a field.
//!
//! Every problem has the [`standard_calculations`](cc_calculations::standard_calculations), unless it
//! chooses others. The docs of [`SingleCalc`](cc_calculations::SingleCalc) show how to add one.
//!
//! A program that runs problems from input files passes them as
//! [`AvailableProblems`](cc_calculations::AvailableProblems) to the command line interface of the
//! crate `coupled_chan_cli`, a separate dependency.
//!
//! # Examples
//!
//! A particle with the projections `m` of a spin, in the partial wave `l`. It has the energy
//! `magnetic_moment · magnetic_field · m` and the same potential in every channel. Its energy
//! levels can be scanned over the magnetic field:
//!
//! ```
//! use coupled_chan_rs::hilbert_space::factor_diag_mel;
//! use coupled_chan_rs::hilbert_space::factor_space::{
//!     FactorId,
//!     FactorSpace,
//! };
//! use coupled_chan_rs::prelude::*;
//! use serde::Deserialize;
//!
//! #[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
//! struct SpinBasis {
//!     m_max: i32,
//!     l: u32,
//! }
//!
//! #[derive(Clone, Debug, Deserialize, Parameters, Scan, schemars::JsonSchema)]
//! struct SpinParams {
//!     red_mass: Scalar<Mass>,
//!     magnetic_moment: Scalar<MagneticDipole>,
//!     #[parameter(scan(levels, bound_search))]
//!     magnetic_field: Scalar<MagneticField>,
//!     potential: Interactions,
//! }
//!
//! /// The factors of the space, which give the operators.
//! struct Spin {
//!     m: FactorId<i32>,
//! }
//!
//! struct SpinProblem;
//!
//! impl Problem for SpinProblem {
//!     type BasisRecipe = SpinBasis;
//!     type Params = SpinParams;
//!
//!     const NAME: &str = "spin in B field";
//!     const DESCRIPTION: &str = "Spin in a magnetic field";
//!
//!     fn build(
//!         mut graph: GraphBuilder,
//!         inputs: ProblemInputs<Self>,
//!     ) -> System<ProblemInputs<Self>> {
//!         let Inputs { basis, params } = inputs;
//!
//!         let structure = structure_node(
//!             &mut graph,
//!             basis.m_max,
//!             |space: &mut FactorSpace, &m_max| Spin {
//!                 m: space.push_factor((-m_max..=m_max).collect()),
//!             },
//!         );
//!         let l = basis.l;
//!         let states = derived!(graph, no_eq, |structure, l| structure
//!             .0
//!             .select(|_| true, |_| *l));
//!         let potential = params.potential;
//!         let curve = derived!(graph, no_eq, |potential| potential.interactions());
//!
//!         let mut builder =
//!             HamiltonianBuilder::new(graph, inputs, structure, states, params.red_mass);
//!         builder.asymptotic_term(
//!             "zeeman",
//!             (params.magnetic_moment, params.magnetic_field),
//!             |spin| factor_diag_mel!([spin.m], |[m]| m as f64),
//!         );
//!         builder.radial_term("potential", curve, |spin| {
//!             factor_diag_mel!([spin.m], |[_m]| 1.0)
//!         });
//!
//!         builder.build()
//!     }
//! }
//!
//! let basis = SpinBasis { m_max: 1, l: 0 };
//! let params = SpinParams {
//!     red_mass: Scalar::new(3.0, Mass, "u"),
//!     magnetic_moment: Scalar::new(1.0, MagneticDipole, "mu_bohr"),
//!     magnetic_field: Scalar::new(100.0, MagneticField, "Gauss"),
//!     potential: Interactions::Null,
//! };
//! let mut system = SpinProblem::system(basis, params);
//!
//! let zeeman = &system.asymptotic().blocks[0];
//! assert!(zeeman[(0, 0)] < 0.0);
//! assert_eq!(zeeman[(0, 0)], -zeeman[(2, 2)]);
//! ```

pub use atomic_systems;
pub use cc_calculations;
pub use cc_system;
pub use coupled_chan;
pub use hilbert_space;
pub use spin_algebra;
pub use unit_systems;

pub mod prelude;
