//! Bound-state search shared by single- and multi-channel problems.
//!
//! A bound state is found by varying one parameter `p` of the problem (usually the energy, or a
//! field or a potential scaling at fixed energy) until the solutions propagated outwards and
//! inwards match at an intermediate radius. The matching result at one `p` is a [`Mismatch`]: the
//! number of states on one side of `p` (counted by nodes) and a value whose root is the state.
//! [`BoundSearch`] needs nothing else, so it works for any problem that can produce a
//! [`Mismatch`]: it brackets each state between points whose node counts differ by one and refines
//! the bracket by bisection or Brent's method.
//!
//! The radial side is described by a [`BoundRegion`] (radii and
//! [`BoundaryCondition`](crate::cc_propagator::BoundaryCondition)s at both ends) and, for
//! one channel, a [`BoundSetup`] that adds the propagation methods
//! ([`SingleChanLogDerivMethod`](crate::SingleChanLogDerivMethod)) and returns the
//! [`SingleChanMismatch`] and the [`WaveFunction`] for a given `W`. All quantities are in the units
//! of `W` (atomic units in practice).
//!
//! # Examples
//!
//! The bound states of a single channel, searched in energy:
//!
//! ```no_run
//! # use single_chan::bound::*;
//! # use single_chan::cc_propagator::Boundary;
//! # use single_chan::interaction::{CollisionWFunction, func_potential::FuncPotential};
//! # use single_chan::{SingleChanLogDerivMethod, SingleChanLogDerivPropagator, WFunction};
//! # struct Johnson;
//! # impl SingleChanLogDerivMethod for Johnson {
//! #     fn propagator<'a, W: WFunction>(&self, _: Boundary<f64>, _: &'a W)
//! #         -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> { unimplemented!() }
//! # }
//! # let mass = 1.;
//! let potential = |r: f64| 10. * (1. - (5. - r).exp()).powi(2) - 10.;
//! let setup = BoundSetup::new(BoundRegion::new(1., 5., 30.)?, Johnson, Johnson);
//! let search = BoundSearch::new([-10., -0.1], 1e-10)?;
//!
//! let states = search.find(|energy| {
//!     let w = CollisionWFunction::new(FuncPotential::new_unknown(potential), mass, energy, 0);
//!     setup.mismatch(&w)
//! });
//! for state in states {
//!     let state = state?;
//!     let w = CollisionWFunction::new(
//!         FuncPotential::new_unknown(potential),
//!         mass,
//!         state.parameter,
//!         0,
//!     );
//!     println!("{state:?}: {:?}", setup.wave_function(&w));
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod region;
mod search;
mod single;
mod wave;

pub use region::{
    BoundRegion,
    InvalidRegion,
};
pub use search::{
    BoundSearch,
    BoundSearchError,
    BoundState,
    BoundStates,
    Mismatch,
    NodeRange,
    SearchMethod,
    StateOrder,
};
pub use single::{
    BoundSetup,
    SingleChanMismatch,
};
pub use wave::WaveFunction;
