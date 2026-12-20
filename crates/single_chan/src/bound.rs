//! Bound-state search shared by single- and multi-channel problems.
//!
//! A bound state is found by varying one parameter `p` of the problem (usually the energy, or a
//! field or a potential scaling at fixed energy) until the solutions propagated outwards and
//! inwards match at an intermediate radius. The matching result at one `p` is a [`Mismatch`]: the
//! number of states on one side of `p` (counted by nodes) and a value whose root is the state.
//! [`BoundSearch`] needs nothing else, so it works for any problem that can produce a
//! [`Mismatch`]: it brackets each state between points whose node counts differ by one and refines
//! the bracket by bisection or Brent's method.

mod search;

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
