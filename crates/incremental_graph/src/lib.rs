//! Incremental computation on a graph of input and derived values.
//!
//! A [`GraphBuilder`] creates input nodes (values set from outside) and derived nodes (closures
//! reading other nodes through [`Cx::get`]) and builds a [`Graph`]. The graph computes derived
//! values on demand and caches them; after inputs change, a request recomputes only the nodes
//! whose recorded reads changed. A recomputed value equal to the previous one stops the
//! propagation (unless the node was created with [`GraphBuilder::derived_no_eq`]). Clones of a
//! graph are independent and keep the values computed before cloning.
//!
//! The [`derived!`] macro creates a derived node from a list of nodes it reads.
//!
//! # Examples
//!
//! ```
//! use incremental_graph::{
//!     GraphBuilder,
//!     derived,
//! };
//!
//! let mut b = GraphBuilder::new();
//! let a = b.input(2.0);
//! let c = b.input(3.0);
//! let product = derived!(b, |a, c| *a * *c);
//! let shifted = b.derived(move |cx| *cx.get(product) + 1.0);
//! let mut g = b.build();
//!
//! assert_eq!(*g.get(shifted), 7.0);
//! g.set(c, 4.0);
//! assert_eq!(*g.get(shifted), 9.0);
//! ```

mod graph;

pub use graph::{
    Cx,
    Graph,
    GraphBuilder,
    Input,
    Node,
};

/// Adds a derived node that reads the listed nodes to a [`GraphBuilder`].
///
/// `derived!(b, |x, y| body)` expands to a [`GraphBuilder::derived`] call whose closure reads
/// each listed node handle (an [`Input`] or [`Node`] in scope) with [`Cx::get`] and binds its
/// value (an [`Arc`](std::sync::Arc)) to the same name before evaluating `body`.
/// `derived!(b, no_eq, |x, y| body)` uses [`GraphBuilder::derived_no_eq`] instead. Nodes whose
/// reads depend on values need the closure form with [`Cx::get`].
///
/// # Examples
///
/// ```
/// use incremental_graph::{
///     GraphBuilder,
///     derived,
/// };
///
/// let mut b = GraphBuilder::new();
/// let n = b.input(3_usize);
/// let x = b.input(0.5_f64);
/// let powers = derived!(b, no_eq, |n, x| (0..*n)
///     .map(|k| x.powi(k as i32))
///     .collect::<Vec<f64>>());
/// let mut g = b.build();
///
/// assert_eq!(*g.get(powers), [1.0, 0.5, 0.25]);
/// ```
#[macro_export]
macro_rules! derived {
    ($builder:expr, no_eq, |$($node:ident),+ $(,)?| $body:expr) => {
        $builder.derived_no_eq(move |cx| {
            $(let $node = cx.get($node);)+
            $body
        })
    };
    ($builder:expr, |$($node:ident),+ $(,)?| $body:expr) => {
        $builder.derived(move |cx| {
            $(let $node = cx.get($node);)+
            $body
        })
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_derived_macro() {
        let mut b = GraphBuilder::new();
        let a = b.input(2);
        let c = b.input(5);
        let sum = derived!(b, |a, c| *a + *c);
        let product = derived!(b, no_eq, |sum, c| *sum * *c);
        let mut g = b.build();

        assert_eq!(*g.get(product), 35);
        g.set(a, 3);
        assert_eq!(*g.get(sum), 8);
        assert_eq!(*g.get(product), 40);
    }
}
