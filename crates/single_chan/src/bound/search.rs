use std::convert::Infallible;
use std::error::Error;
use std::fmt::Display;
use std::iter;
use std::ops::Range;

use cc_math_utils::{
    RootError,
    brent_root_method,
};

/// The result of matching the outward and inward solutions at one value of the search parameter.
///
/// The node count `N(p)` of a point is the number of bound states that lie on the side of `p`
/// towards which the count falls. A state with `t` nodes therefore lies between points with
/// `N = t` and `N = t + 1`.
pub trait Mismatch {
    /// Returns the node count of this point.
    fn nodes(&self) -> u64;

    /// Returns the value whose root in `p` is the state with `target` nodes, or `None` if this
    /// point does not give it.
    ///
    /// Near the state the value must be positive on its side with `N = target`, negative on its
    /// side with `N = target + 1` and continuous in between. The search asks for it only at points
    /// with node count `target` or `target + 1`.
    fn root_value(&self, target: u64) -> Option<f64>;
}

/// The method that locates a bound state inside its bracket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchMethod {
    /// Bisection on the node count until the bracket ends have node counts `t` and `t + 1` and root
    /// values of the right signs, then Brent's method on [`Mismatch::root_value`] with at most
    /// `max_iter` iterations. If they are not enough, bisection finishes from the bracket reached.
    /// Fewer evaluations than [`Self::Bisection`] for the same tolerance.
    Brent {
        /// The iteration limit of Brent's method.
        max_iter: u32,
    },
    /// Bisection on the node count alone. Needs no root values, so it also works where they are
    /// unreliable.
    Bisection,
}

impl Default for SearchMethod {
    /// Returns Brent's method with at most 30 iterations.
    fn default() -> Self {
        Self::Brent { max_iter: 30 }
    }
}

/// A restriction of the node counts searched for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRange {
    /// The states with node counts from `.0` to `.1`, inclusive.
    Between(u64, u64),
    /// The given number of states with the fewest nodes.
    Lowest(u64),
    /// The given number of states with the most nodes.
    Highest(u64),
}

impl NodeRange {
    /// Returns the node counts of `nodes` that this restriction keeps.
    fn restrict(self, nodes: Range<u64>) -> Range<u64> {
        let Range { start, end } = nodes;
        let (start, end) = match self {
            NodeRange::Between(min, max) => (start.max(min), end.min(max.saturating_add(1))),
            NodeRange::Lowest(count) => (start, end.min(start.saturating_add(count))),
            NodeRange::Highest(count) => (start.max(end.saturating_sub(count)), end),
        };

        start..end.max(start)
    }
}

/// The order in which the states are located.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StateOrder {
    /// By increasing node count.
    #[default]
    Ascending,
    /// By decreasing node count.
    Descending,
}

/// A bound state located by [`BoundSearch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundState {
    /// The node count of the state.
    pub nodes: u64,
    /// The search parameter at which the state lies.
    pub parameter: f64,
}

/// The settings of a bound-state search over a range of the search parameter.
///
/// The node count is assumed to change monotonically between the range ends, so that the points
/// with fewer nodes than a state all lie on one side of it.
///
/// # Examples
///
/// ```
/// # use single_chan::bound::{BoundSearch, Mismatch, NodeRange};
/// // A model problem with its states at the integers `p = 0, 1, 2, ...`.
/// struct Model(f64);
///
/// impl Mismatch for Model {
///     fn nodes(&self) -> u64 {
///         self.0.ceil() as u64
///     }
///
///     fn root_value(&self, target: u64) -> Option<f64> {
///         (self.0.round() as u64 == target).then(|| target as f64 - self.0)
///     }
/// }
///
/// let search = BoundSearch::new([0.5, 3.7], 1e-8)?.with_node_range(NodeRange::Lowest(2));
/// let states: Vec<_> = search.find(Model).collect::<Result<_, _>>()?;
///
/// assert_eq!(states.len(), 2);
/// assert_eq!(states[0].nodes, 1);
/// assert!((states[0].parameter - 1.0).abs() < 1e-8);
/// # Ok::<(), single_chan::bound::BoundSearchError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundSearch {
    range: [f64; 2],
    tolerance: f64,
    method: SearchMethod,
    node_range: Option<NodeRange>,
    order: StateOrder,
}

impl BoundSearch {
    /// Creates a search for the states between the parameters `range[0]` and `range[1]`, located
    /// to within `tolerance` in the parameter.
    ///
    /// The search uses [`SearchMethod::default`], keeps all states and locates them in
    /// [`StateOrder::Ascending`].
    ///
    /// # Errors
    ///
    /// Returns [`BoundSearchError::InvalidRange`] if an end of `range` is not finite, and
    /// [`BoundSearchError::InvalidTolerance`] if `tolerance` is not finite and positive.
    pub fn new(range: [f64; 2], tolerance: f64) -> Result<Self, BoundSearchError> {
        if !range.iter().all(|p| p.is_finite()) {
            return Err(BoundSearchError::InvalidRange(range));
        }
        if !(tolerance.is_finite() && tolerance > 0.) {
            return Err(BoundSearchError::InvalidTolerance(tolerance));
        }

        Ok(Self {
            range,
            tolerance,
            method: SearchMethod::default(),
            node_range: None,
            order: StateOrder::default(),
        })
    }

    /// Returns the search with the given method.
    pub fn with_method(mut self, method: SearchMethod) -> Self {
        self.method = method;
        self
    }

    /// Returns the search restricted to the given node counts.
    pub fn with_node_range(mut self, node_range: NodeRange) -> Self {
        self.node_range = Some(node_range);
        self
    }

    /// Returns the search locating the states in the given order.
    pub fn with_order(mut self, order: StateOrder) -> Self {
        self.order = order;
        self
    }

    /// Returns an iterator that locates the states one by one, with `mismatch(p)` giving the
    /// matching result at the parameter `p`.
    ///
    /// The range ends are evaluated here. If their node counts are `a <= b`, the states searched
    /// for are those with `a` to `b - 1` nodes that the node range keeps. Each step of the iterator
    /// locates one of them, and the points it evaluates also narrow the brackets of the states
    /// still to come.
    pub fn find<M, F>(&self, mut mismatch: F) -> BoundStates<M, F>
    where
        M: Mismatch,
        F: FnMut(f64) -> M,
    {
        let start = Point::evaluate(self.range[0], &mut mismatch);
        let end = Point::evaluate(self.range[1], &mut mismatch);
        let (fewer, more) = if start.nodes() <= end.nodes() {
            (start, end)
        } else {
            (end, start)
        };

        let mut targets = fewer.nodes()..more.nodes();
        if let Some(node_range) = self.node_range {
            targets = node_range.restrict(targets);
        }

        BoundStates {
            brackets: Brackets::new(targets.clone(), fewer, more),
            targets,
            mismatch,
            tolerance: self.tolerance,
            method: self.method,
            order: self.order,
        }
    }
}

/// An iterator over the bound states of a [`BoundSearch`], created by [`BoundSearch::find`].
#[must_use = "iterators are lazy and do nothing unless consumed"]
pub struct BoundStates<M, F> {
    mismatch: F,
    brackets: Brackets<M>,
    targets: Range<u64>,
    tolerance: f64,
    method: SearchMethod,
    order: StateOrder,
}

impl<M: Mismatch, F: FnMut(f64) -> M> Iterator for BoundStates<M, F> {
    type Item = Result<BoundState, BoundSearchError>;

    fn next(&mut self) -> Option<Self::Item> {
        let target = match self.order {
            StateOrder::Ascending => self.targets.next(),
            StateOrder::Descending => self.targets.next_back(),
        }?;

        let parameter = match self.method {
            SearchMethod::Brent { max_iter } => self.brent(target, max_iter),
            SearchMethod::Bisection => Ok(self.bisect_to_tolerance(target)),
        };

        Some(parameter.map(|parameter| BoundState {
            nodes: target,
            parameter,
        }))
    }
}

/// The outcome of [`BoundStates::bisect`].
enum Bisected<T> {
    /// The bracket ends satisfied the stop condition, with its output.
    Ready(T),
    /// The bracket became narrower than the tolerance first; holds its midpoint.
    Narrow(f64),
}

impl<M: Mismatch, F: FnMut(f64) -> M> BoundStates<M, F> {
    /// Bisects the bracket of the state with `target` nodes until `ready` returns `Some` for its
    /// ends or it is narrower than the tolerance.
    fn bisect<T>(&mut self, target: u64, ready: impl Fn(&Point<M>, &Point<M>) -> Option<T>) -> Bisected<T> {
        loop {
            let (lower, upper) = self.brackets.bracket(target);
            if let Some(output) = ready(lower, upper) {
                return Bisected::Ready(output);
            }

            let p_mid = (upper.parameter + lower.parameter) / 2.;
            if (upper.parameter - lower.parameter).abs() <= self.tolerance {
                return Bisected::Narrow(p_mid);
            }

            let point = Point::evaluate(p_mid, &mut self.mismatch);
            self.brackets.insert(point);
        }
    }

    /// Locates the state with `target` nodes by bisection on the node count alone.
    fn bisect_to_tolerance(&mut self, target: u64) -> f64 {
        let Bisected::Narrow(parameter) = self.bisect(target, |_, _| None::<Infallible>);

        parameter
    }

    /// Locates the state with `target` nodes with [`SearchMethod::Brent`].
    fn brent(&mut self, target: u64, max_iter: u32) -> Result<f64, BoundSearchError> {
        let ends = self.bisect(target, |lower, upper| {
            if lower.nodes() != target || upper.nodes() != target + 1 {
                return None;
            }
            let lower_value = lower.mismatch.root_value(target).filter(|&v| v > 0.)?;
            let upper_value = upper.mismatch.root_value(target).filter(|&v| v < 0.)?;

            Some(([lower.parameter, lower_value], [upper.parameter, upper_value]))
        });
        let (lower, upper) = match ends {
            Bisected::Ready(ends) => ends,
            Bisected::Narrow(parameter) => return Ok(parameter),
        };

        let mut lost = false;
        let (mismatch, brackets) = (&mut self.mismatch, &mut self.brackets);
        let root = brent_root_method(
            lower,
            upper,
            |p| {
                let point = Point::evaluate(p, mismatch);
                let value = point.mismatch.root_value(target);
                brackets.insert(point);

                value.unwrap_or_else(|| {
                    // A zero value makes Brent's method stop at its next iteration without
                    // evaluating again; the result is discarded below.
                    lost = true;
                    0.
                })
            },
            self.tolerance,
            max_iter,
        );

        if lost {
            return Err(BoundSearchError::LostBracket { nodes: target });
        }
        match root {
            // the points of Brent's method have narrowed the bracket
            Err(RootError::NoConvergence) => Ok(self.bisect_to_tolerance(target)),
            root => root.map_err(|error| BoundSearchError::Root { nodes: target, error }),
        }
    }
}

/// An evaluated point of the search.
struct Point<M> {
    parameter: f64,
    mismatch: M,
}

impl<M: Mismatch> Point<M> {
    fn evaluate(parameter: f64, mismatch: &mut impl FnMut(f64) -> M) -> Self {
        Self {
            parameter,
            mismatch: mismatch(parameter),
        }
    }

    fn nodes(&self) -> u64 {
        self.mismatch.nodes()
    }
}

/// The evaluated points closest to each target state, on both of its sides.
///
/// For the `i`-th target, with `first + i` nodes, `lower[i]` indexes the point with `first + i`
/// nodes closest to the state and `upper[i]` the point with `first + i + 1` nodes closest to it;
/// either is `None` until such a point has been evaluated. `lower[0]` also takes points with fewer
/// nodes and `upper[last]` points with more, so they start with the range ends and every target
/// has a bracket. "Closest" relies on the monotonic node count: of the points with at most `t`
/// nodes, the one farthest towards more nodes is closest to state `t`, and of those with more than
/// `t` nodes the one farthest towards fewer nodes.
struct Brackets<M> {
    points: Vec<Point<M>>,
    first: u64,
    /// Whether the node count grows with the parameter.
    increasing: bool,
    lower: Vec<Option<usize>>,
    upper: Vec<Option<usize>>,
}

impl<M: Mismatch> Brackets<M> {
    /// Creates the brackets of the `targets`, from the range end with fewer nodes and the one with
    /// more.
    fn new(targets: Range<u64>, fewer: Point<M>, more: Point<M>) -> Self {
        let count = (targets.end - targets.start) as usize;
        let mut brackets = Self {
            increasing: more.parameter > fewer.parameter,
            points: Vec::new(),
            first: targets.start,
            lower: iter::repeat_n(None, count).collect(),
            upper: iter::repeat_n(None, count).collect(),
        };

        if count > 0 {
            brackets.insert(fewer);
            brackets.insert(more);
        }

        brackets
    }

    /// Returns the bracket ends of the state with `target` nodes: the closest evaluated points
    /// with at most `target` nodes and with more.
    fn bracket(&self, target: u64) -> (&Point<M>, &Point<M>) {
        let i = (target - self.first) as usize;
        let lower = self.lower[..=i].iter().rev().find_map(|&p| p);
        let upper = self.upper[i..].iter().find_map(|&p| p);

        let lower = lower.expect("lower[0] holds a range end");
        let upper = upper.expect("upper[last] holds a range end");

        (&self.points[lower], &self.points[upper])
    }

    /// Adds `point`, replacing the bracket ends it is closer than.
    ///
    /// The range end with fewer nodes is the first point inserted with at most `first` nodes, and
    /// the end with more nodes the first with at least `first + count` nodes, so they fill
    /// `lower[0]` and `upper[last]`.
    fn insert(&mut self, point: Point<M>) {
        let count = self.lower.len();
        // 0 for at most `first` nodes, `count` for at least `first + count`
        let i = point.nodes().saturating_sub(self.first).min(count as u64) as usize;
        let (parameter, increasing, points) = (point.parameter, self.increasing, &self.points);
        // whether `point` lies farther towards more nodes than the point at `slot`
        let ahead = |slot: usize| (parameter > points[slot].parameter) == increasing;
        let replace_lower = i < count && self.lower[i].is_none_or(ahead);
        let replace_upper = i > 0 && self.upper[i - 1].is_none_or(|slot| !ahead(slot));

        let index = self.points.len();
        self.points.push(point);
        if replace_lower {
            self.lower[i] = Some(index);
        }
        if replace_upper {
            self.upper[i - 1] = Some(index);
        }
    }
}

/// An error of [`BoundSearch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BoundSearchError {
    /// An end of the parameter range is not finite.
    InvalidRange([f64; 2]),
    /// The tolerance is not finite and positive.
    InvalidTolerance(f64),
    /// Brent's method failed for the state with `nodes` nodes.
    Root {
        /// The node count of the state.
        nodes: u64,
        /// The failure of Brent's method.
        error: RootError,
    },
    /// A point evaluated by Brent's method for the state with `nodes` nodes gave no root value,
    /// because the node count of the propagated solutions changed inside the bracket.
    LostBracket {
        /// The node count of the state.
        nodes: u64,
    },
}

impl Display for BoundSearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BoundSearchError::InvalidRange(range) => write!(f, "bound search range {range:?} is not finite"),
            BoundSearchError::InvalidTolerance(tolerance) => {
                write!(f, "bound search tolerance {tolerance} is not finite and positive")
            }
            BoundSearchError::Root { nodes, error } => {
                write!(f, "Brent's method failed for the bound state with {nodes} nodes: {error}")
            }
            BoundSearchError::LostBracket { nodes } => write!(
                f,
                "lost the bracket of the bound state with {nodes} nodes: a point inside it gave no root value"
            ),
        }
    }
}

impl Error for BoundSearchError {}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::f64::consts::PI;

    use super::*;

    const TOLERANCE: f64 = 1e-10;

    /// A model problem whose state with `n` nodes lies at `phase = n`, with the single-channel
    /// mismatch `-tan(pi phase)`: the propagated solutions gain a node at each of its poles
    /// `phase = n + 1/2`, and the matching adds one node where the mismatch is negative.
    struct Model {
        phase: f64,
        has_root: bool,
    }

    impl Model {
        fn new(phase: f64) -> Self {
            Self { phase, has_root: true }
        }

        fn value(&self) -> f64 {
            -(PI * self.phase).tan()
        }

        fn propagated_nodes(&self) -> u64 {
            (self.phase + 0.5).floor() as u64
        }
    }

    impl Mismatch for Model {
        fn nodes(&self) -> u64 {
            self.propagated_nodes() + u64::from(self.value() < 0.)
        }

        fn root_value(&self, target: u64) -> Option<f64> {
            (self.has_root && self.propagated_nodes() == target).then(|| self.value())
        }
    }

    fn states(search: BoundSearch, phase: impl Fn(f64) -> f64) -> Vec<BoundState> {
        search.find(|p| Model::new(phase(p))).collect::<Result<_, _>>().unwrap()
    }

    fn nodes(states: &[BoundState]) -> Vec<u64> {
        states.iter().map(|s| s.nodes).collect()
    }

    /// Checks that `states` has the node counts `expected` and parameters within `error` of
    /// `parameter(nodes)`.
    fn check(states: &[BoundState], expected: &[u64], parameter: impl Fn(u64) -> f64, error: f64) {
        assert_eq!(nodes(states), expected);
        for state in states {
            let reference = parameter(state.nodes);
            assert!(
                (state.parameter - reference).abs() <= error,
                "nodes = {}, parameter = {}, reference = {reference}",
                state.nodes,
                state.parameter
            );
        }
    }

    #[test]
    fn test_find_brent() {
        let search = BoundSearch::new([0.5, 2.3], TOLERANCE).unwrap();
        let states = states(search, |p| p * p);

        check(&states, &[1, 2, 3, 4, 5], |n| (n as f64).sqrt(), TOLERANCE);
    }

    /// Checks the bisection bound: the state lies in a bracket at most `TOLERANCE` wide, whose
    /// midpoint is returned.
    #[test]
    fn test_find_bisection() {
        let search = BoundSearch::new([0.5, 2.3], TOLERANCE)
            .unwrap()
            .with_method(SearchMethod::Bisection);
        let states = states(search, |p| p * p);

        check(&states, &[1, 2, 3, 4, 5], |n| (n as f64).sqrt(), TOLERANCE / 2.);
    }

    /// The node count falls with the parameter, and the range is given from the end with more
    /// nodes.
    #[test]
    fn test_find_decreasing() {
        let phase = |p| 6. - p;
        let parameter = |n| 6. - n as f64;
        let search = BoundSearch::new([0.7, 5.6], TOLERANCE).unwrap();

        check(&states(search, phase), &[1, 2, 3, 4, 5], parameter, TOLERANCE);

        let descending = search.with_order(StateOrder::Descending);
        check(&states(descending, phase), &[5, 4, 3, 2, 1], parameter, TOLERANCE);

        let bisection = search.with_method(SearchMethod::Bisection);
        check(&states(bisection, phase), &[1, 2, 3, 4, 5], parameter, TOLERANCE / 2.);
    }

    /// The range holds the states with 1 to 5 nodes.
    ///
    /// Regression: a `Between` range above all states made the old search in `cc_calculations`
    /// subtract the node counts with underflow and panic.
    #[test]
    fn test_node_range() {
        let search = BoundSearch::new([0.5, 2.3], TOLERANCE).unwrap();
        let found = |node_range| nodes(&states(search.with_node_range(node_range), |p| p * p));

        assert_eq!(found(NodeRange::Between(2, 3)), [2, 3]);
        assert_eq!(found(NodeRange::Between(0, 1)), [1]);
        assert_eq!(found(NodeRange::Between(4, 9)), [4, 5]);
        assert_eq!(found(NodeRange::Between(7, 9)), [] as [u64; 0]);
        assert_eq!(found(NodeRange::Between(3, 2)), [] as [u64; 0]);
        assert_eq!(found(NodeRange::Lowest(2)), [1, 2]);
        assert_eq!(found(NodeRange::Lowest(0)), [] as [u64; 0]);
        assert_eq!(found(NodeRange::Highest(2)), [4, 5]);
        assert_eq!(found(NodeRange::Highest(10)), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn test_find_no_states() {
        let evaluations = Cell::new(0);
        let search = BoundSearch::new([1.2, 1.4], TOLERANCE).unwrap();
        let states: Vec<_> = search
            .find(|p| {
                evaluations.set(evaluations.get() + 1);
                Model::new(p)
            })
            .collect();

        assert!(states.is_empty());
        assert_eq!(evaluations.get(), 2);
    }

    /// The range ends bracket the state with 1 node directly, so Brent's method starts after
    /// them; from its first evaluation on, the points give no root value.
    ///
    /// Regression: the old search in `cc_calculations` indexed the matching eigenvalues without a
    /// check there and panicked.
    #[test]
    fn test_find_lost_bracket() {
        let evaluations = Cell::new(0);
        let search = BoundSearch::new([0.6, 1.4], TOLERANCE).unwrap();
        let states: Vec<_> = search
            .find(|p| {
                evaluations.set(evaluations.get() + 1);
                Model {
                    phase: p,
                    has_root: evaluations.get() <= 2,
                }
            })
            .collect();

        assert_eq!(states, [Err(BoundSearchError::LostBracket { nodes: 1 })]);
        assert_eq!(evaluations.get(), 3);
    }

    /// Brent's method runs out of iterations, and bisection finishes from the bracket it reached.
    #[test]
    fn test_find_brent_iteration_limit() {
        for max_iter in [0, 1, 3] {
            let search = BoundSearch::new([0.5, 2.3], TOLERANCE)
                .unwrap()
                .with_method(SearchMethod::Brent { max_iter });
            let states = states(search, |p| p * p);

            check(&states, &[1, 2, 3, 4, 5], |n| (n as f64).sqrt(), TOLERANCE);
        }
    }

    #[test]
    fn test_new_errors() {
        for range in [[f64::NAN, 1.], [0., f64::INFINITY]] {
            let error = BoundSearch::new(range, TOLERANCE).unwrap_err();
            assert!(matches!(error, BoundSearchError::InvalidRange(_)), "range = {range:?}");
        }
        for tolerance in [0., -1e-3, f64::NAN, f64::INFINITY] {
            let error = BoundSearch::new([0., 1.], tolerance).unwrap_err();
            assert!(
                matches!(error, BoundSearchError::InvalidTolerance(_)),
                "tolerance = {tolerance}"
            );
        }
    }
}
