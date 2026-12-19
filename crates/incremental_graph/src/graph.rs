use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicU64,
    Ordering,
};

type AnyValue = Arc<dyn Any + Send + Sync>;
type ComputeFn = Box<dyn Fn(&mut Cx<'_>) -> AnyValue + Send + Sync>;
type EqFn = fn(&dyn Any, &dyn Any) -> bool;
type Revision = u64;

/// Identifies the builder a handle was created by, so handles of another graph are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GraphId(u64);

impl GraphId {
    fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);

        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A handle to a node of a [`Graph`] whose value has type `T`.
///
/// Handles are created by a [`GraphBuilder`] and are valid for the [`Graph`] it builds and all
/// clones of that graph.
pub struct Node<T> {
    index: usize,
    graph: GraphId,
    phantom: PhantomData<fn() -> T>,
}

impl<T> Clone for Node<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Node<T> {}

impl<T> fmt::Debug for Node<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Node").field(&self.index).finish()
    }
}

/// A handle to an input node of a [`Graph`], a node whose value is set from outside.
///
/// An input is read like any other node: it converts into a [`Node`] with [`From`].
pub struct Input<T>(Node<T>);

impl<T> Clone for Input<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Input<T> {}

impl<T> fmt::Debug for Input<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Input").field(&self.0.index).finish()
    }
}

impl<T> From<Input<T>> for Node<T> {
    fn from(input: Input<T>) -> Self {
        input.0
    }
}

struct NodeDef {
    /// `None` for inputs.
    compute: Option<ComputeFn>,
    /// `None` for nodes that always propagate a recomputation.
    eq: Option<EqFn>,
}

fn eq_as<T: PartialEq + 'static>(a: &dyn Any, b: &dyn Any) -> bool {
    match (a.downcast_ref::<T>(), b.downcast_ref::<T>()) {
        (Some(a), Some(b)) => a == b,
        _ => unreachable!("node value of a different type than its handle"),
    }
}

#[derive(Clone)]
struct Slot {
    /// `None` only for a derived node that has never been computed.
    value: Option<AnyValue>,
    /// Revision at which `value` last changed.
    changed_at: Revision,
    /// Revision at which `value` was last confirmed up to date (derived nodes only).
    verified_at: Revision,
    /// Nodes read by the last computation (derived nodes only).
    deps: Arc<[usize]>,
}

/// A builder of a [`Graph`]: creates its input and derived nodes.
///
/// A derived node is given as a closure that reads other nodes through [`Cx::get`]. A closure
/// can only capture handles of nodes created before it, so the graph is acyclic by construction.
pub struct GraphBuilder {
    id: GraphId,
    defs: Vec<NodeDef>,
    values: Vec<Option<AnyValue>>,
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self {
            id: GraphId::next(),
            defs: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl GraphBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an input node with the initial value `init`.
    pub fn input<T: PartialEq + Send + Sync + 'static>(&mut self, init: T) -> Input<T> {
        Input(self.push(None, Some(eq_as::<T>), Some(Arc::new(init))))
    }

    /// Adds a derived node computed by `compute`.
    ///
    /// When a recomputation gives a value equal to the previous one, the node keeps its previous
    /// value and counts as unchanged, so nodes that read it are not recomputed.
    pub fn derived<T: PartialEq + Send + Sync + 'static>(
        &mut self,
        compute: impl Fn(&mut Cx<'_>) -> T + Send + Sync + 'static,
    ) -> Node<T> {
        self.push(Some(Box::new(move |cx| Arc::new(compute(cx)))), Some(eq_as::<T>), None)
    }

    /// Adds a derived node computed by `compute` whose values are not compared.
    ///
    /// Every recomputation counts as a change, so nodes that read it are recomputed as well. For
    /// values without [`PartialEq`] or with an expensive comparison.
    pub fn derived_no_eq<T: Send + Sync + 'static>(
        &mut self,
        compute: impl Fn(&mut Cx<'_>) -> T + Send + Sync + 'static,
    ) -> Node<T> {
        self.push(Some(Box::new(move |cx| Arc::new(compute(cx)))), None, None)
    }

    /// Returns the graph with the nodes added so far; no node is computed yet.
    pub fn build(self) -> Graph {
        let slots = self
            .values
            .into_iter()
            .map(|value| Slot {
                value,
                changed_at: 1,
                verified_at: 0,
                deps: Arc::new([]),
            })
            .collect();

        Graph {
            id: self.id,
            defs: self.defs.into(),
            slots,
            revision: 1,
        }
    }

    fn push<T>(&mut self, compute: Option<ComputeFn>, eq: Option<EqFn>, value: Option<AnyValue>) -> Node<T> {
        self.defs.push(NodeDef { compute, eq });
        self.values.push(value);

        Node {
            index: self.defs.len() - 1,
            graph: self.id,
            phantom: PhantomData,
        }
    }
}

/// A graph of input and derived nodes that computes derived values on demand and recomputes
/// only those whose inputs changed.
///
/// Every change of an input value starts a new revision. [`Graph::get`] brings the requested node
/// up to date: it checks the nodes its last computation read (recursively), and recomputes it
/// only if one of them changed after the node was last verified. Reads are recorded during each
/// computation, so the dependencies of a node are exactly what it read, including reads that
/// depend on other values.
///
/// Cloning is cheap (values are shared behind [`Arc`]) and gives an independent graph that keeps
/// all values computed so far; changes to one clone don't affect the other.
#[derive(Clone)]
pub struct Graph {
    id: GraphId,
    defs: Arc<[NodeDef]>,
    slots: Vec<Slot>,
    revision: Revision,
}

impl fmt::Debug for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.slots.len())
            .field("revision", &self.revision)
            .finish()
    }
}

impl Graph {
    /// Returns the current value of `node`, computing it and the nodes it reads if needed.
    ///
    /// # Panics
    ///
    /// Panics if `node` belongs to another graph, or if a node computation panics.
    pub fn get<T: Send + Sync + 'static>(&mut self, node: impl Into<Node<T>>) -> Arc<T> {
        let node = node.into();
        self.check(node.graph);
        self.ensure(node.index);

        let value = self.slots[node.index].value.clone().expect("node computed by ensure");
        value
            .downcast()
            .unwrap_or_else(|_| unreachable!("node value of a different type than its handle"))
    }

    /// Sets the value of `input`; a value equal to the current one changes nothing.
    ///
    /// # Panics
    ///
    /// Panics if `input` belongs to another graph.
    pub fn set<T: PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, value: T) {
        let node = input.0;
        self.check(node.graph);

        let slot = &mut self.slots[node.index];
        let current = slot.value.as_deref().expect("inputs always have a value");
        if eq_as::<T>(current, &value) {
            return;
        }

        self.revision += 1;
        slot.value = Some(Arc::new(value));
        slot.changed_at = self.revision;
    }

    /// Modifies the value of `input` in place with `f`; see [`Graph::set`].
    ///
    /// # Panics
    ///
    /// Panics if `input` belongs to another graph.
    pub fn update<T: Clone + PartialEq + Send + Sync + 'static>(&mut self, input: Input<T>, f: impl FnOnce(&mut T)) {
        let mut value = T::clone(&self.get(input));
        f(&mut value);

        self.set(input, value);
    }

    fn check(&self, graph: GraphId) {
        assert_eq!(graph, self.id, "handle of another graph");
    }

    /// Brings node `index` up to date and returns the revision at which its value last changed.
    fn ensure(&mut self, index: usize) -> Revision {
        if self.defs[index].compute.is_none() {
            return self.slots[index].changed_at;
        }

        let slot = &self.slots[index];
        if slot.verified_at == self.revision {
            return slot.changed_at;
        }

        if slot.value.is_some() {
            let verified_at = slot.verified_at;
            let deps = Arc::clone(&slot.deps);

            // `any` stops at the first changed dependency: the recomputation reads its
            // dependencies afresh, and the remaining ones may no longer be read at all.
            if !deps.iter().any(|&dep| self.ensure(dep) > verified_at) {
                let slot = &mut self.slots[index];
                slot.verified_at = self.revision;

                return slot.changed_at;
            }
        }

        self.recompute(index)
    }

    fn recompute(&mut self, index: usize) -> Revision {
        let defs = Arc::clone(&self.defs);
        let def = &defs[index];
        let compute = def.compute.as_ref().expect("only derived nodes are recomputed");

        let mut cx = Cx {
            graph: self,
            node: index,
            deps: Vec::new(),
        };
        let value = compute(&mut cx);
        let deps = cx.deps;

        let revision = self.revision;
        let slot = &mut self.slots[index];
        let unchanged = match (&slot.value, def.eq) {
            (Some(old), Some(eq)) => eq(old.as_ref(), value.as_ref()),
            _ => false,
        };
        if !unchanged {
            slot.value = Some(value);
            slot.changed_at = revision;
        }
        slot.deps = deps.into();
        slot.verified_at = revision;

        slot.changed_at
    }
}

/// The context of a derived node's computation: reads other nodes and records the reads as
/// dependencies of the node.
pub struct Cx<'g> {
    graph: &'g mut Graph,
    node: usize,
    deps: Vec<usize>,
}

impl Cx<'_> {
    /// Returns the current value of `node` and records it as a dependency.
    ///
    /// # Panics
    ///
    /// Panics if `node` belongs to another graph or was not created before the node being
    /// computed.
    pub fn get<T: Send + Sync + 'static>(&mut self, node: impl Into<Node<T>>) -> Arc<T> {
        let node = node.into();
        assert!(
            node.index < self.node,
            "node {} read by node {}, which was created before it",
            node.index,
            self.node
        );

        if !self.deps.contains(&node.index) {
            self.deps.push(node.index);
        }

        self.graph.get(node)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    /// Returns a shared counter and a function that increments it.
    fn counter() -> (Arc<AtomicUsize>, impl Fn() + Send + Sync + 'static) {
        let count = Arc::new(AtomicUsize::new(0));
        let increment = {
            let count = Arc::clone(&count);
            move || {
                count.fetch_add(1, Ordering::Relaxed);
            }
        };

        (count, increment)
    }

    fn count(counter: &AtomicUsize) -> usize {
        counter.load(Ordering::Relaxed)
    }

    #[test]
    fn test_lazy_and_cached() {
        let (computed, increment) = counter();
        let mut b = GraphBuilder::new();
        let a = b.input(2);
        let double = b.derived(move |cx| {
            increment();
            2 * *cx.get(a)
        });
        let mut g = b.build();

        assert_eq!(count(&computed), 0);
        assert_eq!(*g.get(double), 4);
        assert_eq!(*g.get(double), 4);
        assert_eq!(count(&computed), 1);
    }

    #[test]
    fn test_recomputes_only_dependents() {
        let (computed_x, increment_x) = counter();
        let (computed_y, increment_y) = counter();
        let mut b = GraphBuilder::new();
        let a = b.input(1);
        let c = b.input(10);
        let x = b.derived(move |cx| {
            increment_x();
            *cx.get(a) + 1
        });
        let y = b.derived(move |cx| {
            increment_y();
            *cx.get(c) + 1
        });
        let mut g = b.build();
        g.get(x);
        g.get(y);

        g.set(a, 5);
        assert_eq!(*g.get(x), 6);
        assert_eq!(*g.get(y), 11);
        assert_eq!((count(&computed_x), count(&computed_y)), (2, 1));

        // an equal value starts no new revision
        g.set(a, 5);
        g.get(x);
        assert_eq!(count(&computed_x), 2);
    }

    #[test]
    fn test_early_cutoff() {
        let (computed_eq, increment_eq) = counter();
        let (computed_no_eq, increment_no_eq) = counter();
        let mut b = GraphBuilder::new();
        let a = b.input(2);
        let parity = b.derived(move |cx| *cx.get(a) % 2);
        let parity_no_eq = b.derived_no_eq(move |cx| *cx.get(a) % 2);
        let after_eq = b.derived(move |cx| {
            increment_eq();
            *cx.get(parity) + 1
        });
        let after_no_eq = b.derived(move |cx| {
            increment_no_eq();
            *cx.get(parity_no_eq) + 1
        });
        let mut g = b.build();
        g.get(after_eq);
        g.get(after_no_eq);

        g.set(a, 4);
        assert_eq!(*g.get(after_eq), 1);
        assert_eq!(*g.get(after_no_eq), 1);
        assert_eq!((count(&computed_eq), count(&computed_no_eq)), (1, 2));

        // a changed value still propagates through the comparing node
        g.set(a, 5);
        assert_eq!(*g.get(after_eq), 2);
        assert_eq!(count(&computed_eq), 2);
    }

    #[test]
    fn test_unchanged_value_is_kept() {
        let mut b = GraphBuilder::new();
        let a = b.input(2);
        let parity = b.derived(move |cx| *cx.get(a) % 2);
        let mut g = b.build();

        let first = g.get(parity);
        g.set(a, 4);
        assert!(Arc::ptr_eq(&first, &g.get(parity)));
    }

    #[test]
    fn test_conditional_dependencies() {
        let (computed, increment) = counter();
        let mut b = GraphBuilder::new();
        let flag = b.input(true);
        let a = b.input(1);
        let c = b.input(2);
        let pick = b.derived(move |cx| {
            increment();
            if *cx.get(flag) { *cx.get(a) } else { *cx.get(c) }
        });
        let mut g = b.build();
        assert_eq!(*g.get(pick), 1);

        // `c` was not read, so changing it does not recompute `pick`
        g.set(c, 3);
        assert_eq!(*g.get(pick), 1);
        assert_eq!(count(&computed), 1);

        g.set(flag, false);
        assert_eq!(*g.get(pick), 3);
        g.set(a, 7);
        assert_eq!(*g.get(pick), 3);
        assert_eq!(count(&computed), 2);
    }

    #[test]
    fn test_transitive_change() {
        let mut b = GraphBuilder::new();
        let a = b.input(1);
        let x = b.derived(move |cx| *cx.get(a) * 10);
        let y = b.derived(move |cx| *cx.get(x) + 1);
        let z = b.derived(move |cx| *cx.get(y) * 2);
        let mut g = b.build();
        assert_eq!(*g.get(z), 22);

        g.set(a, 2);
        assert_eq!(*g.get(z), 42);
    }

    #[test]
    fn test_independent_clones() {
        let (computed, increment) = counter();
        let mut b = GraphBuilder::new();
        let a = b.input(1);
        let c = b.input(100);
        let x = b.derived(move |cx| {
            increment();
            *cx.get(a) + *cx.get(c)
        });
        let mut g = b.build();
        g.get(x);

        let mut clone = g.clone();
        assert_eq!(*clone.get(x), 101);
        assert_eq!(count(&computed), 1);

        g.set(a, 2);
        clone.set(a, 3);
        assert_eq!(*g.get(x), 102);
        assert_eq!(*clone.get(x), 103);
        assert_eq!(count(&computed), 3);
    }

    #[test]
    fn test_update() {
        let mut b = GraphBuilder::new();
        let v = b.input(vec![1, 2]);
        let sum = b.derived(move |cx| cx.get(v).iter().sum::<i32>());
        let mut g = b.build();

        g.update(v, |v| v.push(3));
        assert_eq!(*g.get(sum), 6);
    }

    #[test]
    #[should_panic(expected = "handle of another graph")]
    fn test_handle_of_another_graph() {
        let mut b = GraphBuilder::new();
        let a = b.input(1);
        let _g = b.build();

        let mut other = GraphBuilder::new();
        other.input(1);
        other.build().get(a);
    }
}
