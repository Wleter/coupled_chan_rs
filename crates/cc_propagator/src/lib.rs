pub mod propagator_watcher;
pub mod step_strategy;

#[cfg(feature = "multi_channel")]
pub mod multi_channel;
#[cfg(feature = "single_channel")]
pub mod single_channel;

pub trait Repr {}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ratio<T>(pub T);
impl<T> Repr for Ratio<T> {}

#[derive(Clone, Copy, Debug, Default)]
pub struct LogDeriv<T>(pub T);
impl<T> Repr for LogDeriv<T> {}

#[derive(Clone, Copy, Debug)]
pub enum Direction {
    Inwards,
    Outwards,
}

#[derive(Clone, Debug)]
pub struct Boundary<T> {
    pub r_start: f64,
    pub direction: Direction,
    pub value: T,
    pub derivative: T,
}

#[derive(Clone, Debug)]
pub struct Solution<R> {
    pub r: f64,
    pub dr: f64,
    pub sol: R,
}

pub trait Propagator<R: Repr> {
    fn step(&mut self) -> &Solution<R>;
    fn propagate_to(&mut self, r: f64) -> &Solution<R>;
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nodes(pub u64);

pub trait WithNodeCount {
    fn nodes(&self) -> Nodes;
}

pub trait WithConnectionWatcher<'a, T> {
    fn insert_watcher(&mut self, storage: &'a mut dyn ConnectionWatcher<T>);
}

pub trait ConnectionWatcher<T> {
    /// Called after each step from `r_{n-1}` to `r = r_n` with the connection `C_n` satisfying
    /// `psi(r_{n-1}) = C_n psi(r_n)`.
    fn connection_at(&mut self, r: f64, connection: &T);
}

pub struct WaveStorage<T> {
    /// Radii `r_n` at the end of each step.
    pub rs: Vec<f64>,
    /// Connections `C_n` with `psi(r_{n-1}) = C_n psi(r_n)`, where `r_n = rs[n]`.
    pub connections: Vec<T>,
}

impl<T> Default for WaveStorage<T> {
    fn default() -> Self {
        Self {
            rs: vec![],
            connections: vec![],
        }
    }
}

impl<T: Clone> ConnectionWatcher<T> for WaveStorage<T> {
    fn connection_at(&mut self, r: f64, connection: &T) {
        self.rs.push(r);
        self.connections.push(connection.clone());
    }
}

#[cfg(test)]
pub(crate) mod test_utils {
    use crate::{
        Propagator,
        Repr,
        Solution,
        WaveStorage,
        WithConnectionWatcher,
    };

    /// Propagates to `r` while recording the connections in `storage`.
    pub fn propagate_recorded<'a, R, T, P>(mut propagator: P, storage: &'a mut WaveStorage<T>, r: f64) -> Solution<R>
    where
        R: Repr + Clone,
        T: Clone + 'a,
        P: Propagator<R> + WithConnectionWatcher<'a, T>,
    {
        propagator.insert_watcher(storage);
        propagator.propagate_to(r).clone()
    }
}
