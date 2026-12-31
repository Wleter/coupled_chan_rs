pub mod composite;
pub mod diagonal;
pub mod masked;
pub mod pair;

use std::iter::Sum;
use std::ops::{
    Add,
    AddAssign,
};
use std::sync::Arc;

use cc_matrix_utils::faer::diagonalize;
use cc_propagator::multi_channel::{
    Matrix,
    WMatrix,
};
use faer::{
    Mat,
    unzip,
    zip,
};
use single_chan::interaction::AsymptoteDep;

use crate::asymptotic::level_numbers;

#[derive(Debug, Clone, Copy, Default)]
pub struct CollisionParams {
    pub mass: f64,
    pub energy: f64,
    pub entrance: usize,
}

impl CollisionParams {
    pub fn new(mass: f64, energy: f64, entrance: usize) -> Self {
        Self { mass, energy, entrance }
    }
}

pub trait RCoupling {
    fn value_inplace_add(&self, r: f64, channels: &mut Matrix);
    fn size(&self) -> usize;
    fn asymptote_dep(&self) -> AsymptoteDep;

    fn value_inplace(&self, r: f64, channels: &mut Matrix) {
        channels.fill(0.);
        self.value_inplace_add(r, channels);
    }

    fn value(&self, r: f64) -> Matrix {
        let mut operator = Matrix::zeros(self.size(), self.size());
        self.value_inplace(r, &mut operator);

        operator
    }

    fn adiabats(&self, r: f64) -> Vec<f64> {
        let mut operator = Matrix::zeros(self.size(), self.size());
        self.value_inplace(r, &mut operator);

        operator.self_adjoint_eigenvalues(faer::Side::Lower).unwrap()
    }
}

#[derive(Clone)]
pub struct DynRCoupling(Arc<dyn RCoupling + Send + Sync>);

impl DynRCoupling {
    pub fn new<T: RCoupling + Send + Sync + 'static>(coupling: T) -> Self {
        Self(Arc::new(coupling))
    }
}

impl RCoupling for DynRCoupling {
    fn value_inplace(&self, r: f64, channels: &mut Matrix) {
        self.0.value_inplace(r, channels);
    }

    fn value_inplace_add(&self, r: f64, channels: &mut Matrix) {
        self.0.value_inplace_add(r, channels);
    }

    fn size(&self) -> usize {
        self.0.size()
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        self.0.asymptote_dep()
    }
}

#[derive(Clone, Debug)]
pub struct Levels {
    pub l: Vec<u32>,
    pub asymptote: Vec<f64>,
}

impl Levels {
    pub fn as_matrix(&self) -> Matrix {
        let mut channels = Matrix::zeros(self.l.len(), self.l.len());

        for (c, &a) in channels.diagonal_mut().column_vector_mut().iter_mut().zip(&self.asymptote) {
            *c = a
        }

        channels
    }
}

#[derive(Clone, Debug)]
pub struct AngularBlocks {
    pub l: Vec<u32>,
    pub blocks: Vec<Matrix>,
}

/// The eigenstates of an asymptotic Hamiltonian: the channels at infinite distance.
#[derive(Clone, Debug)]
pub struct Eigenstates {
    /// Partial wave and energy of every eigenstate.
    pub levels: Levels,
    /// The eigenstates as columns, expanded in the propagation basis.
    pub transformation: Matrix,
    /// Number of the state of the separated particles in every eigenstate, see
    /// [`AsymptoticChannel::state`](crate::asymptotic::AsymptoticChannel::state).
    pub states: Vec<usize>,
}

impl AngularBlocks {
    pub fn size(&self) -> usize {
        self.blocks.iter().map(|b| b.nrows()).sum()
    }

    pub fn scale(&self, scaling: f64) -> Self {
        AngularBlocks {
            l: self.l.clone(),
            blocks: self.blocks.iter().map(|x| scaling * x).collect(),
        }
    }

    pub fn transform(&self, transform: &Self) -> Self {
        assert_eq!(self.l, transform.l);

        Self {
            l: self.l.clone(),
            blocks: self
                .blocks
                .iter()
                .zip(&transform.blocks)
                .map(|(x, t)| crate::transform(x, t))
                .collect(),
        }
    }

    pub fn diagonalized(&self) -> (Levels, Matrix) {
        let n = self.size();
        let mut energies = Vec::with_capacity(n);
        let mut ls = Vec::with_capacity(n);
        let mut eigenstates = Matrix::zeros(n, n);

        let mut block_index = 0;
        for (block, l) in self.blocks.iter().zip(&self.l) {
            let n_block = block.nrows();

            let (energies_block, eigenstates_block) = diagonalize(block.as_ref());

            energies.extend(energies_block);
            ls.extend(vec![l; n_block]);
            let sub_matrix = eigenstates.submatrix_mut(block_index, block_index, n_block, n_block);
            zip!(sub_matrix, eigenstates_block.as_ref()).for_each(|unzip!(s, &e)| *s = e);

            block_index += n_block;
        }

        let levels = Levels {
            l: ls,
            asymptote: energies,
        };

        (levels, eigenstates)
    }

    /// Returns the eigenstates of the blocks, with those of equal energies ([`level_numbers`])
    /// taken as the same state of the separated particles.
    pub fn eigenstates(&self) -> Eigenstates {
        let (levels, transformation) = self.diagonalized();

        Eigenstates {
            states: level_numbers(&levels.asymptote),
            levels,
            transformation,
        }
    }

    pub fn as_matrix(&self) -> Matrix {
        let n = self.size();
        let mut channels = Matrix::zeros(n, n);

        let mut block_index = 0;
        for block in &self.blocks {
            let n_block = block.nrows();

            let sub_matrix = channels.submatrix_mut(block_index, block_index, n_block, n_block);
            zip!(sub_matrix, block.as_ref()).for_each(|unzip!(s, &e)| *s = e);

            block_index += n_block;
        }

        channels
    }
}

impl Add for AngularBlocks {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        assert!(self.l.iter().zip(&rhs.l).all(|(a, b)| a == b));

        Self {
            l: self.l,
            blocks: self.blocks.into_iter().zip(rhs.blocks).map(|(x, y)| x + y).collect(),
        }
    }
}

impl AddAssign for AngularBlocks {
    fn add_assign(&mut self, rhs: Self) {
        assert!(self.l.iter().zip(&rhs.l).all(|(a, b)| a == b));

        for (s, r) in self.blocks.iter_mut().zip(&rhs.blocks) {
            *s += r;
        }
    }
}

impl Sum for AngularBlocks {
    fn sum<I: Iterator<Item = Self>>(mut iter: I) -> Self {
        let mut first = iter.next().expect("zero element sum");

        for el in iter {
            first += el;
        }

        first
    }
}

#[derive(Clone, Debug)]
pub struct Asymptote {
    levels: Levels,
    states: Vec<usize>,
    transformation: Option<Matrix>,

    collision_params: CollisionParams,
    pub energy: f64,

    asymptote_channels: Matrix,
    centrifugal: RedMultiCentrifugal,
}

impl Asymptote {
    pub fn new_diagonal(levels: Levels, collision_params: CollisionParams) -> Self {
        let asymptote_channels = Mat::from_fn(levels.asymptote.len(), levels.asymptote.len(), |i, j| {
            if i != j {
                return 0.;
            }

            levels.asymptote[i]
        });
        let centrifugal = RedMultiCentrifugal::new_diagonal(&levels);

        Self {
            collision_params,
            energy: levels.asymptote[collision_params.entrance] + collision_params.energy,
            states: level_numbers(&levels.asymptote),
            levels,

            transformation: None,
            asymptote_channels,
            centrifugal,
        }
    }

    pub fn new_angular_blocks(angular_blocks: AngularBlocks, collision_params: CollisionParams) -> Self {
        let eigenstates = angular_blocks.eigenstates();

        Self::new_eigenstates(&angular_blocks, eigenstates, collision_params)
    }

    /// Creates the asymptote of the Hamiltonian `angular_blocks` with its `eigenstates` as the
    /// channels; that they are eigenstates is not checked.
    ///
    /// # Panics
    ///
    /// Panics if the entrance channel is out of range.
    pub fn new_eigenstates(
        angular_blocks: &AngularBlocks,
        eigenstates: Eigenstates,
        collision_params: CollisionParams,
    ) -> Self {
        let Eigenstates {
            levels,
            transformation,
            states,
        } = eigenstates;
        let centrifugal = RedMultiCentrifugal::new_diagonal(&levels);

        Self {
            collision_params,
            energy: levels.asymptote[collision_params.entrance] + collision_params.energy,
            levels,
            states,
            centrifugal,

            transformation: Some(transformation),
            asymptote_channels: angular_blocks.as_matrix(),
        }
    }

    pub fn new_general(levels: Levels, transformation: Matrix, collision_params: CollisionParams) -> Self {
        let channels = crate::transform(&levels.as_matrix(), &transformation);
        let centrifugal = RedMultiCentrifugal::new_general(&levels, &transformation);

        Self {
            collision_params,
            energy: levels.asymptote[collision_params.entrance] + collision_params.energy,
            states: level_numbers(&levels.asymptote),
            levels,
            centrifugal,

            transformation: Some(transformation),
            asymptote_channels: channels,
        }
    }

    pub fn levels(&self) -> &Levels {
        &self.levels
    }

    /// Returns the number of the state of the separated particles in every channel.
    pub fn states(&self) -> &[usize] {
        &self.states
    }

    pub fn set_energy(&mut self, energy: f64) {
        self.collision_params.energy = energy;
        self.energy = self.levels.asymptote[self.collision_params.entrance] + energy
    }

    pub fn set_entrance(&mut self, entrance: usize) {
        self.collision_params.entrance = entrance;
        self.energy = self.levels.asymptote[self.collision_params.entrance] + self.collision_params.energy
    }

    pub fn set_mass(&mut self, mass: f64) {
        self.collision_params.mass = mass
    }

    pub fn system_params(&self) -> &CollisionParams {
        &self.collision_params
    }

    pub fn entrance_energy(&self) -> f64 {
        self.levels.asymptote[self.collision_params.entrance]
    }

    pub fn transformation(&self) -> &Option<Matrix> {
        &self.transformation
    }
}

/// Multichannel centrifugal term L^2 / (2 m r^2)
#[derive(Clone, Debug)]
pub struct RedMultiCentrifugal {
    mask: Matrix,
}

impl RedMultiCentrifugal {
    pub fn new_diagonal(levels: &Levels) -> Self {
        let mask = Mat::from_fn(levels.l.len(), levels.l.len(), |i, j| {
            if i != j {
                return 0.;
            }

            (levels.l[i] * (levels.l[i] + 1)) as f64
        });

        Self { mask }
    }

    pub fn new_general(levels: &Levels, transformation: &Matrix) -> Self {
        let mask = Mat::from_fn(levels.l.len(), levels.l.len(), |i, j| {
            if i != j {
                return 0.;
            }

            (levels.l[i] * (levels.l[i] + 1)) as f64
        });
        let mask = crate::transform(&mask, transformation);

        Self { mask }
    }

    pub fn value_inplace_add(&self, r: f64, channels: &mut Matrix) {
        zip!(channels.as_mut(), self.mask.as_ref()).for_each(|unzip!(o, m)| *o += m / (r * r));
    }

    pub fn value_inplace_sub(&self, r: f64, channels: &mut Matrix) {
        zip!(channels.as_mut(), self.mask.as_ref()).for_each(|unzip!(o, m)| *o -= m / (r * r));
    }
}

#[derive(Clone)]
pub struct CollisionWMatrix<P: RCoupling> {
    pub coupling: P,
    pub asymptote: Asymptote,
    id: Matrix,
}

impl<P: RCoupling> CollisionWMatrix<P> {
    /// Creates the matrix `W(r)` of the channels of `asymptote` coupled by `coupling`.
    ///
    /// A coupling of size 0, such as a [`Composite`](composite::Composite) without components, means
    /// that there is no coupling.
    ///
    /// # Panics
    ///
    /// Panics if the size of the coupling is neither 0 nor the number of channels of `asymptote`.
    pub fn new(coupling: P, asymptote: Asymptote) -> Self {
        let size = asymptote.asymptote_channels.nrows();
        if coupling.size() != 0 {
            assert_eq!(coupling.size(), size, "mismatched sizes between coupling and asymptote");
        }

        Self {
            id: Matrix::identity(size, size),
            coupling,
            asymptote,
        }
    }

    pub fn id(&self) -> &Matrix {
        &self.id
    }

    pub fn asymptote(&self) -> &Asymptote {
        &self.asymptote
    }
}

impl<V: RCoupling> WMatrix<f64> for CollisionWMatrix<V> {
    fn value_inplace(&self, r: f64, value: &mut Matrix) {
        self.coupling.value_inplace(r, value);
        *value += &self.asymptote.asymptote_channels;
        zip!(value.as_mut(), self.id.as_ref())
            .for_each(|unzip!(c, i)| *c = 2.0 * self.asymptote.collision_params.mass * (self.asymptote.energy * i - *c));

        self.asymptote.centrifugal.value_inplace_sub(r, value);
    }

    fn size(&self) -> usize {
        self.id.nrows()
    }
}

#[cfg(test)]
mod tests {
    use single_chan::interaction::Composite;

    use super::*;

    fn asymptote() -> Asymptote {
        let levels = Levels {
            l: vec![0, 2],
            asymptote: vec![1.0, 3.0],
        };

        Asymptote::new_diagonal(levels, CollisionParams::new(5.0, 0.5, 0))
    }

    /// Without a coupling `W` has the energies and the centrifugal terms of all channels, whatever
    /// the matrix held before.
    ///
    /// Regression: `W` had the size 0 of the empty coupling, which did not reset the matrix either.
    #[test]
    fn test_w_matrix_empty_coupling() {
        let coupling: Composite<DynRCoupling> = Composite::new(vec![]);
        let w_matrix = CollisionWMatrix::new(coupling, asymptote());
        assert_eq!(w_matrix.size(), 2);
        assert_eq!(*w_matrix.id(), Matrix::identity(2, 2));

        let mut w = Matrix::full(2, 2, 7.0);
        w_matrix.value_inplace(2.0, &mut w);
        // 2 m (E - threshold) - l (l + 1) / r²  with E = 1.5
        let expected = [[5.0, 0.0], [0.0, -15.0 - 1.5]];
        assert_eq!(w, Matrix::from_fn(2, 2, |i, j| expected[i][j]));
    }
}
