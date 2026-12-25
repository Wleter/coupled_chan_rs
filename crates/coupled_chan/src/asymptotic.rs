//! Channels at large distances, where they are uncoupled and free.

use std::ops::Deref;

use cc_math_utils::bessel::{
    ratio_riccati_i,
    ratio_riccati_k,
    riccati_i_log_deriv,
    riccati_j,
    riccati_j_deriv,
    riccati_k_log_deriv,
    riccati_n,
    riccati_n_deriv,
};
use faer::{
    Mat,
    MatRef,
};

use crate::coupling::Asymptote;

/// A channel of the asymptotic eigenbasis at the energy of a collision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsymptoticChannel {
    /// Position among all channels, open and closed.
    pub index: usize,
    /// Number of the state of the separated particles, counted from the lowest threshold; see
    /// [`AsymptoticChannels`].
    pub state: usize,
    /// Partial wave.
    pub l: u32,
    /// Energy of the channel at infinite distance.
    pub threshold: f64,
    /// `sqrt(2m |E - threshold|)`: the wave number `k` of an open channel, the decay constant `κ`
    /// of a closed one.
    pub momentum: f64,
    /// Whether the threshold lies below the total energy `E`.
    pub is_open: bool,
}

/// The two independent free solutions of a channel, each as a pair of numbers `[a, b]`.
///
/// The solutions of an open channel are `ĵ_l(kr) / √k` (regular) and `n̂_l(kr) / √k` (irregular),
/// with the Riccati–Bessel functions `ĵ_0(x) = sin x` and `n̂_0(x) = cos x`. Those of a closed
/// channel are the growing `√(κr) I_{l+1/2}(κr)` (regular) and the decaying `√(κr) K_{l+1/2}(κr)`
/// (irregular), scaled to have one number of the pair equal to 1, as they over- and underflow at
/// large `r`. The open–open block of the K matrix does not depend on this scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FreeSolutions {
    pub regular: [f64; 2],
    pub irregular: [f64; 2],
}

impl AsymptoticChannel {
    /// Returns `[value, derivative]` at `r` of the free solutions, with the value 1 if the channel
    /// is closed.
    pub fn free_with_derivative(&self, r: f64) -> FreeSolutions {
        let Self { l, momentum, .. } = *self;
        let x = momentum * r;

        if self.is_open {
            let (j, j_deriv) = riccati_j_deriv(l, x);
            let (n, n_deriv) = riccati_n_deriv(l, x);
            let norm = momentum.sqrt();

            FreeSolutions {
                regular: [j / norm, j_deriv * norm],
                irregular: [n / norm, n_deriv * norm],
            }
        } else {
            FreeSolutions {
                regular: [1.0, riccati_i_log_deriv(l, x) * momentum],
                irregular: [1.0, riccati_k_log_deriv(l, x) * momentum],
            }
        }
    }

    /// Returns `[value at r_prev, value at r]` of the free solutions, with the value 1 at `r_prev`
    /// if the channel is closed.
    pub fn free_at_two_points(&self, r_prev: f64, r: f64) -> FreeSolutions {
        let Self { l, momentum, .. } = *self;
        let (x_prev, x) = (momentum * r_prev, momentum * r);

        if self.is_open {
            let norm = momentum.sqrt();

            FreeSolutions {
                regular: [riccati_j(l, x_prev) / norm, riccati_j(l, x) / norm],
                irregular: [riccati_n(l, x_prev) / norm, riccati_n(l, x) / norm],
            }
        } else {
            FreeSolutions {
                regular: [1.0, ratio_riccati_i(l, x, x_prev)],
                irregular: [1.0, ratio_riccati_k(l, x, x_prev)],
            }
        }
    }
}

/// All channels of the asymptotic eigenbasis of a collision, in the order of
/// [`Levels`](crate::coupling::Levels), and which of them are open.
///
/// S matrices contain the open channels only, in the same order. The *open index* of a channel is
/// its position there.
///
/// The states of the separated particles in the channels are those of [`Asymptote::states`]. If
/// only the Hamiltonian is known, they are told apart by the thresholds ([`level_numbers`]).
#[derive(Clone, Debug)]
pub struct AsymptoticChannels {
    channels: Vec<AsymptoticChannel>,
    open: Vec<usize>,
    entrance: usize,
}

impl AsymptoticChannels {
    /// Returns the channels of `asymptote` at its energy.
    pub fn new(asymptote: &Asymptote) -> Self {
        let levels = asymptote.levels();
        let mass = asymptote.system_params().mass;

        let channels: Vec<_> = (levels.l.iter())
            .zip(&levels.asymptote)
            .zip(asymptote.states())
            .enumerate()
            .map(|(index, ((&l, &threshold), &state))| AsymptoticChannel {
                index,
                state,
                l,
                threshold,
                momentum: (2.0 * mass * (asymptote.energy - threshold).abs()).sqrt(),
                is_open: threshold < asymptote.energy,
            })
            .collect();

        Self {
            open: (0..channels.len()).filter(|&i| channels[i].is_open).collect(),
            entrance: asymptote.system_params().entrance,
            channels,
        }
    }

    /// Returns the indices of the open channels among all channels.
    pub fn open(&self) -> &[usize] {
        &self.open
    }

    /// Returns the open channels.
    pub fn open_channels(&self) -> Vec<AsymptoticChannel> {
        self.open.iter().map(|&i| self.channels[i]).collect()
    }

    /// Returns the open index of the entrance channel.
    ///
    /// # Panics
    ///
    /// Panics if the entrance channel is closed.
    pub fn open_entrance(&self) -> usize {
        self.open.binary_search(&self.entrance).expect("Closed entrance channel")
    }

    /// Returns the rows and columns of the open channels of `mat`, a matrix on all channels.
    pub fn open_block<T: Copy>(&self, mat: MatRef<T>) -> Mat<T> {
        Mat::from_fn(self.open.len(), self.open.len(), |i, j| mat[(self.open[i], self.open[j])])
    }
}

/// Returns the number of the level of each of the `thresholds`, counted from the lowest one.
///
/// Channels of one state of the separated particles, with different partial waves or projections,
/// have equal thresholds, up to the rounding of their diagonalisation. Neighbouring thresholds that
/// differ by at most `1e-12` of the largest absolute one are therefore taken as the same level.
/// This cannot tell apart different states of equal energy, such as states `±m` in an electric
/// field.
pub fn level_numbers(thresholds: &[f64]) -> Vec<usize> {
    let tolerance = 1e-12 * thresholds.iter().fold(0.0, |max: f64, x| max.max(x.abs()));

    let mut order: Vec<_> = (0..thresholds.len()).collect();
    order.sort_by(|&i, &j| thresholds[i].total_cmp(&thresholds[j]));

    let mut levels = vec![0; thresholds.len()];
    for pair in order.windows(2) {
        let is_next = thresholds[pair[1]] - thresholds[pair[0]] > tolerance;
        levels[pair[1]] = levels[pair[0]] + usize::from(is_next);
    }

    levels
}

impl Deref for AsymptoticChannels {
    type Target = [AsymptoticChannel];

    fn deref(&self) -> &Self::Target {
        &self.channels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coupling::{
        AngularBlocks,
        CollisionParams,
        Eigenstates,
        Levels,
    };

    #[test]
    fn test_channels() {
        // two states of two partial waves each, whose thresholds differ by rounding, and a state
        // above the second one by more than that
        let levels = Levels {
            l: vec![0, 0, 0, 2, 2],
            asymptote: vec![-3.0, 0.3, 0.3 + 1e-10, -3.0 - 1e-15, 0.1 + 0.2],
        };
        let asymptote = Asymptote::new_diagonal(levels, CollisionParams::new(2.0, 0.25, 3));
        let channels = AsymptoticChannels::new(&asymptote);

        assert_eq!(channels.iter().map(|x| x.index).collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        assert_eq!(channels.iter().map(|x| x.state).collect::<Vec<_>>(), [0, 1, 2, 0, 1]);
        assert_eq!(channels.iter().map(|x| x.l).collect::<Vec<_>>(), [0, 0, 0, 2, 2]);

        assert_eq!(channels.open(), [0, 3]);
        assert_eq!(channels.open_channels(), [channels[0], channels[3]]);
        assert_eq!(channels.open_entrance(), 1);

        let mat = Mat::from_fn(5, 5, |i, j| 10 * i + j);
        let block = channels.open_block(mat.as_ref());
        assert_eq!(block, Mat::from_fn(2, 2, |i, j| [[0, 3], [30, 33]][i][j]));
    }

    #[test]
    fn test_states_of_eigenstates() {
        // two states of equal energy in the partial waves 0 and 1
        let energies = Mat::from_fn(2, 2, |i, j| if i == j { 0.5 } else { 0.0 });
        let blocks = AngularBlocks {
            l: vec![0, 1],
            blocks: vec![energies.clone(), energies],
        };
        let params = CollisionParams::new(2.0, 0.25, 0);
        let states = |asymptote| {
            AsymptoticChannels::new(&asymptote)
                .iter()
                .map(|x| x.state)
                .collect::<Vec<_>>()
        };

        assert_eq!(states(Asymptote::new_angular_blocks(blocks.clone(), params)), [0, 0, 0, 0]);

        let eigenstates = Eigenstates {
            states: vec![0, 1, 0, 1],
            ..blocks.eigenstates()
        };
        let asymptote = Asymptote::new_eigenstates(&blocks, eigenstates, params);
        assert_eq!(asymptote.energy, 0.75);
        assert_eq!(asymptote.levels().l, [0, 0, 1, 1]);
        assert_eq!(states(asymptote), [0, 1, 0, 1]);
    }
}
