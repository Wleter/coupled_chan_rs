//! Eigenstates of a single separated particle and the numbers of their energy levels, which name
//! the asymptotic channels ([`ParticleState`]).

use cc_system::{
    ParticleState,
    QuantumNumber,
};
use coupled_chan::asymptotic::level_numbers;
use spin_algebra::half_integer::HalfI32;

/// An eigenstate of the Hamiltonian of a single particle.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleEigenstate {
    pub energy: f64,
    /// Total projection of the state.
    pub projection: HalfI32,
    /// Quantum numbers that name the state, different for every state of the particle.
    pub labels: Vec<QuantumNumber>,
}

/// Returns the states of a particle, numbered from 0 in ascending order of the energies of
/// `eigenstates`, which are all its eigenstates.
///
/// States of equal energy, up to rounding ([`level_numbers`]), are ordered by their projections,
/// then by their labels, so every state has its own number.
pub fn numbered_states(eigenstates: Vec<ParticleEigenstate>) -> Vec<ParticleState> {
    let energies: Vec<f64> = eigenstates.iter().map(|x| x.energy).collect();
    let mut ordered: Vec<_> = (level_numbers(&energies).into_iter().zip(eigenstates))
        .map(|(level, x)| (level, x.projection, x.labels))
        .collect();
    ordered.sort();

    (ordered.into_iter().zip(0..))
        .map(|((_, _, labels), level)| ParticleState { level, labels })
        .collect()
}

#[cfg(test)]
mod tests {
    use spin_algebra::hi32;

    use super::*;

    /// Energies that differ by rounding are equal, so their states are ordered by the projection,
    /// then by the labels.
    #[test]
    fn test_numbered_states() {
        let state = |energy, projection, label: i32| ParticleEigenstate {
            energy,
            projection,
            labels: vec![label.into()],
        };
        let states = numbered_states(vec![
            state(1.0, hi32!(1 / 2), 0),
            state(1.0 + 1e-15, hi32!(-1 / 2), 3),
            state(1.0 - 1e-15, hi32!(1 / 2), 2),
            state(-2.0, hi32!(3 / 2), 1),
            state(1.0 + 1e-9, hi32!(-3 / 2), 4),
        ]);

        let levels: Vec<u32> = states.iter().map(|x| x.level).collect();
        let labels: Vec<_> = states.into_iter().flat_map(|x| x.labels).collect();
        assert_eq!(levels, [0, 1, 2, 3, 4]);
        assert_eq!(labels, [1, 3, 0, 2, 4].map(QuantumNumber::from));
    }
}
