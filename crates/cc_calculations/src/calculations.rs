//! The calculations on a [`System`]: per topic the input and output types, the [`SingleCalc`]
//! and the registry of its modifiers.
//!
//! [`SingleCalc`]: crate::SingleCalc

use anyhow::Result;
use cc_system::{
    Coupling,
    System,
};
use coupled_chan::coupling::{
    Asymptote,
    CollisionParams,
    CollisionWMatrix,
};
use hilbert_space::faer::MatRef;

use crate::calculations::entrance::Entrance;

pub mod adiabats;
pub mod bound_states;
mod channel_record;
pub mod entrance;
pub mod hamiltonian_terms;
pub mod levels;
pub mod reactive_scattering;
pub mod resonances;
pub mod scattering;
pub mod single_channel;
pub mod standard;

/// Returns the W matrix of `system` at the collision energy `energy` (atomic units) above the
/// threshold of the asymptotic channel `entrance`.
///
/// # Errors
///
/// Returns an error if there is no such channel ([`Entrance::index`]).
pub fn collision_w_matrix<I>(
    system: &mut System<I>,
    energy: f64,
    entrance: &Entrance,
) -> Result<CollisionWMatrix<Coupling>> {
    let states = system.asymptotic_states();
    let collision_params = CollisionParams {
        mass: system.red_mass(),
        energy,
        entrance: entrance.index(&states)?,
    };
    let asymptote = Asymptote::new_eigenstates(&system.asymptotic(), states.eigenstates.clone(), collision_params);

    Ok(CollisionWMatrix::new(Coupling::clone(&system.coupling()), asymptote))
}

/// Returns the rows of `mat`.
pub fn mat_as_nested_vec<T: Copy>(mat: MatRef<T>) -> Vec<Vec<T>> {
    let mut vec = vec![vec![]; mat.nrows()];
    for (i, row) in mat.row_iter().enumerate() {
        vec[i] = row.iter().copied().collect();
    }
    vec
}

#[cfg(test)]
mod tests {
    use coupled_chan::multi_channel::WMatrix;
    use hilbert_space::faer::Mat;

    use super::*;
    use crate::toy::{
        Params,
        THRESHOLD,
        default_toy,
        effective_hamiltonian,
    };

    #[test]
    fn test_collision_w_matrix() {
        let mut toy = default_toy();
        let (r, energy, red_mass) = (1.5, 0.1, Params::default().red_mass);

        let w_matrix = collision_w_matrix(&mut toy.system, energy, &0.into()).unwrap();
        let mut w = w_matrix.id().clone();
        w_matrix.value_inplace(r, &mut w);

        // W = 2μ (E - H - V - L² / 2μr²), with E above the lowest threshold
        let n = w.nrows();
        let expected =
            (2.0 * red_mass) * ((THRESHOLD + energy) * Mat::<f64>::identity(n, n) - effective_hamiltonian(&mut toy, r));
        assert!((&w - &expected).norm_max() < 1e-12, "{w:?} != {expected:?}");
    }
}
