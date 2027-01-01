//! Collisions of two identical polar molecules shielded by external fields.
//!
//! - [`static`](mod@crate::static): `molecule shielding`, in a static electric field;
//! - [`microwave`]: `microwave shielding`, in microwave fields and optionally a static one.
//!
//! Both have the terms of the molecules in a static field and of their dipole–dipole and
//! long-range interactions, registered by the functions of this module.

pub mod microwave;
pub mod r#static;

use std::sync::Arc;

use coupled_chan_rs::atomic_systems::rotor::RotorRotation;
use coupled_chan_rs::atomic_systems::rotor_rotor::RotorRotor;
use coupled_chan_rs::cc_system::{
    Input,
    Node,
    RadialTerm,
    au,
};
use coupled_chan_rs::coupled_chan::DynInteraction;
use coupled_chan_rs::coupled_chan::dispersion::PowerLaw;
use coupled_chan_rs::coupled_chan::multi_channel::Matrix;
use coupled_chan_rs::hilbert_space::factor_operator::FactorOperator;
use coupled_chan_rs::prelude::*;
pub use r#static::{
    MoleculeShieldingBasis,
    MoleculeShieldingParams,
    MoleculeShieldingProblem,
};

/// Returns the Hamiltonian `B n² − μ F cos θ` of the rotation `rotation` in a field, with
/// `rot_const = B` and `stark = μ F`.
fn monomer_hamiltonian(rotation: &RotorRotation, rot_const: f64, stark: f64) -> FactorOperator {
    rotation.rot_energy() * rot_const + rotation.stark_effect() * stark
}

/// Registers the terms of a pair of polar molecules in a static field, given by `pair` from the
/// structure of `builder`: `rotor_energy` and `stark` of both monomer Hamiltonians
/// ([`monomer_hamiltonian`]), with their factors `B` and `μ F`, and `dipole_dipole`.
fn pair_terms<I, S: Send + Sync + 'static>(
    builder: &mut HamiltonianBuilder<I, S>,
    pair: fn(&S) -> &RotorRotor,
    rot_energy_factor: Node<f64>,
    stark_factor: Node<f64>,
    dipole: Input<Scalar<ElectricDipole>>,
) {
    let dipole_dipole = derived!(builder.graph(), no_eq, |dipole| {
        DynInteraction::new(PowerLaw::new(au(&dipole).powi(2), -3))
    });

    builder.asymptotic_term("rotor_energy", rot_energy_factor, move |structure| {
        let RotorRotor { rotor_a, rotor_b, .. } = pair(structure);

        rotor_a.rot.rot_energy() + rotor_b.rot.rot_energy()
    });
    builder.asymptotic_term("stark", stark_factor, move |structure| {
        let RotorRotor { rotor_a, rotor_b, .. } = pair(structure);

        rotor_a.rot.stark_effect() + rotor_b.rot.stark_effect()
    });
    builder.radial_term("dipole_dipole", dipole_dipole, move |structure| {
        pair(structure).dipole_dipole()
    });
}

/// Registers the isotropic radial term `long_range` if its curve is given.
fn long_range_term<I, S: Send + Sync + 'static>(
    builder: &mut HamiltonianBuilder<I, S>,
    long_range: Input<Option<Interactions>>,
) {
    let system = builder.system();
    let channels = system.channels();
    let terms = derived!(system.graph(), no_eq, |channels, long_range| {
        (long_range.iter())
            .map(|curve| RadialTerm {
                name: "long_range".into(),
                masking: Arc::new(Matrix::identity(channels.size(), channels.size())),
                curve: curve.interactions(),
            })
            .collect::<Vec<_>>()
    });

    system.radial_terms(terms);
}
