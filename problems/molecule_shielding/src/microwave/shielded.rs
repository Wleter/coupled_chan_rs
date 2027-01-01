//! The state of two molecules that the microwave fields shield: both in the upper dressed state.

use std::collections::BTreeMap;

use coupled_chan_rs::atomic_systems::rotor::DressedRotation;
use coupled_chan_rs::atomic_systems::rotor_rotor::DressedRotorRotor;
use coupled_chan_rs::cc_system::{
    PreparedState,
    PreparedStates,
    QuantumNumber,
};
use coupled_chan_rs::hilbert_space::eigenstates::signed_eigenvectors;
use coupled_chan_rs::hilbert_space::factor_operator::FactorOperator;
use coupled_chan_rs::hilbert_space::factor_space::{
    Basis,
    ProductState,
};

use super::DressedPair;

/// Name of the state in the input.
pub(super) const SHIELDED: &str = "shielded";

/// The upper dressed state of one molecule, expanded in the near-resonant states.
pub(super) struct UpperState(Vec<Component>);

/// A near-resonant state of one molecule, with its coefficient.
struct Component {
    rotation: DressedRotation,
    /// Number of photons of each field.
    photons: Vec<i32>,
    coef: f64,
}

/// Returns the near-resonant states of molecule `a`: `|0̃ 0⟩` without absorbed photons, and `|1̃ m⟩`
/// with one photon absorbed from a field that drives the transition to this `|m|`. The rest of the
/// pair, molecule `b` and the relative motion, is in one fixed state.
///
/// The molecules must have no spins.
pub(super) fn near_resonant_states(dressed: &DressedRotorRotor, pair: &DressedPair) -> Basis<()> {
    let is_ground = |x: DressedRotation| x.n_tilde == 0;

    dressed.space().select_unblocked(|x| {
        let (a, photons) = (x[dressed.n_a], pair.photon_numbers(x));
        let absorbed_from = |i: usize| (0..photons.len()).all(|j| photons[j] == if i == j { -1 } else { 0 });
        let is_near_resonant = if is_ground(a) {
            photons.iter().all(|&n| n == 0)
        } else {
            let drives = |i: usize| a.m.double_value().abs() == 2 * pair.fields[i].0.projection().abs();

            a.n_tilde == 1 && (0..photons.len()).any(|i| absorbed_from(i) && drives(i))
        };

        is_near_resonant && is_ground(x[dressed.n_b]) && x.index_of(dressed.l) == 0
    })
}

impl UpperState {
    /// Finds the highest eigenstate of the Hamiltonian `hamiltonian` of molecule `a` in the fields
    /// among the `near_resonant` states ([`near_resonant_states`]).
    ///
    /// For every sign of the detunings it is the state shifted up by the fields, whose
    /// dipole–dipole interaction with the lower ones is repulsive.
    pub(super) fn new(
        dressed: &DressedRotorRotor,
        pair: &DressedPair,
        near_resonant: &Basis<()>,
        hamiltonian: &FactorOperator,
    ) -> Self {
        let (_, vectors) = signed_eigenvectors(hamiltonian.assemble(near_resonant).as_ref());
        let highest = vectors.col(vectors.ncols() - 1);

        let components = (near_resonant.elements().enumerate())
            .map(|(i, x)| Component {
                rotation: x[dressed.n_a],
                photons: pair.photon_numbers(x),
                coef: highest[i],
            })
            .collect();

        Self(components)
    }

    /// Returns the states of `basis` with both molecules in this state, no photons exchanged
    /// between the fields and any relative motion `|l m_l⟩`, under the name [`SHIELDED`].
    ///
    /// Identical bosons in the same state have only even `l`.
    pub(super) fn shielded_pairs(
        &self,
        dressed: &DressedRotorRotor,
        pair: &DressedPair,
        basis: &Basis<u32>,
    ) -> PreparedStates {
        let mut states = vec![];
        for (index, block) in basis.blocks().iter().enumerate().filter(|(_, block)| block.key() % 2 == 0) {
            // the vector for every m_l
            let mut vectors: BTreeMap<QuantumNumber, Vec<f64>> = BTreeMap::new();
            for (i, row) in block.range().enumerate() {
                for (x, coef) in basis.terms(row) {
                    let product = self.product(dressed, pair, x);
                    if product != 0.0 {
                        vectors.entry(x[dressed.l].m).or_insert_with(|| vec![0.0; block.len()])[i] += coef * product;
                    }
                }
            }

            states.extend(vectors.into_iter().map(|(m_l, vector)| PreparedState {
                name: SHIELDED.into(),
                relative: vec![QuantumNumber::from(*block.key() as i32), m_l],
                exchange_factor: 2,
                block: index,
                vector,
            }));
        }

        PreparedStates {
            relative_fields: vec!["l".into(), "m_l".into()],
            states,
        }
    }

    /// Returns the coefficient of the product state `labels` in the product of this state of both
    /// molecules, where the photons absorbed by either are absorbed by the pair.
    fn product(&self, dressed: &DressedRotorRotor, pair: &DressedPair, labels: ProductState) -> f64 {
        let photons = pair.photon_numbers(labels);
        let of = |rotation: DressedRotation| self.0.iter().filter(move |x| x.rotation == rotation);

        let mut product = 0.0;
        for a in of(labels[dressed.n_a]) {
            for b in of(labels[dressed.n_b]) {
                if photons
                    .iter()
                    .zip(&a.photons)
                    .zip(&b.photons)
                    .all(|((n, n_a), n_b)| *n == n_a + n_b)
                {
                    product += a.coef * b.coef;
                }
            }
        }

        product
    }
}
