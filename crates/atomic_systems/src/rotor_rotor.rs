//! Two diatomic rotors with spins and their relative motion `|l m_l⟩`, with the rotations
//! undressed or dressed by a static electric field, as factors of a [`FactorSpace`].
//!
//! [`RotorRotor::push`] pushes the factors
//!
//! ```text
//! |s_a m⟩|i_aa m⟩|i_ab m⟩|n_a m⟩|s_b m⟩|i_ba m⟩|i_bb m⟩|n_b m⟩|l m_l⟩
//! ```
//!
//! of the rotors `a` and `b` ([`Rotor`]) and the partial waves. The operators of the pair are built
//! in this space: the angular part of the dipole–dipole interaction ([`RotorRotor::dipole_dipole`])
//! and the monomer operators of [`Rotor`]. [`RotorRotor::dressed`] transforms both rotations to
//! field-dressed states ([`RotorRotation::dressing`]); the resulting [`DressedRotorRotor`] carries
//! the operators to the dressed space and symmetrises bases of identical molecules
//! ([`ExchangeSymmetry`]).
//!
//! [`RotorRotation::dressing`]: crate::rotor::RotorRotation::dressing
//!
//! Operators are meant to be assembled only in the dressed space. The rotation factors of the
//! undressed space have `(n_max + 1)²` states each, usually many more than the kept dressed
//! states, so a basis of the undressed product space is much larger than the dressed one.
//! [`DressedRotorRotor::operator`] transforms the operator parts acting on a rotation factor one
//! at a time, so it never forms matrices larger than those of the parts.

use std::collections::HashMap;
use std::sync::Arc;

use cc_system::{
    ChannelName,
    ChannelNames,
    ChannelStates,
    NameFields,
    QuantumNumber,
};
use hilbert_space::factor_mel;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
    ProductLabels,
};
use hilbert_space::factor_transform::FactorTransform;
use hilbert_space::faer::Mat;
use hilbert_space::product_transform::{
    Symmetrised,
    TransformedBasis,
    TransformedState,
};
use hilbert_space::space::BasisElementIndices;
use serde::Deserialize;
use spin_algebra::angular::Angular;
use spin_algebra::half_integer::HalfI32;
use spin_algebra::ops::clebsch_gordan_coef;
use spin_algebra::spin;

use crate::ExchangeSymmetry;
use crate::operator_mel::harmonic_component;
use crate::orbital::OrbitalRecipe;
use crate::particle::{
    ParticleEigenstate,
    numbered_states,
};
use crate::rotor::{
    DressedRotation,
    Rotor,
    RotorRecipe,
    RotorSpins,
};

/// Two rotors and their partial waves.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorRotorRecipe {
    pub rotor_a: RotorRecipe,
    pub rotor_b: RotorRecipe,

    /// largest rotational quantum number of each rotor
    pub n_max: u32,

    /// partial waves of the relative motion
    pub l: OrbitalRecipe,
}

impl RotorRotorRecipe {
    /// Returns whether the rotors are identical.
    pub fn is_identical(&self) -> bool {
        self.rotor_a == self.rotor_b
    }

    /// Returns the exchange symmetry of the pair: none for different rotors, otherwise that of
    /// identical bosons or fermions by [`RotorRecipe::is_fermion`].
    pub fn exchange_symmetry(&self) -> ExchangeSymmetry {
        if !self.is_identical() {
            ExchangeSymmetry::Distinguishable
        } else if self.rotor_a.is_fermion() {
            ExchangeSymmetry::Fermions
        } else {
            ExchangeSymmetry::Bosons
        }
    }
}

/// Two rotors and their relative motion in the states
/// `|s_a m⟩|i_aa m⟩|i_ab m⟩|n_a m⟩|s_b m⟩|i_ba m⟩|i_bb m⟩|n_b m⟩|l m_l⟩`.
#[derive(Debug, Clone, Copy)]
pub struct RotorRotor {
    pub rotor_a: Rotor,
    pub rotor_b: Rotor,
    pub l: FactorId<Angular>,
    pub exchange: ExchangeSymmetry,
}

impl RotorRotor {
    /// Pushes the factors of `recipe` into `space`: rotor `a`, rotor `b`, then the partial waves.
    pub fn push(space: &mut FactorSpace, recipe: &RotorRotorRecipe) -> Self {
        let rotor_a = Rotor::push(space, &recipe.rotor_a, recipe.n_max);
        let rotor_b = Rotor::push(space, &recipe.rotor_b, recipe.n_max);
        let l = space.push_factor(recipe.l.basis());

        Self {
            rotor_a,
            rotor_b,
            l,
            exchange: recipe.exchange_symmetry(),
        }
    }

    /// Returns the total projection, of both rotors and `l`, in the product state `labels`.
    pub fn projection(&self, labels: ProductLabels) -> HalfI32 {
        self.rotor_a.projection(labels) + self.rotor_b.projection(labels) + labels[self.l].m
    }

    /// Returns the partial wave `l` in the product state `labels`.
    pub fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.l].l_value()
    }

    /// Returns the angular part of the dipole–dipole interaction of the rotors,
    ///
    /// ```text
    /// r̂_a · r̂_b − 3 (r̂_a · R̂)(r̂_b · R̂) = −√6 [C^(1)(r̂_a) ⊗ C^(1)(r̂_b)]^(2) · C^(2)(R̂),
    /// ```
    ///
    /// with `r̂_a`, `r̂_b` the rotor axes and `R̂` the intermolecular axis. The interaction of the
    /// dipole moments `μ_a`, `μ_b` along the axes is `μ_a μ_b / R³` times this operator in atomic
    /// units.
    ///
    /// The operator is a sum of the 9 products `C^(1)_qa(r̂_a) ⊗ C^(1)_qb(r̂_b) ⊗ C^(2)_−q(R̂)` with
    /// `q = qa + qb`, each part acting on a single factor, so that dressing the rotations
    /// transforms every part on its own factor.
    pub fn dipole_dipole(&self) -> FactorOperator {
        let mut operator = FactorOperator::zero();
        for q_a in -1..=1 {
            for q_b in -1..=1 {
                let q = q_a + q_b;
                // the scalar product T^(2) · U^(2) = Σ_q (−1)^q T_q U_−q of the tensor product
                // [A ⊗ B]^(2)_q = Σ ⟨1 qa 1 qb|2 q⟩ A_qa B_qb
                let coef =
                    -f64::sqrt(6.0) * (-1f64).powi(q) * clebsch_gordan_coef(spin!(1, q_a), spin!(1, q_b), spin!(2, q));

                let r_hat = factor_mel!([self.l], |[l]| harmonic_component(l, 2, (-q).into()));
                operator += self.rotor_a.rot.axis(q_a).tensor(&self.rotor_b.rot.axis(q_b)).tensor(&r_hat) * coef;
            }
        }

        operator
    }

    /// Returns the pair with both rotations transformed to their field-dressed states with
    /// `ñ ≤ n_tilde_max` ([`RotorRotation::dressing`]).
    ///
    /// `space` is the space this pair was pushed into. Rotor `a` is dressed by the eigenstates of
    /// `hamiltonian_a`, which acts on its rotation factor only. Rotor `b` is dressed by the
    /// eigenstates of `hamiltonian_b`, acting on its rotation factor, if the rotors are
    /// distinguishable; identical rotors take `None` and rotor `b` gets the transform of rotor
    /// `a`, so both are dressed alike, as the exchange symmetry requires.
    ///
    /// # Panics
    ///
    /// Panics if this pair is not in `space`, a Hamiltonian acts on another factor than its
    /// rotation, an eigendecomposition fails, or `hamiltonian_b` is `None` for distinguishable
    /// rotors or given for identical ones.
    ///
    /// [`RotorRotation::dressing`]: crate::rotor::RotorRotation::dressing
    pub fn dressed(
        &self,
        space: &Arc<FactorSpace>,
        hamiltonian_a: &FactorOperator,
        hamiltonian_b: Option<&FactorOperator>,
        n_tilde_max: u32,
    ) -> DressedRotorRotor {
        let transform_a = self.rotor_a.rot.dressing(space, hamiltonian_a, n_tilde_max);
        let transform_b = match (self.exchange, hamiltonian_b) {
            (ExchangeSymmetry::Distinguishable, Some(hamiltonian_b)) => {
                self.rotor_b.rot.dressing(space, hamiltonian_b, n_tilde_max)
            }
            (ExchangeSymmetry::Distinguishable, None) => {
                panic!("rotor b of distinguishable rotors dressed without its Hamiltonian")
            }
            // identical rotors have rotation factors with equal labels, so the matrix fits
            (_, None) => FactorTransform::new(self.rotor_b.rot.n, transform_a.to_matrix(), transform_a.labels().to_vec()),
            (_, Some(_)) => panic!("separate Hamiltonian of rotor b of identical rotors"),
        };

        let (space_a, n_a) = space.transformed(&transform_a);
        let (dressed_space, n_b) = space_a.transformed(&transform_b);

        DressedRotorRotor {
            spins_a: self.rotor_a.spins,
            n_a,
            spins_b: self.rotor_b.spins,
            n_b,
            l: self.l,
            exchange: self.exchange,
            undressed_space: Arc::clone(space),
            space_a,
            space: Arc::new(dressed_space),
            transform_a,
            transform_b,
            energies_a: self.rotor_a.rot.dressed_energies(space, hamiltonian_a),
        }
    }
}

/// Two rotors with field-dressed rotations and their relative motion in the states
/// `|s_a m⟩|i_aa m⟩|i_ab m⟩|ñ_a m⟩|s_b m⟩|i_ba m⟩|i_bb m⟩|ñ_b m⟩|l m_l⟩`, created by
/// [`RotorRotor::dressed`].
///
/// It owns the dressed space ([`Self::space`]) and the transforms that lead to it, to carry the
/// operators of the undressed pair over ([`Self::operator`]). The spin and partial-wave handles
/// are those of the undressed pair.
pub struct DressedRotorRotor {
    pub spins_a: RotorSpins,
    pub n_a: FactorId<DressedRotation>,
    pub spins_b: RotorSpins,
    pub n_b: FactorId<DressedRotation>,
    pub l: FactorId<Angular>,
    pub exchange: ExchangeSymmetry,

    undressed_space: Arc<FactorSpace>,
    // the undressed space with only rotor `a` dressed, where `transform_b` is applied
    space_a: FactorSpace,
    space: Arc<FactorSpace>,
    transform_a: FactorTransform<DressedRotation>,
    transform_b: FactorTransform<DressedRotation>,
    // all dressed states of rotor `a`, also those above `n_tilde_max`
    energies_a: Vec<(DressedRotation, f64)>,
}

impl DressedRotorRotor {
    /// Returns the dressed space.
    pub fn space(&self) -> &Arc<FactorSpace> {
        &self.space
    }

    /// Returns the total projection, of both rotors and `l`, in the product state `labels`.
    pub fn projection(&self, labels: ProductLabels) -> HalfI32 {
        self.spins_a.projection(labels)
            + labels[self.n_a].m
            + self.spins_b.projection(labels)
            + labels[self.n_b].m
            + labels[self.l].m
    }

    /// Returns the partial wave `l` in the product state `labels`.
    pub fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.l].l_value()
    }

    /// Returns `operator`, an operator of the undressed pair, in the dressed space.
    ///
    /// Every part acting on a rotation factor is projected onto the kept dressed states of that
    /// factor ([`FactorOperator::transformed`]), one rotation after the other.
    ///
    /// # Panics
    ///
    /// Panics if `operator` acts on a factor that is not in the undressed space of this pair.
    pub fn operator(&self, operator: &FactorOperator) -> FactorOperator {
        operator
            .transformed(&self.undressed_space, &self.transform_a)
            .transformed(&self.space_a, &self.transform_b)
    }

    /// Returns the states of `basis`, a basis of the dressed space, allowed by the exchange
    /// symmetry of identical rotors: symmetric for bosons, antisymmetric for fermions
    /// ([`Basis::symmetrised_states`]).
    ///
    /// The exchange swaps the states of the rotors and takes `R̂` to `−R̂`, so it acts as
    /// `P |α⟩_a |β⟩_b |l m_l⟩ = (−1)^l |β⟩_a |α⟩_b |l m_l⟩`; the returned states have
    /// [`Symmetrised::sign`] equal to [`ExchangeSymmetry::sign`].
    ///
    /// # Panics
    ///
    /// Panics if the rotors are distinguishable, `basis` is not a basis of the dressed space, or
    /// `basis` is not closed under the exchange.
    pub fn symmetrised_states<K>(&self, basis: &Basis<K>) -> Vec<TransformedState<Symmetrised>> {
        let Some(sign) = self.exchange.sign() else {
            panic!("exchange symmetrisation of distinguishable rotors")
        };
        assert!(
            Arc::ptr_eq(basis.space(), &self.space),
            "basis of another space than the dressed pair's"
        );

        let mut states = basis.symmetrised_states(|x| self.exchange_partner(x));
        states.retain(|x| x.label.sign == sign);

        states
    }

    /// Returns the asymptotic channels of identical rotors whose Hamiltonian is the one they are
    /// dressed by, with the spins as spectators: the states of `basis`, a basis of the
    /// [`Self::symmetrised_states`].
    ///
    /// A channel is named by `l`, `m_l` and the labels of both rotors: `ñ`, `m_n` (fields `n`, `m`)
    /// and the projections of the nonzero spins (`m_s`, `m_i_a`, `m_i_b`), with the suffix `_a` or
    /// `_b` of the rotor. The levels (`level_a`, `level_b`) are counted over all dressed states
    /// with `ñ ≤ n_max` and all spin projections.
    ///
    /// The sign of every channel is chosen such that the product `|α⟩_a |β⟩_b |l m_l⟩` with
    /// `α ≤ β`, in the order of the labels in its name, has a positive coefficient, so partial
    /// waves of one pair of states have fixed relative phases.
    ///
    /// # Panics
    ///
    /// Panics if the rotors are distinguishable or `basis` is not a basis of the dressed space.
    pub fn channel_states<K>(&self, basis: &TransformedBasis<K, Symmetrised>) -> ChannelStates {
        assert!(
            self.exchange != ExchangeSymmetry::Distinguishable,
            "symmetrised channels of distinguishable rotors"
        );
        assert!(
            Arc::ptr_eq(basis.space(), &self.space),
            "basis of another space than the dressed pair's"
        );

        let states: HashMap<_, _> = (numbered_states(self.eigenstates_a()).into_iter())
            .map(|state| (state.labels.clone(), state))
            .collect();
        let rotors = [(self.spins_a, self.n_a), (self.spins_b, self.n_b)]
            .map(|(spins, n)| (spins.nonzero(&self.space).into_iter().map(|x| x.1).collect::<Vec<_>>(), n));

        let mut names = Vec::with_capacity(basis.len());
        let blocks = (basis.blocks().iter())
            .map(|block| {
                let mut signs = Mat::zeros(block.len(), block.len());
                for (i, state) in block.states().iter().enumerate() {
                    let products = state.terms.iter().map(|&(index, coef)| {
                        let element = &basis.elements()[index];
                        let labels = rotors.each_ref().map(|(spins, n)| {
                            let projections = spins.iter().map(|&spin| self.space.label(element, spin).m);
                            rotor_labels(*self.space.label(element, *n), projections)
                        });

                        (labels, element, coef)
                    });
                    // the terms differ by the exchange, so the first one has ordered labels
                    let (labels, element, coef) =
                        products.min_by(|x, y| x.0.cmp(&y.0)).expect("transformed states have terms");

                    let l = self.space.label(element, self.l);
                    names.push(ChannelName {
                        relative: vec![QuantumNumber::from(l.l_value() as i32), l.m],
                        particles: labels.map(|x| states[&x].clone()),
                        degeneracy: 1,
                    });
                    signs[(i, i)] = coef.signum();
                }

                signs
            })
            .collect();

        ChannelStates {
            blocks,
            names: ChannelNames::new(self.name_fields(), names, true),
        }
    }

    /// Returns all eigenstates of rotor `a`: products of the dressed and the spin states.
    fn eigenstates_a(&self) -> Vec<ParticleEigenstate> {
        let mut projections: Vec<Vec<HalfI32>> = vec![vec![]];
        for (_, spin) in self.spins_a.nonzero(&self.space) {
            projections = (projections.iter())
                .flat_map(|x| (self.space.factor_labels(spin)).map(move |s| [&x[..], &[s.m]].concat()))
                .collect();
        }

        (self.energies_a.iter())
            .flat_map(|&(rotation, energy)| {
                projections.iter().map(move |spins| ParticleEigenstate {
                    energy,
                    projection: spins.iter().fold(rotation.m, |sum, &m| sum + m),
                    labels: rotor_labels(rotation, spins.iter().copied()),
                })
            })
            .collect()
    }

    /// Returns the fields of the names in [`Self::channel_states`].
    fn name_fields(&self) -> NameFields {
        let labels = [(self.spins_a, "a"), (self.spins_b, "b")].map(|(spins, rotor)| {
            let spins = spins.nonzero(&self.space).into_iter().map(|x| x.0);

            (["n", "m"].into_iter().chain(spins))
                .map(|x| format!("{x}_{rotor}").into())
                .collect()
        });

        NameFields {
            relative: vec!["l".into(), "m_l".into()],
            labels,
            levels: ["level_a".into(), "level_b".into()],
        }
    }

    /// Returns the factor indices of the exchange partner of the product state with factor
    /// indices `x`, and the phase `(−1)^l`.
    fn exchange_partner(&self, x: &BasisElementIndices) -> (Vec<usize>, f64) {
        let swapped = [
            (self.spins_a.s.index(), self.spins_b.s.index()),
            (self.spins_a.i_a.index(), self.spins_b.i_a.index()),
            (self.spins_a.i_b.index(), self.spins_b.i_b.index()),
            (self.n_a.index(), self.n_b.index()),
        ];

        let mut partner = x.to_vec();
        for (a, b) in swapped {
            partner.swap(a, b);
        }
        let phase = if self.space.label(x, self.l).l_value().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };

        (partner, phase)
    }
}

/// Returns the labels of a rotor in the dressed state `rotation` with the projections `spins` of
/// its nonzero spins.
fn rotor_labels(rotation: DressedRotation, spins: impl IntoIterator<Item = HalfI32>) -> Vec<QuantumNumber> {
    let rotation = [QuantumNumber::from(rotation.n_tilde as i32), rotation.m];

    rotation.into_iter().chain(spins).collect()
}

#[cfg(test)]
mod tests {
    use cc_system::NameForm;
    use spin_algebra::half_integer::HalfU32;
    use spin_algebra::{
        hi32,
        hu32,
    };

    use super::*;

    fn rotor(name: &str, s: HalfU32, i_a: HalfU32, i_b: HalfU32) -> RotorRecipe {
        RotorRecipe {
            name: name.into(),
            s,
            i_a,
            i_b,
        }
    }

    fn spinless_rotor(name: &str) -> RotorRecipe {
        rotor(name, hu32!(0), hu32!(0), hu32!(0))
    }

    fn recipe(rotor_a: RotorRecipe, rotor_b: RotorRecipe, n_max: u32, l_max: u32) -> RotorRotorRecipe {
        RotorRotorRecipe {
            rotor_a,
            rotor_b,
            n_max,
            l: OrbitalRecipe::LMaxProjections(l_max),
        }
    }

    fn push(rotor_a: RotorRecipe, rotor_b: RotorRecipe, n_max: u32, l_max: u32) -> (Arc<FactorSpace>, RotorRotor) {
        let mut space = FactorSpace::new();
        let pair = RotorRotor::push(&mut space, &recipe(rotor_a, rotor_b, n_max, l_max));

        (Arc::new(space), pair)
    }

    /// The rotor Hamiltonian `n² + x (−cos θ)` of a rotor.
    fn stark_hamiltonian(rotor: &Rotor, x: f64) -> FactorOperator {
        rotor.rot.rot_energy() + rotor.rot.stark_effect() * x
    }

    /// Identical rotors of half-integer total spin are fermions, of integer total spin bosons
    /// (CaF: `s = 1/2`, `i_Ca = 0`, `i_F = 1/2`); rotors with different recipes, even with equal
    /// spins, are distinguishable.
    #[test]
    fn test_exchange_symmetry() {
        let half = hu32!(1 / 2);
        let caf = rotor("CaF", half, hu32!(0), half);
        let doublet = rotor("doublet", half, hu32!(0), hu32!(0));
        let symmetry = |a: &RotorRecipe, b: &RotorRecipe| recipe(a.clone(), b.clone(), 0, 0).exchange_symmetry();

        assert_eq!(symmetry(&caf, &caf), ExchangeSymmetry::Bosons);
        assert_eq!(symmetry(&doublet, &doublet), ExchangeSymmetry::Fermions);
        assert_eq!(
            symmetry(&caf, &rotor("SrF", half, hu32!(0), half)),
            ExchangeSymmetry::Distinguishable
        );
        assert_eq!(symmetry(&caf, &doublet), ExchangeSymmetry::Distinguishable);
    }

    /// The Cartesian form `r̂_a · r̂_b − 3 (r̂_a · R̂)(r̂_b · R̂)`, with the scalar products of unit
    /// vectors `â · b̂ = Σ_q (−1)^q C^(1)_q(â) C^(1)_−q(b̂)`. The products of the `R̂` components
    /// run over intermediate partial waves up to `l + 1`, so the basis has `l ≤ 3` and only the
    /// elements with `l, l' ≤ 2` are compared.
    #[test]
    fn test_dipole_dipole() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("a"), 1, 3);
        let basis = space.select_unblocked(|_| true);
        let r_hat = |q: i32| factor_mel!([pair.l], |[l]| harmonic_component(l, 1, q.into()));
        let scalar = |a: &dyn Fn(i32) -> FactorOperator, b: &dyn Fn(i32) -> FactorOperator| {
            let mut sum = Mat::<f64>::zeros(basis.len(), basis.len());
            for q in -1..=1 {
                sum += a(q).tensor(&b(-q)).assemble(&basis) * (-1f64).powi(q);
            }
            sum
        };
        let axis_a = |q| pair.rotor_a.rot.axis(q);
        let axis_b = |q| pair.rotor_b.rot.axis(q);

        let expected = scalar(&axis_a, &axis_b) - 3.0 * scalar(&axis_a, &r_hat) * scalar(&axis_b, &r_hat);
        let dipole_dipole = pair.dipole_dipole().assemble(&basis);

        let kept: Vec<usize> = (0..basis.len()).filter(|&i| basis[(i, pair.l)].l_value() <= 2).collect();
        let mut max_difference: f64 = 0.0;
        for &i in &kept {
            for &j in &kept {
                max_difference = max_difference.max((dipole_dipole[(i, j)] - expected[(i, j)]).abs());
            }
        }
        assert!(dipole_dipole.norm_max() > 0.1);
        assert!(max_difference < 1e-14, "max difference {max_difference:e}");
    }

    /// The dressed operator equals `Tᵀ O T` with `O` the undressed operator in the full product
    /// basis and `T = U_a ⊗ U_b ⊗ I` built from the dressing matrices of distinguishable rotors in
    /// different fields.
    #[test]
    fn test_dressed_operator() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("b"), 2, 1);
        let dressed = pair.dressed(
            &space,
            &stark_hamiltonian(&pair.rotor_a, 0.8),
            Some(&stark_hamiltonian(&pair.rotor_b, 0.2)),
            1,
        );
        let undressed_basis = space.select_unblocked(|_| true);
        let dressed_basis = dressed.space().select_unblocked(|_| true);
        assert_eq!((undressed_basis.len(), dressed_basis.len()), (324, 64));

        let (u_a, u_b) = (dressed.transform_a.to_matrix(), dressed.transform_b.to_matrix());
        assert!((&u_a - &u_b).norm_max() > 0.1);
        let (n_a, n_b, l) = (pair.rotor_a.rot.n.index(), pair.rotor_b.rot.n.index(), pair.l.index());
        let undressed: Vec<_> = undressed_basis.elements().collect();
        let transform = Mat::from_fn(undressed.len(), dressed_basis.len(), |i, k| {
            let (x, y) = (undressed[i], dressed_basis.element(k));
            if x[l] == y[l] {
                u_a[(x[n_a], y[n_a])] * u_b[(x[n_b], y[n_b])]
            } else {
                0.0
            }
        });

        let operator = pair.dipole_dipole();
        let expected = transform.transpose() * operator.assemble(&undressed_basis) * &transform;
        let actual = dressed.operator(&operator).assemble(&dressed_basis);

        assert!(actual.norm_max() > 0.1);
        assert!((actual - expected).norm_max() < 1e-14);
    }

    /// Identical spinless rotors are bosons. With 4 dressed states per rotor (`ñ ≤ 1`) and
    /// `l ≤ 1`, the exchange-symmetric states are `10` for `l = 0` and `6` for each of the 3
    /// states of `l = 1`, 28 in total, the antisymmetric ones `6 + 3 · 10 = 36`. The dipole–dipole
    /// operator commutes with the exchange, so with both symmetries kept it doesn't couple them.
    #[test]
    fn test_symmetrised_states() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("a"), 2, 1);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
        assert_eq!(dressed.transform_a.to_matrix(), dressed.transform_b.to_matrix());
        let basis = dressed.space().select_unblocked(|_| true);

        let states = dressed.symmetrised_states(&basis);
        assert_eq!(states.len(), 28);
        assert!(states.iter().all(|x| x.label.sign == 1));

        let all_states = basis.symmetrised_states(|x| dressed.exchange_partner(x));
        let symmetrised = basis.transformed(all_states, |x| x.sign == 1);
        let blocks = symmetrised.blocks();
        let (antisymmetric, symmetric) = (&blocks[0], &blocks[1]);
        assert_eq!((antisymmetric.len(), symmetric.len()), (36, 28));

        let matrix = dressed.operator(&pair.dipole_dipole()).assemble_transformed(&symmetrised);
        assert!(matrix.norm_max() > 0.1);
        for i in 0..antisymmetric.len() {
            for j in 0..symmetric.len() {
                let (i, j) = (antisymmetric.offset() + i, symmetric.offset() + j);
                assert!(matrix[(i, j)].abs() < 1e-14, "i = {i}, j = {j}");
            }
        }
    }

    /// Identical rotors with `s = 1/2` are fermions: 8 dressed states per rotor (`ñ ≤ 1`, two spin
    /// states) and `l ≤ 1` give the antisymmetric states `28` for `l = 0` and `36` for each of the
    /// 3 states of `l = 1`, 136 in total.
    #[test]
    fn test_symmetrised_states_fermions() {
        let doublet = rotor("doublet", hu32!(1 / 2), hu32!(0), hu32!(0));
        let (space, pair) = push(doublet.clone(), doublet, 2, 1);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
        let basis = dressed.space().select_unblocked(|_| true);

        let states = dressed.symmetrised_states(&basis);
        assert_eq!(states.len(), 136);
        assert!(states.iter().all(|x| x.label.sign == -1));
    }

    /// In every channel of two bosons the product with the states of the rotors in the order of the
    /// name has a positive coefficient, and the exchanged product has the sign `(−1)^l`.
    #[test]
    fn test_channel_states() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("a"), 2, 1);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
        let basis = dressed.space().select_unblocked(|_| true);
        let basis = basis.transformed(dressed.symmetrised_states(&basis), |s| basis[(s.state, dressed.l)].l_value());

        let ChannelStates { blocks, names } = dressed.channel_states(&basis);
        assert_eq!(names.fields(NameForm::Labels).join(" "), "l m_l n_a m_a n_b m_b");
        assert_eq!(names.names().len(), 28);

        let mut signs = vec![];
        for (block, u) in basis.blocks().iter().zip(&blocks) {
            for (i, state) in block.states().iter().enumerate() {
                assert_eq!(u.col(i).norm_l1(), 1.0);
                signs.push(u[(i, i)]);

                let name = &names.names()[block.offset() + i];
                let [a, b] = name.particles.each_ref().map(|x| &x.labels);
                for &(index, coef) in &state.terms {
                    let x = &basis.elements()[index];
                    let l = dressed.space().label(x, dressed.l);
                    let labels = [dressed.n_a, dressed.n_b].map(|n| {
                        let rotation = dressed.space().label(x, n);
                        vec![(rotation.n_tilde as i32).into(), rotation.m]
                    });
                    let expected = if labels.each_ref() == [a, b] {
                        1
                    } else {
                        (-1_i32).pow(l.l_value())
                    };

                    assert_eq!(name.relative, [(l.l_value() as i32).into(), l.m]);
                    assert!(labels.each_ref() == [a, b] || labels.each_ref() == [b, a], "{name:?}");
                    assert_eq!((u[(i, i)] * coef).signum(), f64::from(expected), "{name:?}");
                }
            }
        }
        // the order of the labels is not the one of the states in the space
        assert!(signs.contains(&1.0) && signs.contains(&-1.0));

        // the Stark effect puts `(1, ±1)` below `(1, 0)`
        let expected = [[0, 0], [1, -1], [1, 1], [1, 0]].map(|x| x.map(QuantumNumber::from));
        for x in names.names().iter().flat_map(|x| &x.particles) {
            assert_eq!(x.labels, expected[x.level as usize], "level {}", x.level);
        }
    }

    /// Nonzero spins add their projections to the names, and each of their states has its own
    /// level, by the total projection of the rotor.
    #[test]
    fn test_channel_states_spins() {
        let doublet = rotor("doublet", hu32!(1 / 2), hu32!(0), hu32!(0));
        let (space, pair) = push(doublet.clone(), doublet, 2, 0);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
        let basis = dressed.space().select_unblocked(|_| true);
        let basis = basis.transformed(dressed.symmetrised_states(&basis), |_| 0);

        let names = dressed.channel_states(&basis).names;
        assert_eq!(names.fields(NameForm::Labels).join(" "), "l m_l n_a m_a m_s_a n_b m_b m_s_b");
        // fermions with `l = 0`: pairs of different states out of 8
        assert_eq!(names.names().len(), 28);

        let (down, up) = (hi32!(-1 / 2), hi32!(1 / 2));
        let expected = [
            (0, 0, down),
            (0, 0, up),
            (1, -1, down),
            (1, -1, up),
            (1, 1, down),
            (1, 1, up),
            (1, 0, down),
            (1, 0, up),
        ];
        for x in names.names().iter().flat_map(|x| &x.particles) {
            let (n, m, m_s) = expected[x.level as usize];
            assert_eq!(x.labels, [n.into(), m.into(), m_s], "level {}", x.level);
        }
    }

    /// The dressed projection is the sum of the projections of the labels (the spins have none),
    /// and the dressed dipole–dipole operator conserves it.
    #[test]
    fn test_dressed_projection() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("a"), 2, 2);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
        let space = dressed.space();
        let expected = |x| space.label(x, dressed.n_a).m + space.label(x, dressed.n_b).m + space.label(x, dressed.l).m;

        let basis = space.select(|_| true, |x| dressed.projection(x));
        let keys: Vec<HalfI32> = basis.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, (-4..=4).map(HalfI32::from).collect::<Vec<_>>());
        for block in basis.blocks() {
            for x in block.elements() {
                assert_eq!(expected(x), *block.key(), "{x:?}");
            }
        }

        let matrix = dressed.operator(&pair.dipole_dipole()).assemble(&basis);
        for (i, x) in basis.elements().enumerate() {
            for (j, y) in basis.elements().enumerate() {
                if expected(x) != expected(y) {
                    assert!(matrix[(i, j)].abs() < 1e-14, "i = {i}, j = {j}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "exchange symmetrisation of distinguishable rotors")]
    fn test_symmetrised_states_distinguishable() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("b"), 1, 0);
        let hamiltonian_b = stark_hamiltonian(&pair.rotor_b, 0.8);
        let dressed = pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), Some(&hamiltonian_b), 1);
        let basis = dressed.space().select_unblocked(|_| true);

        dressed.symmetrised_states(&basis);
    }

    #[test]
    #[should_panic(expected = "rotor b of distinguishable rotors dressed without its Hamiltonian")]
    fn test_dressed_distinguishable_without_hamiltonian_b() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("b"), 1, 0);

        pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), None, 1);
    }

    #[test]
    #[should_panic(expected = "separate Hamiltonian of rotor b of identical rotors")]
    fn test_dressed_identical_with_hamiltonian_b() {
        let (space, pair) = push(spinless_rotor("a"), spinless_rotor("a"), 1, 0);
        let hamiltonian_b = stark_hamiltonian(&pair.rotor_b, 0.8);

        pair.dressed(&space, &stark_hamiltonian(&pair.rotor_a, 0.8), Some(&hamiltonian_b), 1);
    }
}
