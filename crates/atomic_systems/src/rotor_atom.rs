//! A diatomic rotor and an atom, with the rotor rotation `n` and the orbital angular momentum `l`
//! coupled to the total rotation `|(n l) N M_N⟩`, as factors of a [`FactorSpace`].
//!
//! [`RotorAtom::push`] pushes the factors
//!
//! ```text
//! |s_r m⟩|s m⟩|i m⟩|i_ra m⟩|i_rb m⟩|(n l) N M_N⟩
//! ```
//!
//! of the rotor electronic spin `s_r`, the atom spins `s`, `i`, the nuclear spins `i_ra`, `i_rb` of
//! the rotor atoms and the total rotation ([`TRAMRecipe`]). Its methods give the operators of the
//! internal structure and the angular parts of the interaction, without coupling constants or
//! radial curves.

use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    FactorId,
    FactorSpace,
    ProductLabels,
};
use hilbert_space::operator::Braket;
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};
use serde::Deserialize;
use spin_algebra::angular::Angular;
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::ops::{
    dot_product_separation,
    red_first_subsystem_mel_factor,
    red_reduced_harmonics_mel,
    red_second_subsystem_mel_factor,
    red_spin_mel,
    tensor_product_separation,
    wigner_eckart_dot_product_factor,
    wigner_eckart_factor,
};
use spin_algebra::{
    Spin,
    SpinLike,
    SpinMagLike,
    get_spin_basis,
    spin,
};

use crate::atom::{
    AtomRecipe,
    AtomStructure,
    UncoupledAtom,
};
use crate::diatom::Atom;
use crate::operator_mel::spin_sum_projection_uncoupled;
use crate::tram::{
    AngularCoupled,
    TRAMRecipe,
};

/// The spins of a diatomic rotor.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorRecipe {
    /// name of the rotor
    #[schemars(length(min = 1))]
    pub name: Box<str>,

    /// spin of the rotor
    #[schemars(with = "crate::HalfU32Scheme")]
    pub s: HalfU32,

    /// nuclear spin of the first atom
    #[schemars(with = "crate::HalfU32Scheme")]
    pub i_a: HalfU32,

    /// nuclear spin of the second atom
    #[schemars(with = "crate::HalfU32Scheme")]
    pub i_b: HalfU32,
}

/// A rotor, an atom and their total rotation.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorAtomRecipe {
    pub rotor: RotorRecipe,
    pub atom: AtomRecipe,
    pub tram: TRAMRecipe,
}

/// The spins of a rotor in the uncoupled states `|s_r m⟩|i_ra m⟩|i_rb m⟩`.
///
/// The nuclei are those of the rotor atoms [`Atom::A`] and [`Atom::B`].
#[derive(Debug, Clone, Copy)]
pub struct Rotor {
    pub s: FactorId<Spin>,
    pub i_a: FactorId<Spin>,
    pub i_b: FactorId<Spin>,
}

impl Rotor {
    /// Returns the nuclear spin of `atom`.
    pub fn i(&self, atom: Atom) -> FactorId<Spin> {
        match atom {
            Atom::A => self.i_a,
            Atom::B => self.i_b,
        }
    }

    /// Returns the projection `m_s + m_ia + m_ib` of the rotor spins in the product state `labels`.
    pub fn projection(&self, labels: ProductLabels) -> HalfI32 {
        labels[self.s].m + labels[self.i_a].m + labels[self.i_b].m
    }

    /// Returns the hyperfine operator `s_r · i` of the nucleus of `atom`.
    pub fn hifi(&self, atom: Atom) -> FactorOperator {
        self.spin_pair(atom).hifi()
    }

    /// Returns the electronic Zeeman operator `−s_rz`.
    pub fn zeeman_e(&self) -> FactorOperator {
        factor_diag_mel!([self.s], |[s]| -s.m.value())
    }

    /// Returns the nuclear Zeeman operator `−i_z` of the nucleus of `atom`.
    pub fn zeeman_n(&self, atom: Atom) -> FactorOperator {
        self.spin_pair(atom).zeeman_n()
    }

    /// Returns the electronic spin and the nuclear spin of `atom` as an uncoupled atom.
    fn spin_pair(&self, atom: Atom) -> UncoupledAtom {
        UncoupledAtom {
            s: self.s,
            i: self.i(atom),
        }
    }
}

/// A rotor and an atom in the states `|s_r m⟩|s m⟩|i m⟩|i_ra m⟩|i_rb m⟩|(n l) N M_N⟩`.
#[derive(Debug, Clone, Copy)]
pub struct RotorAtom {
    pub rotor: Rotor,
    pub atom: UncoupledAtom,
    pub tram: FactorId<AngularCoupled>,
}

impl RotorAtom {
    /// Pushes the factors of `recipe` into `space`.
    pub fn push(space: &mut FactorSpace, recipe: &RotorAtomRecipe) -> Self {
        let s_r = space.push_factor(get_spin_basis(recipe.rotor.s));
        let atom = UncoupledAtom::push(space, &recipe.atom);
        let i_a = space.push_factor(get_spin_basis(recipe.rotor.i_a));
        let i_b = space.push_factor(get_spin_basis(recipe.rotor.i_b));
        let tram = space.push_factor(recipe.tram.basis());

        Self {
            rotor: Rotor { s: s_r, i_a, i_b },
            atom,
            tram,
        }
    }

    /// Returns the total projection, of the spins and `N`, in the product state `labels`.
    pub fn projection(&self, labels: ProductLabels) -> HalfI32 {
        self.rotor.projection(labels) + self.atom.projection(labels) + labels[self.tram].m()
    }

    /// Returns the orbital angular momentum `l` in the product state `labels`.
    pub fn l(&self, labels: ProductLabels) -> u32 {
        labels[self.tram].pair.1
    }

    /// Returns the rotational energy operator `n²`.
    pub fn rot_energy(&self) -> FactorOperator {
        factor_diag_mel!([self.tram], |[tram]| Angular::new(tram.pair.0, 0).squared())
    }

    /// Returns the centrifugal distortion operator `−n⁴`.
    pub fn rot_energy_distortion(&self) -> FactorOperator {
        factor_diag_mel!([self.tram], |[tram]| -Angular::new(tram.pair.0, 0).squared().powi(2))
    }

    /// Returns the electron spin–rotation operator `s_r · n`.
    pub fn spin_e_rot(&self) -> FactorOperator {
        spin_rot(self.rotor.s, self.tram)
    }

    /// Returns the nuclear spin–rotation operator `i · n` of the nucleus of `atom`.
    pub fn spin_n_rot(&self, atom: Atom) -> FactorOperator {
        spin_rot(self.rotor.i(atom), self.tram)
    }

    /// Returns the anisotropic hyperfine operator `(√6/3) [s_r ⊗ i]^(2) · C^(2)(r̂)` of the nucleus
    /// of `atom`, with `r̂` the rotor axis.
    pub fn aniso_hifi(&self, atom: Atom) -> FactorOperator {
        let (s, i, tram) = (self.rotor.s, self.rotor.i(atom), self.tram);

        factor_mel!([s, i, tram], |[s, i, tram]| {
            if tram.bra.pair.1 != tram.ket.pair.1 {
                return 0.0;
            }

            let tram_mag = tram.map(|x| x.as_spin_pair_mag());
            f64::sqrt(6.0) / 3.0
                * dot_product_separation(
                    combined_projection(s, i),
                    tram,
                    2,
                    |q| rank_two_spin_product(s, i, q),
                    |q| {
                        wigner_eckart_factor(tram, spin!(2, q))
                            * red_first_subsystem_mel_factor(tram_mag, 2)
                            * red_reduced_harmonics_mel(tram_mag.map(|x| x.pair.0), 2)
                    },
                )
        })
    }

    /// Returns the angular part `P_S P_λ(r̂ · R̂)` of the Legendre component `λ` of the potential of
    /// total electronic spin `s_tot`: the projector `P_S` on the states with total spin
    /// `(s_r s) S = s_tot` and the Legendre polynomial of the angle between the rotor axis `r̂` and
    /// the rotor–atom axis `R̂`.
    pub fn pes_legendre_component(&self, lambda: u32, s_tot: HalfU32) -> FactorOperator {
        factor_mel!([self.rotor.s, self.atom.s, self.tram], |[s_r, s, tram]| {
            spin_sum_projection_uncoupled(s_r, s, s_tot)
                * wigner_eckart_dot_product_factor(tram, lambda)
                * red_reduced_harmonics_mel(tram.map(|x| x.pair.0), lambda)
                * red_reduced_harmonics_mel(tram.map(|x| x.pair.1), lambda)
        })
    }

    /// Returns the second-order spin–orbit operator `√6 [s_r ⊗ s]^(2) · C^(2)(R̂)`, the angular part
    /// of the spin–spin dipole interaction between the rotor and the atom.
    pub fn second_order_so(&self) -> FactorOperator {
        factor_mel!([self.rotor.s, self.atom.s, self.tram], |[s_r, s, tram]| {
            if tram.bra.pair.0 != tram.ket.pair.0 {
                return 0.0;
            }

            let tram_mag = tram.map(|x| x.as_spin_pair_mag());
            f64::sqrt(6.0)
                * dot_product_separation(
                    combined_projection(s_r, s),
                    tram,
                    2,
                    |q| rank_two_spin_product(s_r, s, q),
                    |q| {
                        wigner_eckart_factor(tram, spin!(2, q))
                            * red_second_subsystem_mel_factor(tram_mag, 2)
                            * red_reduced_harmonics_mel(tram_mag.map(|x| x.pair.1), 2)
                    },
                )
        })
    }
}

/// Returns the spin `s_1 + s_2` with projection `m_1 + m_2`, which carries the projections of two
/// uncoupled spins through [`dot_product_separation`].
fn combined_projection(s_1: Braket<Spin>, s_2: Braket<Spin>) -> Braket<Spin> {
    Braket {
        bra: spin!(s_1.bra.s + s_2.bra.s, s_1.bra.m + s_2.bra.m),
        ket: spin!(s_1.ket.s + s_2.ket.s, s_1.ket.m + s_2.ket.m),
    }
}

/// Returns the element of the component `q` of `[s_1 ⊗ s_2]^(2)` between uncoupled spins.
fn rank_two_spin_product(s_1: Braket<Spin>, s_2: Braket<Spin>, q: HalfI32) -> f64 {
    tensor_product_separation(
        s_1,
        s_2,
        1,
        1,
        spin!(2, q),
        |q| wigner_eckart_factor(s_1, spin!(1, q)) * red_spin_mel(s_1.bra),
        |q| wigner_eckart_factor(s_2, spin!(1, q)) * red_spin_mel(s_2.bra),
    )
}

/// Returns `s · n` of the spin `s` and the rotor rotation `n` in the factor `tram`.
fn spin_rot(s: FactorId<Spin>, tram: FactorId<AngularCoupled>) -> FactorOperator {
    factor_mel!([s, tram], |[s, tram]| {
        if tram.bra.pair != tram.ket.pair {
            return 0.0;
        }

        let tram_mag = tram.map(|x| x.as_spin_pair_mag());
        dot_product_separation(
            s,
            tram,
            1,
            |q| wigner_eckart_factor(s, spin!(1, q)) * red_spin_mel(s.bra),
            |q| {
                wigner_eckart_factor(tram, spin!(1, q))
                    * red_first_subsystem_mel_factor(tram_mag, 1)
                    * red_spin_mel(tram_mag.bra.pair.0)
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cc_math_utils::assert_approx_eq;
    use hilbert_space::factor_space::Basis;
    use hilbert_space::faer::{
        Mat,
        Side,
    };
    use spin_algebra::{
        hi32,
        hu32,
    };

    use super::*;
    use crate::Parity;
    use crate::tram::TotalRotationRecipe;

    fn recipe(i_b: HalfU32, atom_i: HalfU32, n_max: u32, l_max: Option<u32>) -> RotorAtomRecipe {
        RotorAtomRecipe {
            rotor: RotorRecipe {
                name: "rotor".into(),
                s: hu32!(1 / 2),
                i_a: hu32!(1 / 2),
                i_b,
            },
            atom: AtomRecipe {
                name: "atom".into(),
                s: hu32!(1 / 2),
                i: atom_i,
            },
            tram: TRAMRecipe {
                n_max,
                l_max,
                n_tot: TotalRotationRecipe::UpToAllProjections(1),
                parity: Parity::All,
            },
        }
    }

    /// The rotor with `i_b = 0`, the atom with `i = 0` and `l = 0`, so `n ≤ 1`, `N = n`: the
    /// states of `n = 0` and `n = 1` with all spin projections.
    fn rotation_basis() -> (RotorAtom, Basis<()>) {
        let mut space = FactorSpace::new();
        let rotor_atom = RotorAtom::push(&mut space, &recipe(hu32!(0), hu32!(0), 1, Some(0)));
        let basis = Arc::new(space).select_unblocked(|_| true);

        (rotor_atom, basis)
    }

    fn eigenvalues(matrix: Mat<f64>) -> Vec<f64> {
        let mut eigenvalues = matrix
            .self_adjoint_eigenvalues(Side::Lower)
            .expect("the matrix is diagonalised");
        eigenvalues.sort_by(f64::total_cmp);

        eigenvalues
    }

    /// `count` copies of `value` for each `(count, value)`.
    fn repeated(values: &[(usize, f64)]) -> Vec<f64> {
        values
            .iter()
            .flat_map(|&(count, value)| std::iter::repeat_n(value, count))
            .collect()
    }

    #[test]
    fn test_states() {
        let mut space = FactorSpace::new();
        let rotor_atom = RotorAtom::push(&mut space, &recipe(hu32!(1), hu32!(1 / 2), 1, None));
        let m = hi32!(1);
        let basis = Arc::new(space).select(|x| rotor_atom.projection(x) == m, |x| rotor_atom.l(x));

        let keys: Vec<u32> = basis.blocks().iter().map(|b| *b.key()).collect();
        assert_eq!(keys, vec![0, 1, 2]);
        for i in 0..basis.len() {
            let spins = [
                rotor_atom.rotor.s,
                rotor_atom.atom.s,
                rotor_atom.atom.i,
                rotor_atom.rotor.i_a,
                rotor_atom.rotor.i_b,
            ];
            let spin_m = spins.into_iter().map(|s| basis[(i, s)].m).fold(hi32!(0), |sum, m| sum + m);

            assert_eq!(spin_m + basis[(i, rotor_atom.tram)].m(), m);
        }
        assert_eq!(basis[(0, rotor_atom.tram)], spin!((0, 0), 0, 0));
    }

    /// `n² = n(n + 1)`: 0 for the 8 states of `n = 0`, 2 for the 24 of `n = 1`.
    #[test]
    fn test_rot_energy() {
        let (rotor_atom, basis) = rotation_basis();

        assert_approx_eq!(
            iter => eigenvalues(rotor_atom.rot_energy().assemble(&basis)),
            repeated(&[(8, 0.0), (24, 2.0)]),
            1e-14
        );
        assert_approx_eq!(
            iter => eigenvalues(rotor_atom.rot_energy_distortion().assemble(&basis)),
            repeated(&[(24, -4.0), (8, 0.0)]),
            1e-14
        );
    }

    /// `j · n = [J(J + 1) − n(n + 1) − j(j + 1)] / 2` for `j = 1/2`, `n = 1`: −1 for `J = 1/2`
    /// (8 states), 1/2 for `J = 3/2` (16 states), 0 for `n = 0` (8 states); zero for `i_b = 0`.
    #[test]
    fn test_spin_rotation() {
        let (rotor_atom, basis) = rotation_basis();
        let expected = repeated(&[(8, -1.0), (8, 0.0), (16, 0.5)]);

        assert_approx_eq!(iter => eigenvalues(rotor_atom.spin_e_rot().assemble(&basis)), expected.clone(), 1e-14);
        assert_approx_eq!(iter => eigenvalues(rotor_atom.spin_n_rot(Atom::A).assemble(&basis)), expected, 1e-14);
        assert!(rotor_atom.spin_n_rot(Atom::B).assemble(&basis).norm_max() == 0.0);
    }

    /// `P_0 = 1`, so the `λ = 0` components are the projectors on `S = 0` (8 states) and `S = 1`
    /// (24 states), and they add up to the identity.
    #[test]
    fn test_pes_isotropic_component() {
        let (rotor_atom, basis) = rotation_basis();
        let singlet = rotor_atom.pes_legendre_component(0, hu32!(0)).assemble(&basis);
        let triplet = rotor_atom.pes_legendre_component(0, hu32!(1)).assemble(&basis);

        assert_approx_eq!(iter => eigenvalues(singlet.clone()), repeated(&[(24, 0.0), (8, 1.0)]), 1e-14);
        assert_approx_eq!(iter => eigenvalues(triplet.clone()), repeated(&[(8, 0.0), (24, 1.0)]), 1e-14);
        assert!((singlet + triplet - Mat::<f64>::identity(basis.len(), basis.len())).norm_max() < 1e-15);
    }

    /// Agreement with the operators of `rotor_atom_basis` in the same states.
    mod previous_operators {
        use cc_system::Operator;
        use cc_system::orbital_basis::OrbitalParity;
        use cc_system::parameters::Parameters;
        use hilbert_space::space::SpaceBasis;
        use unit_systems::quantities::Scalar;
        use unit_systems::quantities::phys_quantities::{
            Energy,
            MagneticDipole,
            MagneticField,
        };

        use super::*;
        use crate::rotor_atom_basis::{
            TRAMRotorAtomBasis,
            TRAMRotorAtomBasisRecipe,
        };

        #[derive(Clone, cc_system::Parameters)]
        struct Params {
            c: Scalar<Energy>,
            b_field: Scalar<MagneticField>,
            g: Scalar<MagneticDipole>,
        }

        fn assert_same(new: FactorOperator, basis: &Basis<()>, old: Operator) {
            let new = new.assemble(basis);
            assert_eq!((new.nrows(), new.ncols()), (old.nrows(), old.ncols()));
            for i in 0..new.nrows() {
                for j in 0..new.ncols() {
                    assert!(
                        (new[(i, j)] - old[(i, j)]).abs() <= 1e-15,
                        "element ({i}, {j}): {} vs {}",
                        new[(i, j)],
                        old[(i, j)]
                    );
                }
            }
        }

        #[test]
        fn test_operators() {
            let recipe = recipe(hu32!(1), hu32!(1 / 2), 1, None);
            let m = hi32!(1);

            let mut space = FactorSpace::new();
            let new = RotorAtom::push(&mut space, &recipe);
            let basis = Arc::new(space).select_unblocked(|x| new.projection(x) == m);

            let old_recipe = TRAMRotorAtomBasisRecipe {
                rotor: recipe.rotor.clone(),
                atom: recipe.atom.clone(),
                tram: recipe.tram.clone(),
                projection: None,
                l_parity: OrbitalParity::All,
            };
            let mut old_space = SpaceBasis::default();
            let old = TRAMRotorAtomBasis::new(&old_recipe, &mut old_space);
            let elements = old_space.get_filtered_basis(
                old.filter(|((s_r, i_ra, i_rb), (s, i), tram)| s_r.m + i_ra.m + i_rb.m + s.m + i.m + tram.m() == m),
            );
            let e = elements.as_ref();
            assert!(basis.len() > 50);

            let ids = Params::ids();
            let cases = [
                (new.atom.hifi(), (old.atom.hifi(ids.c).operator)(e)),
                (new.atom.zeeman_e(), (old.atom.zeeman_e(ids.b_field, ids.g).operator)(e)),
                (new.atom.zeeman_n(), (old.atom.zeeman_n(ids.b_field, ids.g).operator)(e)),
                (new.rotor.hifi(Atom::A), (old.rotor_a.hifi(ids.c).operator)(e)),
                (new.rotor.hifi(Atom::B), (old.rotor_b.hifi(ids.c).operator)(e)),
                (new.rotor.zeeman_e(), (old.rotor_a.zeeman_e(ids.b_field, ids.g).operator)(e)),
                (
                    new.rotor.zeeman_n(Atom::A),
                    (old.rotor_a.zeeman_n(ids.b_field, ids.g).operator)(e),
                ),
                (
                    new.rotor.zeeman_n(Atom::B),
                    (old.rotor_b.zeeman_n(ids.b_field, ids.g).operator)(e),
                ),
                (new.rot_energy(), (old.rot_energy(ids.c).operator)(e)),
                (new.rot_energy_distortion(), (old.rot_energy_distortion(ids.c).operator)(e)),
                (new.spin_e_rot(), (old.spin_e_rot(ids.c).operator)(e)),
                (new.spin_n_rot(Atom::A), (old.spin_n_a_rot(ids.c).operator)(e)),
                (new.spin_n_rot(Atom::B), (old.spin_n_b_rot(ids.c).operator)(e)),
                (new.aniso_hifi(Atom::A), (old.aniso_hifi_a(ids.c).operator)(e)),
                (new.aniso_hifi(Atom::B), (old.aniso_hifi_b(ids.c).operator)(e)),
                (new.second_order_so(), old.second_order_so()(e)),
            ];
            for (new, old) in cases {
                assert_same(new, &basis, old);
            }

            for lambda in 0..=2 {
                for s_tot in [hu32!(0), hu32!(1)] {
                    assert_same(
                        new.pes_legendre_component(lambda, s_tot),
                        &basis,
                        old.pes_polarization_legendre_component(lambda, s_tot)(e),
                    );
                }
            }
        }
    }
}
