use std::collections::HashMap;
use std::f64;

use cc_calculations::calculations::adiabats::{AdiabatsCalc, adiabats_calc_mods};
use cc_calculations::calculations::dependence::DependenceCalc;
use cc_calculations::calculations::levels::EnergyLevelsCalc;
use cc_calculations::calculations::modifications::{ModifyRegistry, ScalarParamMod};
use cc_calculations::calculations::scattering::{ScatteringCalc, scattering_calc_mods};
use cc_calculations::modify_recipe;
use cc_problems::atomic_systems::IdenticalParticle;
use cc_problems::atomic_systems::atom_operators::CouplingSpec;
use cc_problems::atomic_systems::interactions::pec::PecSpec;
use cc_problems::cc_system;
use cc_problems::cc_system::hamiltonian_spec::{
    DynOperatorSpec,
    DynPotentialSpec,
    HamiltonianSpec,
};
use cc_problems::cc_system::orbital_basis::{
    OrbitalBasisElements,
    OrbitalParity,
};
use cc_problems::cc_system::parameters::Parameters;
use cc_problems::coupled_chan::DynInteraction;
use cc_problems::coupled_chan::dispersion::PowerLaw;
use cc_problems::hilbert_space::operator::{Braket, kron_delta};
use cc_problems::hilbert_space::space::{
    BasisElementsRef,
    SpaceBasis,
    SpaceElement,
    SubspaceBasisOf,
};
use cc_problems::hilbert_space::{
    operator_mel,
};
use cc_problems::spin_algebra::ops::{
    dot_product_separation, red_reduced_harmonics_mel, tensor_product_separation, wigner_eckart_factor,
};
use cc_problems::spin_algebra::{
    ExchangeSymmetry, Spin, SpinLike, SpinMagLike, SpinPairMag, SpinType, get_spin_basis, hu32, spin
};
use cc_problems::unit_systems::quantities::Scalar;
use cc_problems::unit_systems::quantities::phys_quantities::{
    ElectricDipole,
    ElectricField,
};
use cc_problems::unit_systems::{
    atomic_units,
    units_converter,
};
use cc_system::hamiltonian_spec::{
    OperatorSpec,
    PotentialSpec,
};
use cc_system::orbital_basis::{
    OrbitalBasis,
};
use cc_system::parameters::{
    ParamIds,
    ParameterRegistry,
    TypedParamId,
};
use cc_system::{
    Operator,
    param_ids,
};

use cc_calculations::calculations::DynCalc;
use cc_calculations::calculations::hamiltonian_terms::hamiltonian_terms_calc;
use cc_problems::cc_calculations::problems::Problem;

use crate::calculations::{ReactiveScatteringCalc, reactive_scattering_calc_mods};
use crate::molecule_shielding::{MoleculeShieldingBasisRecipe, MoleculeShieldingParams, molecule_shielding_basis_mods, molecule_shielding_params_mods};

pub fn molecule_shielding_levels_scan() -> Box<dyn DynCalc<MoleculeShieldingProblemUncoupled>> {
    let levels_calc = EnergyLevelsCalc::default();

    let ids = MoleculeShieldingParams::ids();
    let registry = ModifyRegistry::from([
        ("magnetic_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.b_field))),
        ("electric_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.e_field))),
    ]);
    Box::new(DependenceCalc::new(levels_calc, registry))
}

pub fn molecule_shielding_adiabats_scan() -> Box<dyn DynCalc<MoleculeShieldingProblemUncoupled>> {
    let ids = MoleculeShieldingParams::ids();
    let adiabats_calc = AdiabatsCalc::new(ids.red_mass);

    let registry = adiabats_calc_mods();
    Box::new(DependenceCalc::new(adiabats_calc, registry))
}

pub fn molecule_shielding_scattering_scan() -> Box<dyn DynCalc<MoleculeShieldingProblemUncoupled>> {
    let ids = MoleculeShieldingParams::ids();
    let scattering_calc = ScatteringCalc::new(ids.red_mass);

    let registry = molecule_shielding_basis_mods()
        .extend(molecule_shielding_params_mods())
        .extend(scattering_calc_mods());
    Box::new(DependenceCalc::new(scattering_calc, registry))
}

pub fn molecule_shielding_reactive_scattering() -> Box<dyn DynCalc<MoleculeShieldingProblemUncoupled>> {
    let ids = MoleculeShieldingParams::ids();
    let scattering_calc = ReactiveScatteringCalc::new(ids.red_mass);

    let registry = molecule_shielding_basis_mods()
        .extend(molecule_shielding_params_mods())
        .extend(reactive_scattering_calc_mods());

    Box::new(DependenceCalc::new(scattering_calc, registry))
}

#[derive(Default)]
pub struct MoleculeShieldingProblemUncoupled {
    pub calculations: HashMap<Box<str>, Box<dyn DynCalc<Self>>>,
}

impl MoleculeShieldingProblemUncoupled {
    pub fn new() -> Self {
        let mut calculations: HashMap<Box<str>, Box<dyn DynCalc<Self>>> = HashMap::default();
        calculations.extend([
            ("hamiltonian terms".into(), hamiltonian_terms_calc()),
            ("levels scan".into(), molecule_shielding_levels_scan()),
            ("adiabats scan".into(), molecule_shielding_adiabats_scan()),
            ("scattering scan".into(), molecule_shielding_scattering_scan()),
            ("reactive scattering scan".into(), molecule_shielding_reactive_scattering()),
        ]);

        Self { calculations }
    }
}

impl Problem for MoleculeShieldingProblemUncoupled {
    type BasisRecipe = MoleculeShieldingBasisRecipe;
    type Params = MoleculeShieldingParams;

    const NAME: &str = "molecule shielding uncoupled";

    const DESCRIPTION: &str = "Molecule shielding in external magnetic and electric field";

    fn build(basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> HamiltonianSpec {
        let ids = Self::Params::ids();

        let mut basis = SpaceBasis::default();
        let n: Vec<Spin> = (0..=basis_recipe.molecule.rotation.n_max)
            .flat_map(|n| get_spin_basis(n))
            .collect();
        let n1_id = basis.push_subspace(SubspaceBasisOf::new(n.clone()));
        let n2_id = basis.push_subspace(SubspaceBasisOf::new(n));
        let l = OrbitalBasis::new(basis_recipe.l, &mut basis);

        if let IdenticalParticle::Boson = basis_recipe.identical { } else {
            panic!()
        }

        let homonuclear_filter = |x: SpaceElement| {
            let n1 = x[n1_id];
            let n2 = x[n2_id];
            let l = x[l.l];

            if n1.s < n2.s || (n1.s == n2.s && n1.m <= n2.m) {
                l.l_value() & 1 == 0
            } else {
                l.l_value() & 1 == 1
            }
        };

        let projection_filter = |x: SpaceElement| {
            if let Some(proj) = basis_recipe.projection {
                let n1 = x[n1_id];
                let n2 = x[n2_id];
                let l = x[l.l];

                n1.m() + n2.m() + l.m() == proj
            } else {
                true
            }
        };
        let l_filter = |x: SpaceElement| match basis_recipe.l_parity {
            OrbitalParity::All => true,
            OrbitalParity::Even => x[l.l].l_value().is_multiple_of(2),
            OrbitalParity::Odd => !x[l.l].l_value().is_multiple_of(2),
        };

        let elements = basis.get_filtered_basis(|x| homonuclear_filter(x) && projection_filter(x) && l_filter(x));
        let elements = OrbitalBasisElements::from_orbital(elements, &l);

        let mut hamiltonian_spec = HamiltonianSpec::new(elements);

        hamiltonian_spec.add_operators(vec![
            (
                "rotor.energy",
                DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_const, move |b| {
                    operator_mel!(b, [n1_id, n2_id], |[n1, n2]| {
                        symmetrized_spin_braket_mel(n1, n2, |n1, n2| {
                            kron_delta([n1, n2]) * (n1.bra.squared() + n2.bra.squared())
                        })
                    })
                }))
            ),
            // (
            //     "rotor_a.energy",
            //     DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_const, move |b| {
            //         operator_diag_mel!(b, [n1_id], |[n]| n.squared())
            //     })),
            // ),
            // (
            //     "rotor_b.energy",
            //     DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_const, move |b| {
            //         operator_diag_mel!(b, [n2_id], |[n]| n.squared())
            //     })),
            // ),
            (
                "rotor.stark",
                DynOperatorSpec::new(StarkSpec::new(ids.e_field, ids.electric_dipole_moment, move |b| {
                    operator_mel!(b, [n1_id, n2_id], |[n1, n2]| {
                        symmetrized_spin_braket_mel(n1, n2, |n1, n2| {
                            -wigner_eckart_factor(n1, spin!(1, 0)) * red_reduced_harmonics_mel(n1, 1) * kron_delta([n2])
                                - wigner_eckart_factor(n2, spin!(1, 0)) * red_reduced_harmonics_mel(n2, 1) * kron_delta([n1])
                        })
                    })
                })),
            ),
            // (
            //     "rotor_a.stark",
            //     DynOperatorSpec::new(StarkSpec::new(ids.e_field, ids.electric_dipole_moment, move |b| {
            //         operator_mel!(b, [n1_id, n2_id], |[n1, n2]| {
            //             symmetrized_spin_braket_mel(n1, n2, |n1, _| {
            //                 -wigner_eckart_factor(n1, spin!(1, 0))
            //                     * red_reduced_harmonics_mel(n1, 1)
            //             })
            //         })
            //     })),
            // ),
            // (
            //     "rotor_b.stark",
            //     DynOperatorSpec::new(StarkSpec::new(ids.e_field, ids.electric_dipole_moment, move |b| {
            //         operator_mel!(b, [n1_id, n2_id], |[n1, n2]| {
            //             symmetrized_spin_braket_mel(n1, n2, |_, n2| {
            //                 -wigner_eckart_factor(n2, spin!(1, 0))
            //                     * red_reduced_harmonics_mel(n2, 1)
            //             })
            //         })
            //     })),
            // ),
        ]);

        let l_id = l.l;
        hamiltonian_spec.add_potentials([
            (
                "magnetic_dipole_dipole",
                DynPotentialSpec::new(MagneticDipoleDipoleSpec {
                    dipole: ids.electric_dipole_moment,
                    masking: move |b| {
                        operator_mel!(b, [n1_id, n2_id, l_id], |[n1, n2, l]| {
                            let n_comb = Braket {
                                bra: spin!(n1.bra.s + n2.bra.s, n1.bra.m + n2.bra.m),
                                ket: spin!(n1.ket.s + n2.ket.s, n1.ket.m + n2.ket.m)
                            };

                            f64::sqrt(6.0) * symmetrized_spin_braket_mel(n1, n2, |n1, n2| {
                                dot_product_separation(
                                    n_comb,
                                    l,
                                    2,
                                    |q| {
                                        tensor_product_separation(n1, n2, 1, 1, spin!(2, q),
                                            |q1|  wigner_eckart_factor(n1, spin!(1, q1)) * red_reduced_harmonics_mel(n1, 1),
                                            |q2| wigner_eckart_factor(n2, spin!(1, q2)) * red_reduced_harmonics_mel(n2, 1))
                                    },
                                    |q| wigner_eckart_factor(l, spin!(2, q)) * red_reduced_harmonics_mel(l, 2),
                                )
                            })
                        })
                    },
                }),
            ),
            (
                "dispersion_tail",
                DynPotentialSpec::new(PecSpec {
                    pec: ids.dispersion_tail,
                    masking: move |b| Operator::identity(b.len()),
                }),
            ),
        ]);

        hamiltonian_spec
    }

    fn calculations(&self) -> &HashMap<Box<str>, Box<dyn DynCalc<Self>>> {
        &self.calculations
    }
}

pub struct StarkSpec<F: Fn(BasisElementsRef) -> Operator> {
    pub e_field: TypedParamId<Scalar<ElectricField>>,
    pub dipole: TypedParamId<Scalar<ElectricDipole>>,
    operator: F,
}

impl<F: Fn(BasisElementsRef) -> Operator> StarkSpec<F> {
    pub fn new(
        e_field: TypedParamId<Scalar<ElectricField>>,
        dipole: TypedParamId<Scalar<ElectricDipole>>,
        operator: F,
    ) -> Self {
        Self {
            e_field,
            dipole,
            operator,
        }
    }
}

impl<F: Fn(BasisElementsRef) -> Operator + Send + Sync> OperatorSpec for StarkSpec<F> {
    fn build_params(&self) -> ParamIds {
        param_ids![]
    }

    fn matrix(&self, elements: BasisElementsRef, _params: &ParameterRegistry) -> Operator {
        (self.operator)(elements)
    }

    fn coupling_params(&self) -> ParamIds {
        param_ids![self.e_field.vanish(), self.dipole.vanish()]
    }

    fn coupling(&self, params: &ParameterRegistry) -> f64 {
        let converter = atomic_units::units_converter();

        let e_field = converter.scalar_value(params.get(self.e_field));
        let dipole = converter.scalar_value(params.get(self.dipole));

        e_field * dipole
    }
}

pub fn homo_nuclear_symmetry<S>(
    spins_tot: impl AsRef<[SpinPairMag<S, S>]>,
    n_symmetry: ExchangeSymmetry,
    l: u32,
    identical: IdenticalParticle,
) -> bool
where
    S: SpinMagLike,
{
    let spins = spins_tot.as_ref();
    for s in spins {
        assert_eq!(s.pair.0, s.pair.1, "Different spins in a homo nuclear system");
    }

    let f_max = spins.iter().fold(hu32!(0), |acc, x| acc + x.pair.0.s());

    let spins_max = spins
        .iter()
        .map(|x| x.pair.0.s() + x.pair.1.s())
        .fold(hu32!(0), |acc, x| acc + x);

    let spins_tot = spins.iter().map(|x| x.s()).fold(hu32!(0), |acc, x| acc + x);
    assert!(spins_max >= spins_tot, "combined spins are larger than their component");

    let symmetry = (-1i32).pow(l + (spins_max - spins_tot).double_value() / 2) * n_symmetry.parity_i32();

    match identical {
        IdenticalParticle::Fermion => symmetry == -1,
        IdenticalParticle::Boson => symmetry == 1,
        IdenticalParticle::Differentiate => true,
        IdenticalParticle::Spin => match f_max.spin_type() {
            SpinType::Fermionic => symmetry == -1,
            SpinType::Bosonic => symmetry == 1,
        },
    }
}

pub struct MagneticDipoleDipoleSpec<Mask>
where
    Mask: Fn(BasisElementsRef) -> Operator,
{
    pub dipole: TypedParamId<Scalar<ElectricDipole>>,
    pub masking: Mask,
}

impl<Mask> PotentialSpec for MagneticDipoleDipoleSpec<Mask>
where
    Mask: Fn(BasisElementsRef) -> Operator + Send + Sync,
{
    fn build_params(&self) -> cc_system::parameters::ParamIds {
        param_ids![]
    }

    fn coupling_masking(&self, elements: BasisElementsRef, _params: &ParameterRegistry) -> Operator {
        (self.masking)(elements)
    }

    fn curve_params(&self) -> cc_system::parameters::ParamIds {
        param_ids![self.dipole.vanish()]
    }

    fn curve(&self, params: &ParameterRegistry) -> DynInteraction {
        let dipole = params.get(self.dipole);
        let converter = units_converter();

        let dipole_term = PowerLaw::new(-converter.scalar_value(dipole).powi(2), -3);

        DynInteraction::new(dipole_term)
    }
}

pub fn symmetrized_spin_braket_mel(
    n1: Braket<Spin>,
    n2: Braket<Spin>,
    mel: impl Fn(Braket<Spin>, Braket<Spin>) -> f64
) -> f64 {
    if n1.bra == n2.bra && n1.ket == n2.ket {
        mel(n1, n2)
    } else if n1.bra == n2.bra {
        let mel11 = mel(n1, n2);
        let mel12 = mel(n2, n1);

        f64::consts::FRAC_1_SQRT_2 * (mel11 + mel12)
    } else if n1.ket == n2.ket {
        let mel11 = mel(n1, n2);
        let mel21 = mel(n2, n1);

        f64::consts::FRAC_1_SQRT_2 * (mel11 + mel21)
    } else {
        let mel11 = mel(n1, n2);
        let mel22 = mel(n2, n1);

        let n1_t = Braket {
            bra: n2.bra,
            ket: n1.ket,
        };
        let n2_t = Braket {
            bra: n1.bra,
            ket: n2.ket,
        };
        let mel21 = mel(n1_t, n2_t);
        let mel12 = mel(n2_t, n1_t);

        0.5 * (mel11 + mel22 + mel21 + mel12)
    }
}
