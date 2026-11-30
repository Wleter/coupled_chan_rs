use std::collections::HashMap;

use cc_problems::atomic_systems::IdenticalParticle;
use cc_problems::atomic_systems::atom_operators::CouplingSpec;
use cc_problems::atomic_systems::diatom_basis::CoupledSIDiatomBasis;
use cc_problems::atomic_systems::interactions::{Interactions, null_interactions};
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
use cc_problems::hilbert_space::space::{
    BasisElementsRef,
    SpaceBasis,
    SpaceElement,
    SubspaceBasisOf,
};
use cc_problems::hilbert_space::{
    operator_diag_mel,
    operator_mel,
};
use cc_problems::problems::rotor_atom_in_b_field::{
    RotorParams,
    RotorSpinParams,
};
use cc_problems::spin_algebra::half_integer::HalfI32;
use cc_problems::spin_algebra::ops::{
    dot_product_separation,
    red_first_subsystem_mel_factor,
    red_reduced_harmonics_mel,
    red_second_subsystem_mel_factor,
    red_tensor_product_factor,
    wigner_eckart_factor,
};
use cc_problems::spin_algebra::{
    ExchangeSymmetry, SpinLike, SpinMagLike, SpinPairMag, SpinType, get_spin_pair_basis, get_spin_pair_magnitudes, get_symmetrized_spin_pair_basis, hu32, spin, symmetrized_spin_braket_mel
};
use cc_problems::unit_systems::quantities::Scalar;
use cc_problems::unit_systems::quantities::phys_quantities::{
    ElectricDipole,
    ElectricField,
    MagneticField,
    Mass,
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
    OrbitalRecipe,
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
use serde::Deserialize;

use cc_calculations::calculations::DynCalc;
use cc_calculations::calculations::adiabats::{
    AdiabatsCalc,
    adiabats_calc_mods,
};
use cc_calculations::calculations::dependence::DependenceCalc;
use cc_calculations::calculations::hamiltonian_terms::hamiltonian_terms_calc;
use cc_calculations::calculations::levels::EnergyLevelsCalc;
use cc_calculations::calculations::modifications::{
    ModifyRegistry,
    NumberCalcMod,
    OrbitalRecipeMod,
    ScalarParamMod,
};
use cc_calculations::calculations::scattering::{
    ScatteringCalc,
    scattering_calc_mods,
};
use cc_calculations::modify_recipe;
use cc_problems::cc_calculations::problems::Problem;

use crate::basis::MoleculeRecipe;
use crate::calculations::{
    ReactiveScatteringCalc,
    reactive_scattering_calc_mods,
};

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingBasisRecipe {
    pub molecule: MoleculeRecipe,
    #[serde(default)]
    pub identical: IdenticalParticle,

    pub l: OrbitalRecipe,
    #[serde(default)]
    pub l_parity: OrbitalParity,

    #[serde(default)]
    #[schemars(with = "Option<cc_problems::atomic_systems::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
}

pub fn molecule_shielding_basis_mods<P, C>() -> ModifyRegistry<P, C>
where
    P: Problem<BasisRecipe = MoleculeShieldingBasisRecipe> + 'static,
    C: Send + Sync + 'static,
{
    ModifyRegistry::from([
        (
            "n_max",
            modify_recipe!(|n_max| NumberCalcMod::new(n_max, |r: &mut P::BasisRecipe, n| {
                r.molecule.rotation.n_max = n;
            })),
        ),
        (
            "l",
            modify_recipe!(|l| OrbitalRecipeMod::new(l, |r: &mut P::BasisRecipe| &mut r.l)),
        ),
    ])
}

#[derive(Debug, Clone, Deserialize, cc_system::Parameters, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeShieldingParams {
    #[serde(default)]
    pub b_field: Scalar<MagneticField>,
    #[serde(default)]
    pub e_field: Scalar<ElectricField>,
    pub red_mass: Scalar<Mass>,

    #[parameter(nested)]
    pub rotor: RotorParams,
    #[parameter(nested)]
    #[serde(default)]
    pub rotor_spins: RotorSpinParams,
    pub electric_dipole_moment: Scalar<ElectricDipole>,

    #[serde(default = "null_interactions")]
    pub dispersion_tail: Interactions,
}

pub fn molecule_shielding_params_mods<P, C>() -> ModifyRegistry<P, C>
where
    P: Problem<Params = MoleculeShieldingParams> + 'static,
    C: Send + Sync + 'static,
{
    let ids = MoleculeShieldingParams::ids();
    ModifyRegistry::from([
        ("magnetic_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.b_field))),
        ("electric_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.e_field))),
        ("red_mass", modify_recipe!(|x| ScalarParamMod::new(x, ids.red_mass))),
        (
            "electric_dipole_moment",
            modify_recipe!(|x| ScalarParamMod::new(x, ids.electric_dipole_moment)),
        ),
    ])
}

pub fn molecule_shielding_levels_scan() -> Box<dyn DynCalc<MoleculeShieldingProblem>> {
    let levels_calc = EnergyLevelsCalc::default();

    let ids = MoleculeShieldingParams::ids();
    let registry = ModifyRegistry::from([
        ("magnetic_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.b_field))),
        ("electric_field", modify_recipe!(|b| ScalarParamMod::new(b, ids.e_field))),
    ]);
    Box::new(DependenceCalc::new(levels_calc, registry))
}

pub fn molecule_shielding_adiabats_scan() -> Box<dyn DynCalc<MoleculeShieldingProblem>> {
    let ids = MoleculeShieldingParams::ids();
    let adiabats_calc = AdiabatsCalc::new(ids.red_mass);

    let registry = adiabats_calc_mods();
    Box::new(DependenceCalc::new(adiabats_calc, registry))
}

pub fn molecule_shielding_scattering_scan() -> Box<dyn DynCalc<MoleculeShieldingProblem>> {
    let ids = MoleculeShieldingParams::ids();
    let scattering_calc = ScatteringCalc::new(ids.red_mass);

    let registry = molecule_shielding_basis_mods()
        .extend(molecule_shielding_params_mods())
        .extend(scattering_calc_mods());
    Box::new(DependenceCalc::new(scattering_calc, registry))
}

pub fn molecule_shielding_reactive_scattering() -> Box<dyn DynCalc<MoleculeShieldingProblem>> {
    let ids = MoleculeShieldingParams::ids();
    let scattering_calc = ReactiveScatteringCalc::new(ids.red_mass);

    let registry = molecule_shielding_basis_mods()
        .extend(molecule_shielding_params_mods())
        .extend(reactive_scattering_calc_mods());

    Box::new(DependenceCalc::new(scattering_calc, registry))
}

#[derive(Default)]
pub struct MoleculeShieldingProblem {
    pub calculations: HashMap<Box<str>, Box<dyn DynCalc<Self>>>,
}

impl MoleculeShieldingProblem {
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

impl Problem for MoleculeShieldingProblem {
    type BasisRecipe = MoleculeShieldingBasisRecipe;
    type Params = MoleculeShieldingParams;

    const NAME: &str = "molecule shielding";

    const DESCRIPTION: &str = "Molecule shielding in external magnetic and electric field";

    fn build(basis_recipe: &Self::BasisRecipe, _params: &Self::Params) -> HamiltonianSpec {
        let ids = Self::Params::ids();

        let mut basis = SpaceBasis::default();
        let s = basis_recipe.molecule.rotor.s;
        let i_a = basis_recipe.molecule.rotor.i_a;
        let i_b = basis_recipe.molecule.rotor.i_a;
        let n: Vec<u32> = (0..=basis_recipe.molecule.rotation.n_max).collect();

        let s_tot = get_spin_pair_basis(get_spin_pair_magnitudes([s], [s]));
        let s_tot = basis.push_subspace(SubspaceBasisOf::new(s_tot));
        let i_a_tot = get_spin_pair_basis(get_spin_pair_magnitudes([i_a], [i_a]));
        let i_a_tot = basis.push_subspace(SubspaceBasisOf::new(i_a_tot));
        let i_b_tot = get_spin_pair_basis(get_spin_pair_magnitudes([i_b], [i_b]));
        let i_b_tot = basis.push_subspace(SubspaceBasisOf::new(i_b_tot));
        let n_tot = get_symmetrized_spin_pair_basis(get_spin_pair_magnitudes(&n, &n));
        let n_tot = basis.push_subspace(SubspaceBasisOf::new(n_tot));
        let l = OrbitalBasis::new(basis_recipe.l, &mut basis);

        let nucleus_a = CoupledSIDiatomBasis {
            s_tot,
            i_tot: i_a_tot,
            l,
        };

        let nucleus_b = CoupledSIDiatomBasis {
            s_tot,
            i_tot: i_b_tot,
            l,
        };

        let homonuclear_filter = |x: SpaceElement| {
            let n_sym = x[n_tot].symmetry;
            let s = x[s_tot].as_spin_pair_mag();
            let i_a = x[i_a_tot].as_spin_pair_mag();
            let i_b = x[i_b_tot].as_spin_pair_mag();
            let l = x[l.l];

            homo_nuclear_symmetry([s, i_a, i_b], n_sym, l.l_value(), basis_recipe.identical)
        };

        let projection_filter = |x: SpaceElement| {
            if let Some(proj) = basis_recipe.projection {
                let n = x[n_tot];
                let s = x[s_tot];
                let i_a = x[i_a_tot];
                let i_b = x[i_b_tot];
                let l = x[l.l];

                n.m() + s.m() + i_a.m() + i_b.m() + l.m() == proj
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
                "rotor_a.energy",
                DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_const, move |b| {
                    operator_diag_mel!(b, [n_tot], |[n]| n.pair.0.squared())
                })),
            ),
            (
                "rotor_b.energy",
                DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_const, move |b| {
                    operator_diag_mel!(b, [n_tot], |[n]| n.pair.1.squared())
                })),
            ),
            (
                "rotor_a.energy_distortion",
                DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_distortion, move |b| {
                    operator_diag_mel!(b, [n_tot], |[n]| n.pair.0.squared().powi(2))
                })),
            ),
            (
                "rotor_b.energy_distortion",
                DynOperatorSpec::new(CouplingSpec::new(ids.rotor.rot_distortion, move |b| {
                    operator_diag_mel!(b, [n_tot], |[n]| n.pair.1.squared().powi(2))
                })),
            ),
            (
                "rotor_a.hifi_a",
                DynOperatorSpec::new(nucleus_a.hifi_a(ids.rotor_spins.a_hifi_a)),
            ),
            (
                "rotor_a.hifi_b",
                DynOperatorSpec::new(nucleus_b.hifi_a(ids.rotor_spins.a_hifi_b)),
            ),
            (
                "rotor_b.hifi_a",
                DynOperatorSpec::new(nucleus_a.hifi_b(ids.rotor_spins.a_hifi_a)),
            ),
            (
                "rotor_b.hifi_b",
                DynOperatorSpec::new(nucleus_b.hifi_b(ids.rotor_spins.a_hifi_b)),
            ),
            (
                "rotor_a.zeeman_e",
                DynOperatorSpec::new(nucleus_a.zeeman_e_a(ids.b_field, ids.rotor_spins.g_e)),
            ),
            (
                "rotor_b.zeeman_e",
                DynOperatorSpec::new(nucleus_a.zeeman_e_b(ids.b_field, ids.rotor_spins.g_e)),
            ),
            (
                "rotor_a.zeeman_n_a",
                DynOperatorSpec::new(nucleus_a.zeeman_n_a(ids.b_field, ids.rotor_spins.g_n_a)),
            ),
            (
                "rotor_a.zeeman_n_b",
                DynOperatorSpec::new(nucleus_b.zeeman_n_a(ids.b_field, ids.rotor_spins.g_n_b)),
            ),
            (
                "rotor_b.zeeman_n_a",
                DynOperatorSpec::new(nucleus_a.zeeman_n_b(ids.b_field, ids.rotor_spins.g_n_a)),
            ),
            (
                "rotor_b.zeeman_n_b",
                DynOperatorSpec::new(nucleus_b.zeeman_n_b(ids.b_field, ids.rotor_spins.g_n_b)),
            ),
            (
                "rotor_a.stark",
                DynOperatorSpec::new(StarkSpec::new(ids.e_field, ids.electric_dipole_moment, move |b| {
                    operator_mel!(b, [n_tot], |[n]| {
                        -wigner_eckart_factor(n, spin!(1, 0))
                            * symmetrized_spin_braket_mel(n, |n| {
                                red_first_subsystem_mel_factor(n.map(|x| x.as_spin_pair_mag()), 1)
                                * red_reduced_harmonics_mel(n.map(|x| x.pair.0), 1)
                            })
                    })
                })),
            ),
            (
                "rotor_b.stark",
                DynOperatorSpec::new(StarkSpec::new(ids.e_field, ids.electric_dipole_moment, move |b| {
                    operator_mel!(b, [n_tot], |[n]| {
                        -wigner_eckart_factor(n, spin!(1, 0))
                            * symmetrized_spin_braket_mel(n, |n| {
                                red_second_subsystem_mel_factor(n.map(|x| x.as_spin_pair_mag()), 1)
                                * red_reduced_harmonics_mel(n.map(|x| x.pair.1), 1)
                            })
                    })
                })),
            ),
        ]);

        let l_id = l.l;
        hamiltonian_spec.add_potentials([
            (
                "magnetic_dipole_dipole",
                DynPotentialSpec::new(MagneticDipoleDipoleSpec {
                    dipole: ids.electric_dipole_moment,
                    masking: move |b| {
                        operator_mel!(b, [n_tot, l_id], |[n, l]| {
                            f64::sqrt(6.0) * dot_product_separation(
                                n,
                                l,
                                2,
                                |q| {
                                    wigner_eckart_factor(n, spin!(2, q))
                                        * symmetrized_spin_braket_mel(n, |n| {
                                            red_tensor_product_factor(n.map(|s| s.as_spin_pair_mag()), 1, 1, 2)
                                                * red_reduced_harmonics_mel(n.map(|x| x.pair.0), 1)
                                                * red_reduced_harmonics_mel(n.map(|x| x.pair.1), 1)
                                        })
                                },
                                |q| wigner_eckart_factor(l, spin!(2, q)) * red_reduced_harmonics_mel(l, 2),
                            )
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

#[cfg(test)]
mod tests {
    use cc_problems::{hilbert_space::operator::Braket, spin_algebra::{SpinPair, SymmetrizedSpinPair, angular::Angular}};
    use super::*;

    fn dipole_dipole(n: Braket<SpinPair<u32, u32>>, l: Braket<Angular>) -> f64 {
        f64::sqrt(6.0)
            * dot_product_separation(
                n,
                l,
                2,
                |q| {
                    wigner_eckart_factor(n, spin!(2, q))
                        * red_tensor_product_factor(n.map(|s| s.as_spin_pair_mag()), 1, 1, 2)
                        * red_reduced_harmonics_mel(n.map(|x| x.pair.0), 1)
                        * red_reduced_harmonics_mel(n.map(|x| x.pair.1), 1)
                },
                |q| {
                    wigner_eckart_factor(l, spin!(2, q)) * red_reduced_harmonics_mel(l, 2)
                }
            )
    }

    fn symmetrized_dipole_dipole(n: Braket<SymmetrizedSpinPair<u32>>, l: Braket<Angular>) -> f64 {
        f64::sqrt(6.0)
            * dot_product_separation(
                n,
                l,
                2,
                |q| {
                    wigner_eckart_factor(n, spin!(2, q))
                        * symmetrized_spin_braket_mel(n, |n| {
                            red_tensor_product_factor(n.map(|s| s.as_spin_pair_mag()), 1, 1, 2)
                            * red_reduced_harmonics_mel(n.map(|x| x.pair.0), 1)
                            * red_reduced_harmonics_mel(n.map(|x| x.pair.1), 1)
                        })
                },
                |q| {
                    wigner_eckart_factor(l, spin!(2, q)) * red_reduced_harmonics_mel(l, 2)
                }
            )
    }

    #[test]
    fn test_dipole_dipole() {
        let n = Braket {
            bra: SpinPair::new((2, 1), spin!(1, 0)),
            ket: SpinPair::new((1, 2), spin!(1, 0)),
        };
        let l = Braket {
            bra: Angular::new(0, 0),
            ket: Angular::new(2, 0),
        };

        println!("{:?}", dipole_dipole(n, l));

        let n = Braket {
            bra: SymmetrizedSpinPair::new((2, 1), spin!(1, 0), ExchangeSymmetry::Even),
            ket: SymmetrizedSpinPair::new((2, 1), spin!(1, 0), ExchangeSymmetry::Even),
        };
        let l = Braket {
            bra: Angular::new(0, 0),
            ket: Angular::new(2, 0),
        };

        println!("{:?}", symmetrized_dipole_dipole(n, l));
    }
}
