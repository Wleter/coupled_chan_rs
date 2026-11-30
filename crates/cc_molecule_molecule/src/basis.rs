use cc_calculations::calculations::modifications::{
    ModifyRegistry,
    NumberCalcMod,
    OrbitalRecipeMod,
};
use cc_calculations::modify_recipe;
use cc_calculations::problems::Problem;
use cc_problems::atomic_systems::rotation_basis::RotationRecipe;
use cc_problems::atomic_systems::rotor_atom_basis::RotorRecipe;
use cc_problems::spin_algebra::half_integer::HalfI32;
use cc_system::orbital_basis::{
    OrbitalParity,
    OrbitalRecipe,
};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotorPairBasisRecipe {
    pub molecule_a: MoleculeRecipe,
    pub molecule_b: MoleculeRecipe,

    pub l: OrbitalRecipe,
    #[serde(default)]
    pub l_parity: OrbitalParity,

    #[serde(default)]
    #[schemars(with = "Option<cc_problems::atomic_systems::HalfI32Scheme>")]
    pub projection: Option<HalfI32>,
}

#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MoleculeRecipe {
    #[serde(flatten)]
    pub rotor: RotorRecipe,
    #[serde(flatten)]
    pub rotation: RotationRecipe,
}

pub fn rotor_pair_basis_mods<P, C>() -> ModifyRegistry<P, C>
where
    P: Problem<BasisRecipe = RotorPairBasisRecipe> + 'static,
    C: Send + Sync + 'static,
{
    ModifyRegistry::from([
        (
            "n_max",
            modify_recipe!(|n_max| NumberCalcMod::new(n_max, |r: &mut P::BasisRecipe, n| {
                r.molecule_a.rotation.n_max = n;
                r.molecule_b.rotation.n_max = n;
            })),
        ),
        (
            "l",
            modify_recipe!(|l| OrbitalRecipeMod::new(l, |r: &mut P::BasisRecipe| &mut r.l)),
        ),
    ])
}
