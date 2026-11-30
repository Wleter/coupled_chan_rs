use hilbert_space::space::{BasisId, SpaceBasis, SubspaceBasisOf};
use serde::Deserialize;
use spin_algebra::angular::Angular;

/// Recipe for the rotational angular momentum basis
/// for the molecule
#[derive(Clone, Debug, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct RotationRecipe {
    /// maximal value of molecule rotation
    pub n_max: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RotationBasis {
    pub n_id: BasisId<Angular>,
}

impl RotationBasis {
    /// Adds |(n l) N M_N>
    /// to the basis.
    pub fn new(recipe: &RotationRecipe, basis: &mut SpaceBasis) -> Self {
        let id = basis.push_subspace(SubspaceBasisOf::new(Self::basis(recipe)));

        Self { n_id: id }
    }

    pub fn basis(recipe: &RotationRecipe) -> Vec<Angular> {
        (0..=recipe.n_max)
            .flat_map(|n| spin_algebra::get_spin_basis(n))
            .map(|s| Angular::from(s))
            .collect()
    }
}
