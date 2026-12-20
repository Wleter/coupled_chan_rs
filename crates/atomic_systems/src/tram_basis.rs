use hilbert_space::space::{
    BasisId,
    SpaceBasis,
    SubspaceBasisOf,
};

pub use crate::tram::{
    AngularCoupled,
    TRAMRecipe,
    TotalRotationRecipe,
};

#[derive(Debug, Clone, Copy)]
pub struct TRAMBasis {
    pub tram: BasisId<AngularCoupled>,
}

impl TRAMBasis {
    /// Adds |(n l) N M_N>
    /// to the basis.
    pub fn new(recipe: &TRAMRecipe, basis: &mut SpaceBasis) -> Self {
        let id = basis.push_subspace(SubspaceBasisOf::new(recipe.basis()));

        Self { tram: id }
    }
}
