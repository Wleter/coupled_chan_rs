use std::marker::PhantomData;

use atomic_systems::interactions::pec::{
    PecPolarizationScaling,
    PecPolarizationScalings,
    PecPolarizations,
};
use atomic_systems::interactions::pes::{
    PesPolarizationScaling,
    PesPolarizationScalings,
    PesPolarizations,
};
use cc_system::param_ids;
use cc_system::param_modifications::ParamModifications;
use cc_system::parameters::TypedParamId;

use crate::calculations::Modified;
use crate::calculations::modifications::{
    ModificationAction,
    ModifyParam,
};
use crate::problems::Problem;

pub struct PecPolarizationScalingMod<P: Problem, C> {
    scaling: PecPolarizationScaling,
    id_pec: TypedParamId<PecPolarizations>,
    id_scalings: TypedParamId<PecPolarizationScalings>,
    phantom: PhantomData<(P, C)>,
}

impl<P: Problem, C> PecPolarizationScalingMod<P, C> {
    pub fn new(
        scaling: PecPolarizationScaling,
        id_pec: TypedParamId<PecPolarizations>,
        id_scalings: TypedParamId<PecPolarizationScalings>,
    ) -> Self {
        Self {
            scaling,
            id_pec,
            id_scalings,
            phantom: PhantomData,
        }
    }
}

impl<P: Problem, C: Send + Sync> ModifyParam for PecPolarizationScalingMod<P, C> {
    type P = P;
    type C = C;

    fn prep_modify(&self, _modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        let id_pec = self.id_pec;
        let id_scalings = self.id_scalings;
        let scaling = self.scaling;

        ModificationAction::ParamModify(
            ParamModifications::new(move |r| {
                let pecs = r.get(id_pec).clone();
                r.get_mut(id_scalings).apply(&scaling, &pecs);

                param_ids![id_scalings.vanish()]
            })
            .into_dyn(),
        )
    }

    fn as_number(&self) -> serde_json::Number {
        serde_json::Number::from_f64(self.scaling.scaling).unwrap()
    }

    fn mut_number(&mut self, number: serde_json::Number) {
        self.scaling.scaling = number.as_f64().unwrap()
    }
}

pub struct PesPolarizationScalingMod<P: Problem, C> {
    scaling: PesPolarizationScaling,
    id_pec: TypedParamId<PesPolarizations>,
    id_scalings: TypedParamId<PesPolarizationScalings>,
    phantom: PhantomData<(P, C)>,
}

impl<P: Problem, C> PesPolarizationScalingMod<P, C> {
    pub fn new(
        scaling: PesPolarizationScaling,
        id_pec: TypedParamId<PesPolarizations>,
        id_scalings: TypedParamId<PesPolarizationScalings>,
    ) -> Self {
        Self {
            scaling,
            id_pec,
            id_scalings,
            phantom: PhantomData,
        }
    }
}

impl<P: Problem, C: Send + Sync> ModifyParam for PesPolarizationScalingMod<P, C> {
    type P = P;
    type C = C;

    fn prep_modify(&self, _modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        let id_pec = self.id_pec;
        let id_scalings = self.id_scalings;
        let scaling = self.scaling;

        ModificationAction::ParamModify(
            ParamModifications::new(move |r| {
                let pes = r.get(id_pec).clone();
                r.get_mut(id_scalings).apply(&scaling, &pes);

                param_ids![id_scalings.vanish()]
            })
            .into_dyn(),
        )
    }

    fn as_number(&self) -> serde_json::Number {
        serde_json::Number::from_f64(self.scaling.scaling).unwrap()
    }

    fn mut_number(&mut self, number: serde_json::Number) {
        self.scaling.scaling = number.as_f64().unwrap()
    }
}
