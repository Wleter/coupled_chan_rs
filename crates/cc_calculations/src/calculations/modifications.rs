use std::collections::HashMap;
use std::marker::PhantomData;

use serde::de::DeserializeOwned;
use serde_json::{
    Number,
    Value,
};
use unit_systems::atomic_units;
use unit_systems::quantities::{
    PhysQuantity,
    Scalar,
};

use crate::calculations::Modified;
use crate::problems::Problem;
use cc_system::System;
use cc_system::orbital_basis::OrbitalRecipe;
use cc_system::param_modifications::{
    DynParamModifications,
    new_param_modifications,
};
use cc_system::parameters::TypedParamId;

pub struct ModifyRegistry<P: Problem, C>(pub HashMap<Box<str>, ModifyParamRecipe<P, C>>);

impl<P: Problem, C> Default for ModifyRegistry<P, C> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<P: Problem, C> ModifyRegistry<P, C> {
    pub fn from<const N: usize>(registry: [(impl AsRef<str>, ModifyParamRecipe<P, C>); N]) -> Self {
        ModifyRegistry(HashMap::from(registry.map(|x| (x.0.as_ref().into(), x.1))))
    }

    pub fn extend(mut self, other: Self) -> Self {
        self.0.extend(other.0);
        self
    }
}

pub struct ModifyParamRecipe<P: Problem, C> {
    pub recipe: Box<dyn Fn(Value) -> Box<dyn ModifyParam<P = P, C = C>> + Send + Sync>,
}

impl<P: Problem, C> ModifyParamRecipe<P, C> {
    pub fn new<M: ModifyParam<P = P, C = C> + 'static>(recipe: impl Fn(Value) -> M + Send + Sync + 'static) -> Self {
        Self {
            recipe: Box::new(move |v| Box::new(recipe(v))),
        }
    }
}

pub fn from_value<T: DeserializeOwned>(v: Value) -> T {
    serde_json::from_value(v).expect("Could not deserialize Value")
}

#[macro_export]
macro_rules! modify_recipe {
    (|$value:ident| $body:expr) => {
        $crate::calculations::modifications::ModifyParamRecipe::new(move |v| {
            let $value = $crate::calculations::modifications::from_value(v);
            $body
        })
    };
}

pub trait ModifyParam: Send + Sync {
    type P: Problem;
    type C;

    fn prep_modify(&self, modified: &mut Modified<Self::P, Self::C>) -> ModificationAction;
    fn modify(&self, modified: &mut Modified<Self::P, Self::C>) {
        match self.prep_modify(modified) {
            ModificationAction::BasisChange => {
                let spec = Self::P::build(modified.basis, modified.params);
                *modified.system = System::new(spec, modified.system.param_registry().to_owned());
            }
            ModificationAction::ParamModify(modify) => modified.system.modify_params(modify),
            _ => {}
        }
    }

    fn as_number(&self) -> Number;
    fn mut_number(&mut self, number: Number);
}

pub enum ModificationAction {
    BasisChange,
    ParamModify(DynParamModifications),
    CalcChange,
}

pub struct ScalarParamMod<Q: PhysQuantity, P: Problem, C> {
    value: Scalar<Q>,
    id: TypedParamId<Scalar<Q>>,
    phantom: PhantomData<(P, C)>,
}

impl<Q: PhysQuantity, P: Problem, C> ScalarParamMod<Q, P, C> {
    pub fn new(value: Scalar<Q>, id: TypedParamId<Scalar<Q>>) -> Self {
        Self {
            value,
            id,
            phantom: PhantomData,
        }
    }
}

impl<Q: PhysQuantity + Send + Sync, P: Problem, C: Send + Sync> ModifyParam for ScalarParamMod<Q, P, C> {
    type P = P;
    type C = C;

    fn prep_modify(&self, _modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        ModificationAction::ParamModify(new_param_modifications(self.id, self.value.clone()).into_dyn())
    }

    fn as_number(&self) -> Number {
        let converter = atomic_units::units_converter();
        Number::from_f64(converter.scalar_value(&self.value)).unwrap()
    }

    fn mut_number(&mut self, number: Number) {
        let value = number.as_f64().unwrap();
        scalar_from_f64_inplace(&mut self.value, value)
    }
}

pub struct ScalarCalcMod<Q: PhysQuantity, P: Problem, C, F: Fn(&mut C, Scalar<Q>)> {
    value: Scalar<Q>,
    conversion: F,
    phantom: PhantomData<(P, C)>,
}

impl<Q: PhysQuantity, P: Problem, C, F: Fn(&mut C, Scalar<Q>)> ScalarCalcMod<Q, P, C, F> {
    pub fn new(value: Scalar<Q>, conversion: F) -> Self {
        Self {
            value,
            conversion,
            phantom: PhantomData,
        }
    }
}

impl<Q, P, C, F> ModifyParam for ScalarCalcMod<Q, P, C, F>
where
    Q: PhysQuantity + Send + Sync,
    P: Problem,
    C: Send + Sync,
    F: Fn(&mut C, Scalar<Q>) + Send + Sync,
{
    type P = P;
    type C = C;

    fn prep_modify(&self, modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        (self.conversion)(modified.calc_input, self.value.clone());

        ModificationAction::CalcChange
    }

    fn as_number(&self) -> Number {
        let converter = atomic_units::units_converter();
        Number::from_f64(converter.scalar_value(&self.value)).unwrap()
    }

    fn mut_number(&mut self, number: Number) {
        let value = number.as_f64().unwrap();
        scalar_from_f64_inplace(&mut self.value, value)
    }
}

pub struct OrbitalRecipeMod<P: Problem, C, F: Fn(&mut P::BasisRecipe) -> &mut OrbitalRecipe> {
    value: OrbitalRecipe,
    conversion: F,
    phantom: PhantomData<(P, C)>,
}

impl<P: Problem, C, F: Fn(&mut P::BasisRecipe) -> &mut OrbitalRecipe> OrbitalRecipeMod<P, C, F> {
    pub fn new(value: OrbitalRecipe, conversion: F) -> Self {
        Self {
            value,
            conversion,
            phantom: PhantomData,
        }
    }
}

impl<P, C, F> ModifyParam for OrbitalRecipeMod<P, C, F>
where
    P: Problem,
    C: Send + Sync,
    F: Fn(&mut P::BasisRecipe) -> &mut OrbitalRecipe + Send + Sync,
{
    type P = P;
    type C = C;

    fn prep_modify(&self, modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        *(self.conversion)(modified.basis) = self.value;
        ModificationAction::BasisChange
    }

    fn as_number(&self) -> Number {
        match self.value {
            OrbitalRecipe::Single(l) => Number::from_u128(l as u128).unwrap(),
            OrbitalRecipe::LMax(l) => Number::from_u128(l as u128).unwrap(),
            OrbitalRecipe::LMaxProjections(l) => Number::from_u128(l as u128).unwrap(),
        }
    }

    fn mut_number(&mut self, number: Number) {
        match &mut self.value {
            OrbitalRecipe::Single(l) => *l = number.as_u64().unwrap() as u32,
            OrbitalRecipe::LMax(l) => *l = number.as_u64().unwrap() as u32,
            OrbitalRecipe::LMaxProjections(l) => *l = number.as_u64().unwrap() as u32,
        }
    }
}

pub struct NumberCalcMod<T, P, C, F>
where
    T: Into<i128> + TryFrom<i128>,
    P: Problem,
    F: Fn(&mut P::BasisRecipe, T),
{
    value: T,
    conversion: F,
    phantom: PhantomData<(P, C)>,
}

impl<T, P, C, F> NumberCalcMod<T, P, C, F>
where
    T: Into<i128> + TryFrom<i128>,
    P: Problem,
    F: Fn(&mut P::BasisRecipe, T),
{
    pub fn new(value: T, conversion: F) -> Self {
        Self {
            value,
            conversion,
            phantom: PhantomData,
        }
    }
}

impl<T, P, C, F> ModifyParam for NumberCalcMod<T, P, C, F>
where
    T: Into<i128> + TryFrom<i128> + Copy + Send + Sync,
    P: Problem,
    C: Send + Sync,
    F: Fn(&mut P::BasisRecipe, T) + Send + Sync,
    <T as TryFrom<i128>>::Error: std::fmt::Debug,
{
    type P = P;
    type C = C;

    fn prep_modify(&self, modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        (self.conversion)(modified.basis, self.value);

        ModificationAction::BasisChange
    }

    fn as_number(&self) -> Number {
        Number::from_i128(self.value.into()).unwrap()
    }

    fn mut_number(&mut self, number: Number) {
        let value = number.as_i128().unwrap();
        self.value = value.try_into().unwrap()
    }
}

pub struct FloatCalcMod<P, C, F>
where
    P: Problem,
    F: Fn(&mut C, f64),
{
    value: f64,
    conversion: F,
    phantom: PhantomData<(P, C)>,
}

impl<P, C, F> FloatCalcMod<P, C, F>
where
    P: Problem,
    F: Fn(&mut C, f64),
{
    pub fn new(value: f64, conversion: F) -> Self {
        Self {
            value,
            conversion,
            phantom: PhantomData,
        }
    }
}

impl<P, C, F> ModifyParam for FloatCalcMod<P, C, F>
where
    P: Problem,
    C: Send + Sync,
    F: Fn(&mut C, f64) + Send + Sync,
{
    type P = P;
    type C = C;

    fn prep_modify(&self, modified: &mut Modified<Self::P, Self::C>) -> ModificationAction {
        (self.conversion)(modified.calc_input, self.value);

        ModificationAction::CalcChange
    }

    fn as_number(&self) -> Number {
        Number::from_f64(self.value).unwrap()
    }

    fn mut_number(&mut self, number: Number) {
        let value = number.as_f64().unwrap();
        self.value = value
    }
}

pub fn scalar_from_f64_inplace<Q: PhysQuantity>(out: &mut Scalar<Q>, value: f64) {
    let unit = out.unit_name();
    // zero needs no conversion, so it is kept in any unit (also `""`), and the unit stays for the
    // nonzero values set later
    if value == 0.0 {
        *out = Scalar::new(0.0, Q::default(), unit);
        return;
    }

    let converter = atomic_units::units_converter();
    let conversion = Q::to_unit_system_logic(unit, &converter.registry, &converter.target_unit_system)
        .unwrap_or_else(|err| panic!("{err}"));
    let value_in_unit = value / conversion;

    *out = Scalar::new(value_in_unit, Q::default(), unit);
}
