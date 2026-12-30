use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{
    Context,
    Result,
};
use atomic_systems::orbital::OrbitalRecipe;
use cc_system::{
    Input,
    SystemInputs,
};
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::de::DeserializeOwned;
use serde_json::{
    Map,
    Number,
    Value,
};
use unit_systems::atomic_units;
use unit_systems::quantities::{
    PhysQuantity,
    Scalar,
};

/// A modifier created from a grid value, with the number that represents its value in grids
/// (interpolation between limits) and in the output.
pub trait GridModifier {
    /// Returns the part of the parameter that the value sets, see [`GridValue::part`].
    fn part(&self) -> Option<String>;

    /// Returns the number of the value.
    fn as_number(&self) -> Result<Number>;

    /// Sets the value from a number.
    fn set_number(&mut self, number: Number) -> Result<()>;
}

/// The named modifiers that grid values can refer to.
pub trait ModifierLookup {
    type Modifier: GridModifier + ?Sized;

    /// Creates the modifier `name` with the value given in the input as `value`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is no modifier `name` or `value` is not a valid value of it.
    fn create(&self, name: &str, value: Value) -> Result<Box<Self::Modifier>>;
}

/// A change of a system's inputs or a calculation's input `C`, for a value given in the input
/// file (a grid point or a searched parameter).
///
/// Modifiers only change inputs: [`SystemInputs`] cannot request derived values, so applying
/// several modifiers never recomputes anything in between, and their order does not matter
/// unless two of them change the same input.
pub trait Modify<I, C>: GridModifier + Send + Sync {
    /// Applies the modifier's value to the system inputs `inputs` or the calculation input
    /// `calc`.
    fn apply(&self, inputs: &mut SystemInputs<'_, I>, calc: &mut C);
}

/// A value that grids and searches represent by a number.
pub trait GridValue {
    /// Returns the name of the quantity of which the number is a value in atomic units, `None` for
    /// other numbers.
    fn quantity() -> Option<String> {
        None
    }

    /// Returns the part of the parameter that the value sets, e.g. `singlet, short_range` of the
    /// scalings of potential curves, `None` if it sets the whole parameter.
    ///
    /// Values of different parts are different parameters of a grid. The part cannot depend on the
    /// number of the value.
    fn part(&self) -> Option<String> {
        None
    }

    /// Returns the number of the value.
    fn to_number(&self) -> Result<Number>;

    /// Sets the value from a number given by [`to_number`](GridValue::to_number) of another value
    /// or interpolated between such numbers.
    fn set_number(&mut self, number: Number) -> Result<()>;
}

/// The number is the value in atomic units; setting it keeps the scalar's unit.
impl<Q: PhysQuantity> GridValue for Scalar<Q> {
    fn quantity() -> Option<String> {
        Some(format!("{:?}", Q::default()))
    }

    fn to_number(&self) -> Result<Number> {
        let value = atomic_units::units_converter().try_scalar_value(self)?;

        finite_number(value)
    }

    /// # Errors
    ///
    /// Returns an error if the number is nonzero and the scalar's unit cannot be resolved (for
    /// example the empty unit allowed for zero values).
    fn set_number(&mut self, number: Number) -> Result<()> {
        let value = number.as_f64().context("expected a floating point number")?;
        if value == 0.0 {
            self.scale(0.0);
            return Ok(());
        }

        let converter = atomic_units::units_converter();
        let unit = self.unit_name();
        let conversion = Q::to_unit_system_logic(unit, &converter.registry, &converter.target_unit_system)?;
        *self = Scalar::new(value / conversion, Q::default(), unit);

        Ok(())
    }
}

impl GridValue for f64 {
    fn to_number(&self) -> Result<Number> {
        finite_number(*self)
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        *self = number.as_f64().context("expected a floating point number")?;

        Ok(())
    }
}

macro_rules! integer_grid_value {
    ($($t:ty),*) => {$(
        impl GridValue for $t {
            fn to_number(&self) -> Result<Number> {
                Ok(Number::from(*self))
            }

            fn set_number(&mut self, number: Number) -> Result<()> {
                let value = number.as_i128().context("expected an integer")?;
                *self = value.try_into().with_context(|| format!("{value} out of range"))?;

                Ok(())
            }
        }
    )*};
}

integer_grid_value!(u32, u64, usize, i32, i64);

/// The number is the largest `l` of the recipe; setting it keeps the kind of recipe.
impl GridValue for OrbitalRecipe {
    fn to_number(&self) -> Result<Number> {
        let (OrbitalRecipe::Single(l) | OrbitalRecipe::LMax(l) | OrbitalRecipe::LMaxProjections(l)) = self;

        l.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        let (OrbitalRecipe::Single(l) | OrbitalRecipe::LMax(l) | OrbitalRecipe::LMaxProjections(l)) = self;

        l.set_number(number)
    }
}

fn finite_number(value: f64) -> Result<Number> {
    Number::from_f64(value).with_context(|| format!("non-finite value {value}"))
}

type Apply<V, I, C> = dyn Fn(&V, &mut SystemInputs<'_, I>, &mut C) + Send + Sync;

/// A value together with the function applying it.
struct Modifier<V, I, C> {
    value: V,
    apply: Arc<Apply<V, I, C>>,
}

impl<V: GridValue, I, C> GridModifier for Modifier<V, I, C> {
    fn part(&self) -> Option<String> {
        self.value.part()
    }

    fn as_number(&self) -> Result<Number> {
        self.value.to_number()
    }

    fn set_number(&mut self, number: Number) -> Result<()> {
        self.value.set_number(number)
    }
}

impl<V: GridValue + Send + Sync, I, C> Modify<I, C> for Modifier<V, I, C> {
    fn apply(&self, inputs: &mut SystemInputs<'_, I>, calc: &mut C) {
        (self.apply)(&self.value, inputs, calc)
    }
}

type Create<I, C> = dyn Fn(Value) -> Result<Box<dyn Modify<I, C>>> + Send + Sync;

/// Creates modifiers of one kind from input values.
pub struct ModifierRecipe<I, C> {
    create: Box<Create<I, C>>,
    /// The [`GridValue::quantity`] of the values.
    quantity: Option<String>,
    /// Returns the schema of the values.
    value_schema: fn(&mut SchemaGenerator) -> Schema,
}

impl<I: 'static, C: 'static> ModifierRecipe<I, C> {
    /// Creates a recipe of modifiers that deserialize their value as `V` and apply it with
    /// `apply`.
    pub fn new<V>(apply: impl Fn(&V, &mut SystemInputs<'_, I>, &mut C) + Send + Sync + 'static) -> Self
    where
        V: GridValue + DeserializeOwned + JsonSchema + Send + Sync + 'static,
    {
        let apply: Arc<Apply<V, I, C>> = Arc::new(apply);

        let create = move |value| {
            let value: V = serde_json::from_value(value)?;
            let modifier: Box<dyn Modify<I, C>> = Box::new(Modifier {
                value,
                apply: Arc::clone(&apply),
            });

            Ok(modifier)
        };

        Self {
            create: Box::new(create),
            quantity: V::quantity(),
            value_schema: SchemaGenerator::subschema_for::<V>,
        }
    }

    /// Creates a recipe of modifiers that set the system input selected by `select` to their
    /// value.
    pub fn set_input<V>(select: impl Fn(&I) -> Input<V> + Send + Sync + 'static) -> Self
    where
        V: GridValue + DeserializeOwned + JsonSchema + Clone + PartialEq + Send + Sync + 'static,
    {
        Self::new(move |value: &V, inputs, _| {
            let input = select(inputs.handles());
            inputs.set(input, value.clone())
        })
    }

    /// Creates a recipe of modifiers that change the system input selected by `select` with
    /// `update` and their value.
    pub fn update_input<T, V>(
        select: impl Fn(&I) -> Input<T> + Send + Sync + 'static,
        update: impl Fn(&mut T, &V) + Send + Sync + 'static,
    ) -> Self
    where
        T: Clone + PartialEq + Send + Sync + 'static,
        V: GridValue + DeserializeOwned + JsonSchema + Send + Sync + 'static,
    {
        Self::new(move |value: &V, inputs, _| {
            let input = select(inputs.handles());
            inputs.update(input, |current| update(current, value))
        })
    }

    /// Creates a recipe of modifiers that change the calculation input with `set` and their
    /// value.
    pub fn set_calc<V>(set: impl Fn(&mut C, &V) + Send + Sync + 'static) -> Self
    where
        V: GridValue + DeserializeOwned + JsonSchema + Send + Sync + 'static,
    {
        Self::new(move |value: &V, _, calc| set(calc, value))
    }
}

/// Named modifier recipes for systems with inputs `I` and calculations with input `C`.
pub struct ModifierRegistry<I, C>(BTreeMap<Box<str>, ModifierRecipe<I, C>>);

impl<I, C> Default for ModifierRegistry<I, C> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<I, C> ModifierRegistry<I, C> {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the recipe `recipe` named `name`.
    ///
    /// # Panics
    ///
    /// Panics if the registry already has a recipe named `name`.
    pub fn with(mut self, name: &str, recipe: ModifierRecipe<I, C>) -> Self {
        assert!(
            self.0.insert(name.into(), recipe).is_none(),
            "modifier {name} registered twice"
        );

        self
    }

    /// Returns whether the registry has a recipe named `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }

    /// Returns the [`GridValue::quantity`] of the values of the recipe named `name`, `None` also if
    /// there is no such recipe.
    pub fn quantity(&self, name: &str) -> Option<&str> {
        self.0.get(name)?.quantity.as_deref()
    }

    /// Returns the schemas of the values of all recipes by the names of the recipes, with shared
    /// definitions in `generator`.
    pub fn value_schemas(&self, generator: &mut SchemaGenerator) -> Map<String, Value> {
        (self.0.iter())
            .map(|(name, recipe)| (name.to_string(), (recipe.value_schema)(generator).to_value()))
            .collect()
    }

    /// Adds the recipes of `other`.
    ///
    /// # Panics
    ///
    /// Panics if both registries have a recipe of the same name.
    pub fn extend(mut self, other: Self) -> Self {
        for (name, recipe) in other.0 {
            self = self.with(&name, recipe);
        }

        self
    }
}

impl<I, C> ModifierLookup for ModifierRegistry<I, C> {
    type Modifier = dyn Modify<I, C>;

    fn create(&self, name: &str, value: Value) -> Result<Box<Self::Modifier>> {
        let recipe = self.0.get(name).with_context(|| {
            let names: Vec<&Box<str>> = self.0.keys().collect();
            format!("unknown dependence type {name}, available {names:?}")
        })?;

        (recipe.create)(value).with_context(|| format!("invalid value of {name}"))
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;
    use serde_json::json;
    use unit_systems::quantities::phys_quantities::Length;

    use super::*;

    /// One ångström in bohr.
    const ANGSTROM: f64 = 1.889_726_124_6;

    #[test]
    fn test_scalar_grid_value() {
        let mut distance = Scalar::new(1.0, Length, "Angstrom");
        assert_approx_eq!(distance.to_number().unwrap().as_f64().unwrap(), ANGSTROM, 1e-9);

        distance.set_number(finite_number(2.0 * ANGSTROM).unwrap()).unwrap();
        assert_eq!(distance.unit_name(), "Angstrom");
        assert_approx_eq!(distance.to_number().unwrap().as_f64().unwrap(), 2.0 * ANGSTROM, 1e-9);

        distance.set_number(finite_number(0.0).unwrap()).unwrap();
        assert_eq!(distance, Scalar::new(0.0, Length, "Angstrom"));
    }

    #[test]
    fn test_quantity() {
        let registry = ModifierRegistry::<(), CalcInput>::new()
            .with("distance", ModifierRecipe::set_calc(|_, _: &Scalar<Length>| ()))
            .with("energy", ModifierRecipe::set_calc(|c: &mut CalcInput, e: &f64| c.energy = *e));

        assert_eq!(registry.quantity("distance"), Some("Length"));
        assert_eq!(registry.quantity("energy"), None);
    }

    #[test]
    fn test_scalar_without_unit() {
        let mut distance = Scalar::new(0.0, Length, "");
        assert_eq!(distance.to_number().unwrap().as_f64(), Some(0.0));
        distance.set_number(finite_number(0.0).unwrap()).unwrap();

        assert!(distance.set_number(finite_number(1.0).unwrap()).is_err());
    }

    #[test]
    fn test_integer_grid_value() {
        let mut l = 3_u32;
        assert_eq!(l.to_number().unwrap(), Number::from(3));

        l.set_number(Number::from(5)).unwrap();
        assert_eq!(l, 5);
        assert!(l.set_number(Number::from(-1)).is_err());
        assert!(l.set_number(finite_number(1.5).unwrap()).is_err());
        assert_eq!(l, 5);
    }

    #[test]
    fn test_orbital_recipe_grid_value() {
        let mut recipe = OrbitalRecipe::LMaxProjections(2);
        assert_eq!(recipe.to_number().unwrap(), Number::from(2));

        recipe.set_number(Number::from(4)).unwrap();
        assert!(matches!(recipe, OrbitalRecipe::LMaxProjections(4)));
    }

    #[derive(Clone, Default)]
    struct CalcInput {
        energy: f64,
    }

    fn registry() -> ModifierRegistry<(), CalcInput> {
        ModifierRegistry::new().with("energy", ModifierRecipe::set_calc(|c: &mut CalcInput, e: &f64| c.energy = *e))
    }

    #[test]
    fn test_registry_create() {
        let registry = registry();
        let mut modifier = registry.create("energy", json!(1.5)).unwrap();
        assert_eq!(modifier.as_number().unwrap(), finite_number(1.5).unwrap());

        modifier.set_number(finite_number(2.5).unwrap()).unwrap();
        assert_eq!(modifier.as_number().unwrap(), finite_number(2.5).unwrap());
    }

    #[test]
    fn test_registry_errors() {
        let registry = registry();

        let unknown = registry.create("mass", json!(1.0)).err().unwrap();
        assert_eq!(unknown.to_string(), r#"unknown dependence type mass, available ["energy"]"#);

        let invalid = registry.create("energy", json!("high")).err().unwrap();
        assert_eq!(invalid.to_string(), "invalid value of energy");
    }

    #[test]
    #[should_panic(expected = "modifier energy registered twice")]
    fn test_registry_duplicate() {
        registry().extend(registry());
    }
}
