//! Physical quantities, their units, and values with units.
//!
//! # Quantities
//!
//! A quantity is a type implementing [`PhysQuantity`]. It carries no data; it only states which
//! quantity a value is, so that the compiler keeps energies and lengths apart.
//!
//! - **Predefined quantities** are in [`phys_quantities`] (`Energy`, `Length`, ...).
//! - **New quantities** are defined with [`phys_quantity!`](crate::phys_quantity).
//! - **Compound quantities** are built from others with operators:
//!
//! | Expression                          | Type                          |
//! |-------------------------------------|-------------------------------|
//! | `Energy * Length`                   | [`Prod<Energy, Length>`](Prod) |
//! | `Energy / Length`                   | [`Frac<Energy, Length>`](Frac) |
//! | `Power::<_, 6>(Length)`             | [`Power<Length, 6>`](Power)   |
//! | `Power::<_, -1, 2>(Length)`         | `Power<Length, -1, 2>`, i.e. `Length^(-1/2)` |
//! | `Inv::<Length>::default()`          | [`Inv<Length>`](Inv) = `Power<Length, -1>` |
//!
//! # Unit strings
//!
//! A value's unit is a string. How it is read depends on the quantity.
//!
//! **Quantities with their own units** (those in a [`UnitRegistry`]) take the name of one of
//! their units, e.g. `"eV"` for `Energy`. Names are compared ignoring case and surrounding
//! whitespace. A name may contain operator characters, like `"V/cm"`; it is still one name.
//!
//! **Compound quantities** take a formula that mirrors their type:
//!
//! | Type              | Unit string                       | Example                |
//! |-------------------|-----------------------------------|------------------------|
//! | `Prod<L, R>`      | `"<unit of L> * <unit of R>"`     | `"Kelvin * Angstrom"`  |
//! | `Frac<L, R>`      | `"<unit of L> / <unit of R>"`     | `"eV / Gauss"`         |
//! | `Power<L, N, M>`  | `"<unit of L>^<exponent>"`        | `"bohr^(-1/2)"`        |
//!
//! The formula is read with these rules:
//!
//! 1. It is split at the **last** `*`, `/` or `^` outside parentheses. Chains therefore group from
//!    the left: `"a * b * c"` is `(a * b) * c`, matching the type of `A * B * C`.
//! 2. **Parentheses** group a part: `"J / (cm / m)"` is the unit of `Frac<Energy, Frac<Length,
//!    Length>>`. Parentheses around a whole part are ignored.
//! 3. The **exponent** of a power is written `n`, `n/m`, `(n)` or `(n/m)` and must equal the
//!    exponent of the type as a fraction: `"bohr^-2/4"` is accepted for `Length^(-1/2)`.
//!
//! # Values
//!
//! A [`Scalar`] is a number together with its unit string. Converting it needs two things:
//!
//! - a [`UnitRegistry`], to look units up by name, and
//! - a target [`UnitSystemTable`], the unit system to express the value in.
//!
//! [`UnitsConverter`] bundles the two. A zero value converts to `0.0` without looking at its
//! unit, so zeros may be written with an empty unit, `[0.0, ""]`.

use std::any::TypeId;
use std::collections::HashMap;

use num_traits::Pow;

use crate::dimension::{
    Dimension,
    Ratio8,
};
use crate::{
    UnitError,
    UnitSystemTable,
};

/// A physical quantity.
///
/// Implementors are data-free marker types; see the [module docs](self#quantities) for the
/// predefined ones and how to build new ones. An implementation provides:
///
/// - [`dimension`](Self::dimension) — the dimension of the quantity (required);
/// - [`to_unit_system_logic`](Self::to_unit_system_logic) — how a unit string is converted
///   (provided: lookup by name in a [`UnitRegistry`]).
///
/// The `Debug` output of the type names the quantity in error messages.
pub trait PhysQuantity: std::fmt::Debug + Default + 'static {
    /// Returns the dimension of the quantity.
    fn dimension() -> Dimension;

    /// Returns the dimension of the quantity, called on a value.
    ///
    /// Useful when the type is written as an expression: `(Energy * Length).dimension_self()`.
    fn dimension_self(self) -> Dimension {
        Self::dimension()
    }

    /// Returns the factor converting a value in `unit` to the unit system `system`.
    ///
    /// The provided implementation looks `unit` up by name among the units of `Self` in
    /// `registry`. Override it for a quantity that has no units of its own but can be written as
    /// a compound quantity, as in the example below.
    ///
    /// # Errors
    ///
    /// Returns a [`UnitError`] if `unit` cannot be resolved.
    ///
    /// # Examples
    ///
    /// An electric field with units read as voltage per length:
    ///
    /// ```
    /// use unit_systems::dimension::Dimension;
    /// use unit_systems::quantities::{
    ///     Frac,
    ///     PhysQuantity,
    ///     UnitRegistry,
    ///     phys_quantities,
    /// };
    /// use unit_systems::{
    ///     UnitError,
    ///     UnitSystemTable,
    ///     phys_quantity,
    ///     phys_quantity_ops,
    /// };
    ///
    /// phys_quantity!(Voltage, Dimension::VOLTAGE);
    ///
    /// #[derive(Clone, Copy, Debug, Default)]
    /// pub struct ElectricField;
    ///
    /// impl PhysQuantity for ElectricField {
    ///     fn dimension() -> Dimension {
    ///         Dimension::ELECTRIC_FIELD
    ///     }
    ///
    ///     fn to_unit_system_logic(
    ///         unit: impl AsRef<str>,
    ///         registry: &UnitRegistry,
    ///         system: &UnitSystemTable,
    ///     ) -> Result<f64, UnitError> {
    ///         Frac::<Voltage, phys_quantities::Length>::to_unit_system_logic(unit, registry, system)
    ///     }
    /// }
    ///
    /// phys_quantity_ops!(ElectricField);
    /// ```
    fn to_unit_system_logic(
        unit: impl AsRef<str>,
        registry: &UnitRegistry,
        system: &UnitSystemTable,
    ) -> Result<f64, UnitError> {
        let to_si = registry.try_get_unit::<Self>(unit.as_ref())?.to_si;

        Ok(to_si * system.from_si(Self::dimension()))
    }
}

/// Implements `*` and `/` for the quantity type `$name`.
///
/// Needed only for quantities with a hand-written [`PhysQuantity`] impl;
/// [`phys_quantity!`](crate::phys_quantity) already includes it. See the example of
/// [`PhysQuantity::to_unit_system_logic`].
#[macro_export]
macro_rules! phys_quantity_ops {
    ($name:ident) => {
        impl<V: $crate::quantities::PhysQuantity> std::ops::Mul<V> for $name {
            type Output = $crate::quantities::Prod<$name, V>;

            fn mul(self, rhs: V) -> Self::Output {
                $crate::quantities::Prod(self, rhs)
            }
        }

        impl<V: $crate::quantities::PhysQuantity> std::ops::Div<V> for $name {
            type Output = $crate::quantities::Frac<$name, V>;

            fn div(self, rhs: V) -> Self::Output {
                $crate::quantities::Frac(self, rhs)
            }
        }
    };
}

/// Defines a public quantity type `$name` with dimension `$dimension`.
///
/// The new type looks its units up by name in a [`UnitRegistry`] and supports `*` and `/`.
/// [`Dimension`] must be in scope where the macro is used.
///
/// # Examples
///
/// ```
/// use unit_systems::dimension::Dimension;
/// use unit_systems::phys_quantity;
/// use unit_systems::quantities::PhysQuantity;
///
/// phys_quantity!(Velocity, Dimension::VELOCITY);
///
/// assert_eq!(Velocity::dimension(), Dimension::VELOCITY);
/// ```
#[macro_export]
macro_rules! phys_quantity {
    ($name:ident, $dimension:expr) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq)]
        pub struct $name;

        impl $crate::quantities::PhysQuantity for $name {
            fn dimension() -> Dimension {
                $dimension
            }
        }

        $crate::phys_quantity_ops!($name);
    };
}

/// Predefined quantities.
///
/// Each has the dimension of the same name in [`Dimension`], e.g. `Energy` has
/// [`Dimension::ENERGY`].
pub mod phys_quantities {
    use super::*;

    phys_quantity!(Dimensionless, Dimension::DIMENSIONLESS);
    phys_quantity!(Mass, Dimension::MASS);
    phys_quantity!(Length, Dimension::LENGTH);
    phys_quantity!(Time, Dimension::TIME);
    phys_quantity!(Charge, Dimension::CHARGE);
    phys_quantity!(Energy, Dimension::ENERGY);
    phys_quantity!(Action, Dimension::ACTION);
    phys_quantity!(MagneticField, Dimension::MAGNETIC_FIELD);
    phys_quantity!(ElectricField, Dimension::ELECTRIC_FIELD);
    phys_quantity!(MagneticDipole, Dimension::MAGNETIC_DIPOLE);
    phys_quantity!(ElectricDipole, Dimension::ELECTRIC_DIPOLE);
}

fn quantity_name<Q: PhysQuantity>() -> String {
    format!("{:?}", Q::default())
}

fn malformed<Q: PhysQuantity>(unit: &str) -> UnitError {
    UnitError::Malformed {
        quantity: quantity_name::<Q>(),
        unit: unit.to_owned(),
        expected: "a unit of the form \"A * B^n / C^(n/m)\" in the order of the quantity type",
    }
}

/// Returns whether the parentheses in `unit` are balanced, with no `)` closing more than was
/// opened at any point.
fn parens_balanced(unit: &str) -> bool {
    let mut depth = 0i32;
    for c in unit.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }

    depth == 0
}

/// Trims whitespace and every pair of parentheses that encloses the whole of `unit`.
///
/// `"(a)*(b)"` is returned unchanged: its first and last parentheses belong to different pairs,
/// which shows up as `"a)*(b"` being unbalanced.
fn strip_outer_parens(unit: &str) -> &str {
    let mut unit = unit.trim();
    while let Some(inner) = unit.strip_prefix('(').and_then(|u| u.strip_suffix(')'))
        && parens_balanced(inner)
    {
        unit = inner.trim();
    }

    unit
}

/// Splits `unit` at the last occurrence of `op` outside parentheses.
///
/// The last occurrence is used so that `a * b * c` splits into `a * b` and `c`, matching the
/// left-associative nesting `Prod<Prod<A, B>, C>` produced by `A * B * C`. Returns `None` if
/// there is no such occurrence or the parentheses are unbalanced.
fn split_top_level(unit: &str, op: char) -> Option<(&str, &str)> {
    if !parens_balanced(unit) {
        return None;
    }

    let mut depth = 0;
    let mut split = None;
    for (i, c) in unit.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            c if c == op && depth == 0 => split = Some(i),
            _ => {}
        }
    }

    split.map(|i| (&unit[..i], &unit[i + op.len_utf8()..]))
}

/// Parses an exponent written as `n`, `n/m`, `(n)` or `(n/m)`.
fn parse_exponent(exponent: &str) -> Option<Ratio8> {
    let exponent = strip_outer_parens(exponent);

    match exponent.split_once('/') {
        Some((n, m)) => {
            let n = n.trim().parse::<i8>().ok()?;
            let m = m.trim().parse::<i8>().ok()?;

            (m != 0).then(|| Ratio8::new(n, m))
        }
        None => exponent.parse::<i8>().ok().map(Ratio8::from_integer),
    }
}

/// The product of the quantities `L` and `R`, built as `L * R`.
///
/// Unit string: `"<unit of L> * <unit of R>"`, see [Unit strings](self#unit-strings).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Prod<L: PhysQuantity, R: PhysQuantity>(pub L, pub R);

impl<U: PhysQuantity, V: PhysQuantity> std::fmt::Debug for Prod<U, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}*{:?}", self.0, self.1)
    }
}

impl<L: PhysQuantity, R: PhysQuantity> PhysQuantity for Prod<L, R> {
    fn dimension() -> Dimension {
        L::dimension() * R::dimension()
    }

    fn to_unit_system_logic(
        unit: impl AsRef<str>,
        registry: &UnitRegistry,
        system: &UnitSystemTable,
    ) -> Result<f64, UnitError> {
        let unit = unit.as_ref();
        let (a, b) = split_top_level(strip_outer_parens(unit), '*').ok_or_else(|| malformed::<Self>(unit))?;

        Ok(L::to_unit_system_logic(strip_outer_parens(a), registry, system)?
            * R::to_unit_system_logic(strip_outer_parens(b), registry, system)?)
    }
}

impl<L: PhysQuantity, R: PhysQuantity, V: PhysQuantity> std::ops::Mul<V> for Prod<L, R> {
    type Output = Prod<Self, V>;

    fn mul(self, rhs: V) -> Self::Output {
        Prod(self, rhs)
    }
}

impl<L: PhysQuantity, R: PhysQuantity, V: PhysQuantity> std::ops::Div<V> for Prod<L, R> {
    type Output = Frac<Self, V>;

    fn div(self, rhs: V) -> Self::Output {
        Frac(self, rhs)
    }
}

/// The quotient of the quantities `L` and `R`, built as `L / R`.
///
/// Unit string: `"<unit of L> / <unit of R>"`, see [Unit strings](self#unit-strings).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Frac<L: PhysQuantity, R: PhysQuantity>(pub L, pub R);

impl<U: PhysQuantity, V: PhysQuantity> std::fmt::Debug for Frac<U, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}/{:?}", self.0, self.1)
    }
}

impl<L: PhysQuantity, R: PhysQuantity> PhysQuantity for Frac<L, R> {
    fn dimension() -> Dimension {
        L::dimension() / R::dimension()
    }

    fn to_unit_system_logic(
        unit: impl AsRef<str>,
        registry: &UnitRegistry,
        system: &UnitSystemTable,
    ) -> Result<f64, UnitError> {
        let unit = unit.as_ref();
        let (a, b) = split_top_level(strip_outer_parens(unit), '/').ok_or_else(|| malformed::<Self>(unit))?;

        Ok(L::to_unit_system_logic(strip_outer_parens(a), registry, system)?
            / R::to_unit_system_logic(strip_outer_parens(b), registry, system)?)
    }
}

impl<L: PhysQuantity, R: PhysQuantity, V: PhysQuantity> std::ops::Mul<V> for Frac<L, R> {
    type Output = Prod<Self, V>;

    fn mul(self, rhs: V) -> Self::Output {
        Prod(self, rhs)
    }
}

impl<L: PhysQuantity, R: PhysQuantity, V: PhysQuantity> std::ops::Div<V> for Frac<L, R> {
    type Output = Frac<Self, V>;

    fn div(self, rhs: V) -> Self::Output {
        Frac(self, rhs)
    }
}

/// The inverse of the quantity `L`.
///
/// Unit string: `"<unit of L>^-1"`, see [Unit strings](self#unit-strings).
pub type Inv<L> = Power<L, -1>;

/// The quantity `L` raised to the power `N/M`.
///
/// Unit string: `"<unit of L>^<exponent>"`, see [Unit strings](self#unit-strings).
///
/// # Examples
///
/// ```
/// use unit_systems::SI_TABLE;
/// use unit_systems::quantities::phys_quantities::Length;
/// use unit_systems::quantities::{
///     PhysQuantity,
///     Power,
///     Unit,
///     UnitRegistry,
/// };
///
/// let mut registry = UnitRegistry::default();
/// registry.insert(Length, Unit::new("cm", 1e-2));
///
/// // 1 cm^(-1/2) = 10 m^(-1/2)
/// let factor = Power::<Length, -1, 2>::to_unit_system_logic("cm^(-1/2)", &registry, &SI_TABLE);
/// assert!((factor.unwrap() - 10.0).abs() < 1e-13);
/// ```
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Power<L: PhysQuantity, const N: i8, const M: i8 = 1>(pub L);

impl<V: PhysQuantity, const N: i8, const M: i8> std::fmt::Debug for Power<V, N, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if M == 1 {
            write!(f, "{:?}^{:?}", self.0, N)
        } else {
            write!(f, "({:?})^({:?}/{:?})", self.0, N, M)
        }
    }
}

impl<L: PhysQuantity, const N: i8, const M: i8> PhysQuantity for Power<L, N, M> {
    fn dimension() -> Dimension {
        L::dimension().pow(Ratio8::new(N, M))
    }

    fn to_unit_system_logic(
        unit: impl AsRef<str>,
        registry: &UnitRegistry,
        system: &UnitSystemTable,
    ) -> Result<f64, UnitError> {
        let unit = unit.as_ref();
        let (base, exponent) = split_top_level(strip_outer_parens(unit), '^').ok_or_else(|| malformed::<Self>(unit))?;
        let found = parse_exponent(exponent).ok_or_else(|| malformed::<Self>(unit))?;

        if found != Ratio8::new(N, M) {
            return Err(UnitError::ExponentMismatch {
                quantity: quantity_name::<Self>(),
                unit: unit.to_owned(),
                found,
            });
        }

        Ok(L::to_unit_system_logic(strip_outer_parens(base), registry, system)?.powf(N as f64 / M as f64))
    }
}

impl<L: PhysQuantity, const N: i8, const M: i8, V: PhysQuantity> std::ops::Mul<V> for Power<L, N, M> {
    type Output = Prod<Self, V>;

    fn mul(self, rhs: V) -> Self::Output {
        Prod(self, rhs)
    }
}

impl<L: PhysQuantity, const N: i8, const M: i8, V: PhysQuantity> std::ops::Div<V> for Power<L, N, M> {
    type Output = Frac<Self, V>;

    fn div(self, rhs: V) -> Self::Output {
        Frac(self, rhs)
    }
}

/// A value of the quantity `Q` together with its unit string.
///
/// The unit string is stored as given and only resolved when the value is converted, see
/// [Values](self#values).
///
/// # Examples
///
/// ```
/// use unit_systems::SI_TABLE;
/// use unit_systems::quantities::phys_quantities::Length;
/// use unit_systems::quantities::{
///     Scalar,
///     Unit,
///     UnitRegistry,
/// };
///
/// let mut registry = UnitRegistry::default();
/// registry.insert(Length, Unit::new("nm", 1e-9));
///
/// let distance = Scalar::new(2.0, Length, "nm");
/// assert!((distance.in_unit_system(&registry, &SI_TABLE) - 2e-9).abs() < 1e-24);
/// ```
#[derive(Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Scalar<Q: PhysQuantity>(f64, Box<str>, #[cfg_attr(feature = "serde", serde(skip))] Q);

impl<Q: PhysQuantity> Clone for Scalar<Q> {
    fn clone(&self) -> Self {
        Self(self.0, self.1.clone(), Q::default())
    }
}

/// Compares the values and the unit strings as written: `"cm"` and `"CM"` are different.
impl<Q: PhysQuantity> PartialEq for Scalar<Q> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0 && self.1 == other.1
    }
}

impl<Q: PhysQuantity> Scalar<Q> {
    /// Creates a scalar of `value` in `unit`.
    ///
    /// `quantity` only selects the type `Q`. The unit is not checked until conversion.
    pub fn new(value: f64, quantity: Q, unit: impl AsRef<str>) -> Self {
        Self(value, unit.as_ref().into(), quantity)
    }

    /// Returns the value converted to the unit system `system`.
    ///
    /// The unit is resolved with `registry`. A zero value returns `0.0` without resolving the
    /// unit.
    ///
    /// # Errors
    ///
    /// Returns a [`UnitError`] if the value is nonzero and its unit cannot be resolved.
    pub fn try_in_unit_system(&self, registry: &UnitRegistry, system: &UnitSystemTable) -> Result<f64, UnitError> {
        if self.0 == 0.0 {
            return Ok(0.0);
        }

        Ok(self.0 * Q::to_unit_system_logic(&self.1, registry, system)?)
    }

    /// Returns the value converted to the unit system `system`.
    ///
    /// Same as [`Self::try_in_unit_system`], but panics on error.
    ///
    /// # Panics
    ///
    /// Panics if the value is nonzero and its unit cannot be resolved.
    pub fn in_unit_system(&self, registry: &UnitRegistry, system: &UnitSystemTable) -> f64 {
        self.try_in_unit_system(registry, system)
            .unwrap_or_else(|err| panic!("{err}"))
    }

    /// Multiplies the value by `scaling`, keeping the unit.
    pub fn scale(&mut self, scaling: f64) {
        self.0 *= scaling
    }

    /// Returns `true` if the value is greater than zero.
    pub fn is_positive(&self) -> bool {
        self.0 > 0.0
    }

    /// Returns `true` if the value is less than zero.
    pub fn is_negative(&self) -> bool {
        self.0 < 0.0
    }

    /// Returns `true` if the value is zero.
    pub fn is_zero(&self) -> bool {
        self.0 == 0.0
    }

    /// Returns the unit string as written.
    pub fn unit_name(&self) -> &str {
        &self.1
    }
}

/// A named unit and its size in SI units.
///
/// For example, the electronvolt is `Unit::new("eV", 1.602_176_634e-19)`: one eV in joules.
#[derive(Clone, Copy, Debug)]
pub struct Unit {
    /// Name used in unit strings.
    pub name: &'static str,
    /// Size of the unit in SI units.
    pub to_si: f64,
}

impl Unit {
    /// Creates a unit named `name` whose size in SI units is `to_si`.
    pub const fn new(name: &'static str, to_si: f64) -> Self {
        Self { name, to_si }
    }
}

/// The units available for each quantity.
///
/// Units are stored per quantity type and kept in the order they were added. Only quantities
/// with units of their own need entries; compound quantities resolve their parts, see
/// [Unit strings](self#unit-strings).
#[derive(Clone, Debug, Default)]
pub struct UnitRegistry(HashMap<TypeId, Vec<Unit>>);

impl UnitRegistry {
    /// Adds `unit` to the units of `Q`.
    ///
    /// `quantity` only selects the type `Q`. If a name is added twice, lookups find the first.
    pub fn insert<Q: PhysQuantity + 'static>(&mut self, _quantity: Q, unit: Unit) {
        self.0.entry(TypeId::of::<Q>()).or_default().push(unit);
    }

    /// Adds all `units` to the units of `Q`.
    ///
    /// `quantity` only selects the type `Q`.
    pub fn extend<Q: PhysQuantity + 'static>(&mut self, _quantity: Q, units: &[Unit]) {
        self.0.entry(TypeId::of::<Q>()).or_default().extend_from_slice(units);
    }

    /// Returns the units registered for `Q`.
    ///
    /// # Panics
    ///
    /// Panics if no units are registered for `Q`. [`Self::get_checked`] returns `None` instead.
    pub fn get<Q: PhysQuantity + 'static>(&self) -> &[Unit] {
        self.0
            .get(&TypeId::of::<Q>())
            .expect("No units defined for physical quantity")
    }

    /// Returns the units registered for `Q`, or `None` if there are none.
    pub fn get_checked<Q: PhysQuantity + 'static>(&self) -> Option<&[Unit]> {
        self.0.get(&TypeId::of::<Q>()).map(|x| x.as_ref())
    }

    /// Returns the unit of `Q` named `name`.
    ///
    /// Names are compared ignoring case and surrounding whitespace.
    ///
    /// # Errors
    ///
    /// Returns [`UnitError::NoUnits`] if no units are registered for `Q`, and
    /// [`UnitError::UnknownUnit`] if none of them is named `name`.
    pub fn try_get_unit<Q: PhysQuantity + 'static>(&self, name: &str) -> Result<Unit, UnitError> {
        let units = self.get_checked::<Q>().ok_or_else(|| UnitError::NoUnits {
            quantity: quantity_name::<Q>(),
        })?;

        let lowercase = name.trim().to_lowercase();
        units
            .iter()
            .find(|x| x.name.trim().to_lowercase() == lowercase)
            .copied()
            .ok_or_else(|| UnitError::UnknownUnit {
                quantity: quantity_name::<Q>(),
                unit: name.to_owned(),
                known: units.iter().map(|x| x.name).collect(),
            })
    }

    /// Returns the unit of `Q` named `name`.
    ///
    /// Same as [`Self::try_get_unit`], but panics on error.
    ///
    /// # Panics
    ///
    /// Panics if no units are registered for `Q` or none of them is named `name`.
    pub fn get_unit<Q: PhysQuantity + 'static>(&self, name: &str) -> Unit {
        self.try_get_unit::<Q>(name).unwrap_or_else(|err| panic!("{err}"))
    }
}

/// A unit registry together with a target unit system.
///
/// It converts [`Scalar`]s in one call instead of passing both to every conversion.
pub struct UnitsConverter {
    /// Units used to resolve unit strings.
    pub registry: UnitRegistry,
    /// Unit system the converted values are expressed in.
    pub target_unit_system: UnitSystemTable,
}

impl UnitsConverter {
    /// Returns the value of `scalar` in the target unit system.
    ///
    /// Equivalent to [`Scalar::try_in_unit_system`] with this converter's registry and system.
    ///
    /// # Errors
    ///
    /// Returns a [`UnitError`] if the value is nonzero and its unit cannot be resolved.
    pub fn try_scalar_value<Q: PhysQuantity>(&self, scalar: &Scalar<Q>) -> Result<f64, UnitError> {
        scalar.try_in_unit_system(&self.registry, &self.target_unit_system)
    }

    /// Returns the value of `scalar` in the target unit system.
    ///
    /// Same as [`Self::try_scalar_value`], but panics on error.
    ///
    /// # Panics
    ///
    /// Panics if the value is nonzero and its unit cannot be resolved.
    pub fn scalar_value<Q: PhysQuantity>(&self, scalar: &Scalar<Q>) -> f64 {
        scalar.in_unit_system(&self.registry, &self.target_unit_system)
    }
}

#[cfg(test)]
mod tests {
    use super::phys_quantities::*;
    use super::*;

    use cc_math_utils::assert_approx_eq;

    use crate::SI_TABLE;

    /// Registry with `J` for energy and `m`, `cm` for length; time has no units.
    fn test_registry() -> UnitRegistry {
        let mut registry = UnitRegistry::default();
        registry.insert(Energy, Unit::new("J", 1.0));
        registry.extend(Length, &[Unit::new("m", 1.0), Unit::new("cm", 1e-2)]);

        registry
    }

    fn convert<Q: PhysQuantity>(unit: &str) -> Result<f64, UnitError> {
        Q::to_unit_system_logic(unit, &test_registry(), &SI_TABLE)
    }

    #[test]
    pub fn test_quantities() {
        let k_vector = Power::<_, 1, 2>(Mass * Energy / Power::<_, 2>(Action));
        assert_eq!(k_vector.dimension_self(), Dimension::ONE / Dimension::LENGTH);
    }

    #[test]
    fn test_registered_units() {
        assert_approx_eq!(convert::<Length>("cm").unwrap(), 1e-2, 1e-15);
        assert_approx_eq!(convert::<Length>("  CM ").unwrap(), 1e-2, 1e-15);
    }

    #[test]
    fn test_compound_units() {
        // 1 J cm^2 = 1e-4 J m^2
        assert_approx_eq!(convert::<Prod<Energy, Power<Length, 2>>>("J * cm^2").unwrap(), 1e-4, 1e-14);
        // 1 J / (cm / m) = 100 J
        assert_approx_eq!(
            convert::<Frac<Energy, Frac<Length, Length>>>("J/(cm/m)").unwrap(),
            100.0,
            1e-14
        );
        // 1 J m / cm = 100 J
        assert_approx_eq!(convert::<Frac<Prod<Energy, Length>, Length>>("J*m/cm").unwrap(), 100.0, 1e-14);
        assert_approx_eq!(convert::<Inv<Length>>("cm^-1").unwrap(), 100.0, 1e-14);

        // 1 cm^(-1/2) = (1e-2)^(-1/2) m^(-1/2) = 10 m^(-1/2)
        for unit in ["cm^(-1/2)", "cm^-1/2", "(cm)^(-1/2)", "cm ^ ( -1 / 2 )", "cm^-2/4"] {
            assert_approx_eq!(convert::<Power<Length, -1, 2>>(unit).unwrap(), 10.0, 1e-14, "unit = {unit}");
        }
        assert_approx_eq!(
            convert::<Prod<Energy, Power<Length, -1, 2>>>("J * cm^(-1/2)").unwrap(),
            10.0,
            1e-14
        );
        assert_approx_eq!(
            convert::<Prod<Energy, Power<Length, -1, 2>>>("(J) * (cm^(-1/2))").unwrap(),
            10.0,
            1e-14
        );
    }

    #[test]
    fn test_unit_errors() {
        assert_eq!(
            convert::<Time>("s"),
            Err(UnitError::NoUnits {
                quantity: "Time".to_owned()
            })
        );
        assert_eq!(
            convert::<Prod<Energy, Power<Length, 2>>>("J * cmm^2"),
            Err(UnitError::UnknownUnit {
                quantity: "Length".to_owned(),
                unit: "cmm".to_owned(),
                known: vec!["m", "cm"],
            })
        );
        assert_eq!(
            convert::<Power<Length, 2>>("cm^3"),
            Err(UnitError::ExponentMismatch {
                quantity: "Length^2".to_owned(),
                unit: "cm^3".to_owned(),
                found: Ratio8::from_integer(3),
            })
        );

        let malformed = [
            "J cm^2",    // missing `*`
            "(J * cm^2", // unbalanced parentheses
            "J * cm^x",  // exponent is not a number
            "J * cm^1/0",
        ];
        for unit in malformed {
            assert!(
                matches!(
                    convert::<Prod<Energy, Power<Length, 2>>>(unit),
                    Err(UnitError::Malformed { .. })
                ),
                "unit = {unit}"
            );
        }
        // without parentheses the last `/` splits "J/cm" from "m"
        assert!(convert::<Frac<Energy, Frac<Length, Length>>>("J/cm/m").is_err());
    }

    #[test]
    fn test_scalar_conversion() {
        let registry = test_registry();

        assert_eq!(Scalar::new(0.0, Energy, "").try_in_unit_system(&registry, &SI_TABLE), Ok(0.0));
        assert!(Scalar::new(1.0, Energy, "").try_in_unit_system(&registry, &SI_TABLE).is_err());
        assert_approx_eq!(
            Scalar::new(3.0, Length, "cm").in_unit_system(&registry, &SI_TABLE),
            3e-2,
            1e-15
        );
    }

    #[test]
    #[should_panic(expected = "unknown unit \"km\" for quantity Length")]
    fn test_scalar_conversion_panics() {
        Scalar::new(1.0, Length, "km").in_unit_system(&test_registry(), &SI_TABLE);
    }

    #[test]
    fn test_compound_dimensions() {
        assert_eq!(Prod::<Energy, Length>::dimension(), Dimension::ENERGY * Dimension::LENGTH);
        assert_eq!(Frac::<Energy, Length>::dimension(), Dimension::ENERGY / Dimension::LENGTH);
        assert_eq!(Inv::<Length>::dimension(), Dimension::ONE / Dimension::LENGTH);
        assert_eq!(Power::<Length, -3, 2>::dimension(), Dimension::LENGTH.pow(Ratio8::new(-3, 2)));
        // N/M is reduced: Length^(2/4) == Length^(1/2)
        assert_eq!(Power::<Length, 2, 4>::dimension(), Power::<Length, 1, 2>::dimension());
    }

    #[test]
    fn test_quantity_debug_names() {
        // these names appear in `UnitError` messages and JSON schema names
        assert_eq!(format!("{:?}", Energy * Power::<_, 6>(Length)), "Energy*Length^6");
        assert_eq!(format!("{:?}", Energy / Length / Time), "Energy/Length/Time");
        assert_eq!(format!("{:?}", Power::<_, -1, 2>(Length)), "(Length)^(-1/2)");
    }

    #[test]
    fn test_scalar_methods() {
        let mut scalar = Scalar::new(-2.0, Length, "cm");
        assert!(scalar.is_negative() && !scalar.is_positive() && !scalar.is_zero());
        assert_eq!(scalar.unit_name(), "cm");

        scalar.scale(-1.5);
        assert_eq!(scalar, Scalar::new(3.0, Length, "cm"));
        assert!(scalar.is_positive());
        assert_eq!(scalar.clone(), scalar);

        let zero = Scalar::new(-0.0, Length, "cm");
        assert!(zero.is_zero() && !zero.is_negative() && !zero.is_positive());

        // equality compares unit strings literally, not the units they name
        assert_ne!(Scalar::new(1.0, Length, "cm"), Scalar::new(1.0, Length, "CM"));
    }

    #[test]
    fn test_unit_registry() {
        let mut registry = test_registry();
        registry.insert(Length, Unit::new("km", 1e3));

        let names: Vec<_> = registry.get::<Length>().iter().map(|u| u.name).collect();
        assert_eq!(names, ["m", "cm", "km"]);
        assert!(registry.get_checked::<Time>().is_none());

        assert_eq!(registry.get_unit::<Length>("Km").to_si, 1e3);
        assert_eq!(registry.try_get_unit::<Length>("km").map(|u| u.to_si), Ok(1e3));
        assert!(matches!(registry.try_get_unit::<Time>("s"), Err(UnitError::NoUnits { .. })));
    }

    #[test]
    #[should_panic(expected = "No units defined for physical quantity")]
    fn test_unit_registry_get_panics() {
        test_registry().get::<Time>();
    }

    #[test]
    #[should_panic(expected = "no units registered for quantity Time")]
    fn test_unit_registry_get_unit_panics() {
        test_registry().get_unit::<Time>("s");
    }

    #[test]
    fn test_units_converter() {
        // a centimetre-based system: 1 J = 1 kg m^2 / s^2 = 1e4 system units of energy
        let converter = UnitsConverter {
            registry: test_registry(),
            target_unit_system: UnitSystemTable {
                length_m: 1e-2,
                ..SI_TABLE
            },
        };

        let energy = Scalar::new(2.0, Energy, "J");
        assert_approx_eq!(converter.scalar_value(&energy), 2e4, 1e-14);
        // 1 m^-1 = 1e-2 cm^-1
        let wave_number = Scalar::new(3.0, Inv::<Length>::default(), "m^-1");
        assert_approx_eq!(converter.scalar_value(&wave_number), 3e-2, 1e-14);
        // 1 J m^2 = 1e4 * 1e4 system units
        let c2 = Scalar::new(2.0, Energy * Power::<_, 2>(Length), "J * m^2");
        assert_approx_eq!(converter.try_scalar_value(&c2).unwrap(), 2e8, 1e-14);
        // 1 m^(-1/2) = 0.1 cm^(-1/2)
        let root = Scalar::new(1.0, Power::<_, -1, 2>(Length), "m^(-1/2)");
        assert_approx_eq!(converter.scalar_value(&root), 0.1, 1e-14);

        assert!(converter.try_scalar_value(&Scalar::new(1.0, Time, "s")).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_scalar_serde() {
        // input format: a two-element array `[value, "unit"]`
        let scalar = Scalar::new(2.5, Length, "cm");
        assert_eq!(serde_json::to_string(&scalar).unwrap(), r#"[2.5,"cm"]"#);

        let parsed: Scalar<Length> = serde_json::from_str(r#"[2.5, "cm"]"#).unwrap();
        assert_eq!(parsed, scalar);

        let parsed: Scalar<Power<Length, -1, 2>> = serde_json::from_str(r#"[-1e-3, "cm^(-1/2)"]"#).unwrap();
        assert_eq!(parsed, Scalar::new(-1e-3, Power::<_, -1, 2>(Length), "cm^(-1/2)"));

        // zero values may leave the unit empty
        let parsed: Scalar<Energy> = serde_json::from_str(r#"[0, ""]"#).unwrap();
        assert!(parsed.is_zero());
        assert_eq!(parsed.unit_name(), "");

        let invalid = [
            r#"[2.5]"#,
            r#"[2.5, "cm", 1]"#,
            r#"["cm", 2.5]"#,
            r#"2.5"#,
            r#"{"0": 2.5, "1": "cm"}"#,
        ];
        for json in invalid {
            assert!(serde_json::from_str::<Scalar<Length>>(json).is_err(), "json = {json}");
        }
    }
}
