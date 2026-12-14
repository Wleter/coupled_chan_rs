//! Physical dimensions.
//!
//! A [`Dimension`] describes the kind of a quantity as exponents of seven base quantities:
//!
//! | Symbol | Base quantity       |
//! |--------|---------------------|
//! | `M`    | mass                |
//! | `L`    | length              |
//! | `t`    | time                |
//! | `e`    | electric charge     |
//! | `T`    | temperature         |
//! | `N`    | amount of substance |
//! | `J`    | luminous intensity  |
//!
//! The base quantities are those of the SI, except that electric charge replaces electric
//! current; in atomic units the elementary charge is a base unit. Exponents are fractions, so
//! that quantities like `Length^(-1/2)` have a dimension too.

use num_rational::Ratio;
use num_traits::Pow;
use std::ops::{
    Div,
    Mul,
};

/// The exponent type of a [`Dimension`].
pub type Ratio8 = Ratio<i8>;

/// A physical dimension: the exponent of each base quantity.
///
/// Common dimensions are available as constants ([`Self::ENERGY`], ...). Others are built with
/// arithmetic, which acts on the exponents: `*` and `/` add and subtract them, and [`Pow`] with
/// an `i8` or [`Ratio8`] multiplies them.
///
/// `Display` prints the exponents in the order of the [module table](self), e.g.
/// `{[M^1 L^2 t^-2 e^0 T^0 N^0 J^0]}` for energy.
///
/// # Examples
///
/// ```
/// use num_traits::Pow;
/// use unit_systems::dimension::{
///     Dimension,
///     Ratio8,
/// };
///
/// let force = Dimension::MASS * Dimension::LENGTH / Dimension::TIME.pow(2i8);
/// assert_eq!(force, Dimension::FORCE);
///
/// // wave vector sqrt(2 m E) / hbar
/// let k = (Dimension::MASS * Dimension::ENERGY).pow(Ratio8::new(1, 2)) / Dimension::ACTION;
/// assert_eq!(k, Dimension::ONE / Dimension::LENGTH);
/// assert_eq!(k.to_string(), "{[M^0 L^-1 t^0 e^0 T^0 N^0 J^0]}");
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Dimension {
    /// Exponent of mass.
    pub mass: Ratio8,
    /// Exponent of length.
    pub length: Ratio8,
    /// Exponent of time.
    pub time: Ratio8,
    /// Exponent of electric charge.
    pub charge: Ratio8,
    /// Exponent of temperature.
    pub temperature: Ratio8,
    /// Exponent of amount of substance.
    pub amount: Ratio8,
    /// Exponent of luminous intensity.
    pub luminous_intensity: Ratio8,
}

impl std::fmt::Debug for Dimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Dimension {self}")
    }
}

impl std::fmt::Display for Dimension {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{{[M^{} L^{} t^{} e^{} T^{} N^{} J^{}]}}",
            self.mass, self.length, self.time, self.charge, self.temperature, self.amount, self.luminous_intensity
        )
    }
}

impl Dimension {
    /// No dimension: all exponents zero.
    pub const DIMENSIONLESS: Self = Self::new(0, 0, 0, 0, 0, 0, 0);
    /// Alias of [`Self::DIMENSIONLESS`].
    pub const ONE: Self = Self::DIMENSIONLESS;

    /// Mass `M`.
    pub const MASS: Self = Self::new(1, 0, 0, 0, 0, 0, 0);
    /// Length `L`.
    pub const LENGTH: Self = Self::new(0, 1, 0, 0, 0, 0, 0);
    /// Time `t`.
    pub const TIME: Self = Self::new(0, 0, 1, 0, 0, 0, 0);
    /// Electric charge `e`.
    pub const CHARGE: Self = Self::new(0, 0, 0, 1, 0, 0, 0);
    /// Temperature `T`.
    pub const TEMPERATURE: Self = Self::new(0, 0, 0, 0, 1, 0, 0);
    /// Amount of substance `N`.
    pub const AMOUNT: Self = Self::new(0, 0, 0, 0, 0, 1, 0);
    /// Luminous intensity `J`.
    pub const LUMINOUS_INTENSITY: Self = Self::new(0, 0, 0, 0, 0, 0, 1);

    /// Velocity, `L t^-1`.
    pub const VELOCITY: Self = Self::new(0, 1, -1, 0, 0, 0, 0);
    /// Acceleration, `L t^-2`.
    pub const ACCELERATION: Self = Self::new(0, 1, -2, 0, 0, 0, 0);
    /// Force, `M L t^-2`.
    pub const FORCE: Self = Self::new(1, 1, -2, 0, 0, 0, 0);
    /// Energy, `M L^2 t^-2`.
    pub const ENERGY: Self = Self::new(1, 2, -2, 0, 0, 0, 0);
    /// Action (energy × time, e.g. `ħ`), `M L^2 t^-1`.
    pub const ACTION: Self = Self::new(1, 2, -1, 0, 0, 0, 0);
    /// Area, `L^2`.
    pub const SURFACE: Self = Self::new(0, 2, 0, 0, 0, 0, 0);
    /// Volume, `L^3`.
    pub const VOLUME: Self = Self::new(0, 3, 0, 0, 0, 0, 0);
    /// Mass density, `M L^-3`.
    pub const DENSITY: Self = Self::new(1, -3, 0, 0, 0, 0, 0);

    /// Electric current, `e t^-1`.
    pub const CURRENT: Self = Self::new(0, 0, -1, 1, 0, 0, 0);
    /// Electric potential, energy per charge, `M L^2 t^-2 e^-1`.
    pub const VOLTAGE: Self = Self::new(1, 2, -2, -1, 0, 0, 0);
    /// Magnetic flux density, `M t^-1 e^-1`.
    pub const MAGNETIC_FIELD: Self = Self::new(1, 0, -1, -1, 0, 0, 0);
    /// Electric field, `M L t^-2 e^-1`.
    pub const ELECTRIC_FIELD: Self = Self::new(1, 1, -2, -1, 0, 0, 0);

    /// Magnetic dipole moment, energy per magnetic field, `L^2 t^-1 e`.
    pub const MAGNETIC_DIPOLE: Self = Self::new(0, 2, -1, 1, 0, 0, 0);
    /// Electric dipole moment, charge × length, `L e`.
    pub const ELECTRIC_DIPOLE: Self = Self::new(0, 1, 0, 1, 0, 0, 0);

    /// Creates a dimension from rational exponents, in the order of the fields.
    pub const fn new_fractional(
        mass: Ratio8,
        length: Ratio8,
        time: Ratio8,
        charge: Ratio8,
        temperature: Ratio8,
        amount: Ratio8,
        luminous_intensity: Ratio8,
    ) -> Self {
        Self {
            mass,
            length,
            time,
            charge,
            temperature,
            amount,
            luminous_intensity,
        }
    }

    /// Creates a dimension from integer exponents, in the order of the fields.
    pub const fn new(
        mass: i8,
        length: i8,
        time: i8,
        charge: i8,
        temperature: i8,
        amount: i8,
        luminous_intensity: i8,
    ) -> Self {
        Self {
            mass: Ratio::new_raw(mass, 1),
            length: Ratio::new_raw(length, 1),
            time: Ratio::new_raw(time, 1),
            charge: Ratio::new_raw(charge, 1),
            temperature: Ratio::new_raw(temperature, 1),
            amount: Ratio::new_raw(amount, 1),
            luminous_intensity: Ratio::new_raw(luminous_intensity, 1),
        }
    }
}

impl Mul for Dimension {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::new_fractional(
            self.mass + rhs.mass,
            self.length + rhs.length,
            self.time + rhs.time,
            self.charge + rhs.charge,
            self.temperature + rhs.temperature,
            self.amount + rhs.amount,
            self.luminous_intensity + rhs.luminous_intensity,
        )
    }
}

impl Div for Dimension {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        Self::new_fractional(
            self.mass - rhs.mass,
            self.length - rhs.length,
            self.time - rhs.time,
            self.charge - rhs.charge,
            self.temperature - rhs.temperature,
            self.amount - rhs.amount,
            self.luminous_intensity - rhs.luminous_intensity,
        )
    }
}

impl Pow<Ratio8> for Dimension {
    type Output = Self;

    fn pow(self, rhs: Ratio8) -> Self::Output {
        Self::new_fractional(
            self.mass * rhs,
            self.length * rhs,
            self.time * rhs,
            self.charge * rhs,
            self.temperature * rhs,
            self.amount * rhs,
            self.luminous_intensity * rhs,
        )
    }
}

impl Pow<i8> for Dimension {
    type Output = Self;

    fn pow(self, rhs: i8) -> Self::Output {
        Self::new_fractional(
            self.mass * rhs,
            self.length * rhs,
            self.time * rhs,
            self.charge * rhs,
            self.temperature * rhs,
            self.amount * rhs,
            self.luminous_intensity * rhs,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    pub fn test_dimensions() {
        let velocity = Dimension::LENGTH / Dimension::TIME;
        assert_eq!(velocity, Dimension::VELOCITY);
        let acceleration = velocity / Dimension::TIME;
        assert_eq!(acceleration, Dimension::ACCELERATION);
        let force = Dimension::MASS * acceleration;
        assert_eq!(force, Dimension::FORCE);
        let energy = force * Dimension::LENGTH;
        assert_eq!(energy, Dimension::ENERGY);
        let surface = Dimension::LENGTH.pow(2);
        assert_eq!(surface, Dimension::SURFACE);
        let volume = Dimension::LENGTH.pow(3);
        assert_eq!(volume, Dimension::VOLUME);
        let density = Dimension::MASS / volume;
        assert_eq!(density, Dimension::DENSITY);

        let current = Dimension::CHARGE / Dimension::TIME;
        assert_eq!(current, Dimension::CURRENT);
        let voltage = Dimension::ELECTRIC_FIELD * Dimension::LENGTH;
        assert_eq!(voltage, Dimension::VOLTAGE);

        let electric_field = Dimension::FORCE / Dimension::CHARGE;
        assert_eq!(electric_field, Dimension::ELECTRIC_FIELD);
        let magnetic_field = Dimension::FORCE / Dimension::CHARGE / Dimension::VELOCITY;
        assert_eq!(magnetic_field, Dimension::MAGNETIC_FIELD);

        let electric_dipole = Dimension::ENERGY / Dimension::ELECTRIC_FIELD;
        assert_eq!(electric_dipole, Dimension::ELECTRIC_DIPOLE);
        let magnetic_dipole = Dimension::ENERGY / Dimension::MAGNETIC_FIELD;
        assert_eq!(magnetic_dipole, Dimension::MAGNETIC_DIPOLE);
        let action = Dimension::ENERGY * Dimension::TIME;
        assert_eq!(action, Dimension::ACTION);
    }

    #[test]
    fn test_fractional_dimensions() {
        let half = Ratio8::new(1, 2);
        let sqrt_energy = Dimension::ENERGY.pow(half);
        let expected = Dimension::new_fractional(
            half,
            Ratio8::from_integer(1),
            Ratio8::from_integer(-1),
            Ratio8::from_integer(0),
            Ratio8::from_integer(0),
            Ratio8::from_integer(0),
            Ratio8::from_integer(0),
        );
        assert_eq!(sqrt_energy, expected);
        assert_eq!(sqrt_energy * sqrt_energy, Dimension::ENERGY);

        // wave vector sqrt(M E) / hbar is an inverse length
        let k = (Dimension::MASS * Dimension::ENERGY).pow(half) / Dimension::ACTION;
        assert_eq!(k, Dimension::ONE / Dimension::LENGTH);

        // integer and ratio powers agree, including negative ones
        assert_eq!(
            Dimension::VELOCITY.pow(-2i8),
            Dimension::VELOCITY.pow(Ratio8::from_integer(-2))
        );
        assert_eq!(Dimension::VELOCITY.pow(-1i8), Dimension::TIME / Dimension::LENGTH);
        assert_eq!(Dimension::FORCE.pow(0i8), Dimension::DIMENSIONLESS);
    }

    #[test]
    fn test_dimension_format() {
        assert_eq!(Dimension::ENERGY.to_string(), "{[M^1 L^2 t^-2 e^0 T^0 N^0 J^0]}");
        assert_eq!(
            format!("{:?}", Dimension::LENGTH.pow(Ratio8::new(-3, 2))),
            "Dimension {[M^0 L^-3/2 t^0 e^0 T^0 N^0 J^0]}"
        );
    }
}
