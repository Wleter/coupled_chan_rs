use crate::dimension::Ratio8;

/// The error type for resolving a unit string of a physical quantity.
///
/// Returned by [`PhysQuantity::to_unit_system_logic`] and the fallible conversion methods built on
/// it. `quantity` fields hold the `Debug` form of the quantity type (e.g. `Energy*Length^6`), and
/// `unit` fields the part of the unit string that could not be resolved.
///
/// [`PhysQuantity::to_unit_system_logic`]: crate::quantities::PhysQuantity::to_unit_system_logic
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum UnitError {
    /// The registry has no units for the quantity.
    #[error("no units registered for quantity {quantity}")]
    NoUnits { quantity: String },

    /// The unit name is not registered for the quantity.
    #[error("unknown unit \"{unit}\" for quantity {quantity}, expected one of: {}", known.join(", "))]
    UnknownUnit {
        quantity: String,
        unit: String,
        known: Vec<&'static str>,
    },

    /// The unit string does not have the structure required by a compound quantity.
    #[error("malformed unit \"{unit}\" for quantity {quantity}: expected {expected}")]
    Malformed {
        quantity: String,
        unit: String,
        expected: &'static str,
    },

    /// The exponent in the unit string differs from the exponent of the quantity type.
    #[error("exponent {found} in unit \"{unit}\" does not match quantity {quantity}")]
    ExponentMismatch { quantity: String, unit: String, found: Ratio8 },
}
