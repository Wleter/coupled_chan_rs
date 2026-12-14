use crate::dimension::Ratio8;

/// The error type for unit strings that cannot be resolved.
///
/// Returned by the `try_*` conversion methods. Each variant names the quantity (as written in
/// Rust, e.g. `Energy*Length^6`) and the part of the unit string that failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum UnitError {
    /// The registry has no units for the quantity.
    #[error("no units registered for quantity {quantity}")]
    NoUnits {
        /// Name of the quantity.
        quantity: String,
    },

    /// The unit name is not registered for the quantity.
    #[error("unknown unit \"{unit}\" for quantity {quantity}, expected one of: {}", known.join(", "))]
    UnknownUnit {
        /// Name of the quantity.
        quantity: String,
        /// Unit name as given.
        unit: String,
        /// Names registered for the quantity, in registration order.
        known: Vec<&'static str>,
    },

    /// The unit string does not have the structure required by a compound quantity.
    #[error("malformed unit \"{unit}\" for quantity {quantity}: expected {expected}")]
    Malformed {
        /// Name of the compound quantity.
        quantity: String,
        /// Unit string passed to the compound quantity.
        unit: String,
        /// Description of the expected form.
        expected: &'static str,
    },

    /// The exponent in the unit string differs from the exponent of the quantity type.
    #[error("exponent {found} in unit \"{unit}\" does not match quantity {quantity}")]
    ExponentMismatch {
        /// Name of the power quantity, showing the expected exponent.
        quantity: String,
        /// Unit string passed to the power quantity.
        unit: String,
        /// Exponent parsed from the unit string, reduced.
        found: Ratio8,
    },
}
