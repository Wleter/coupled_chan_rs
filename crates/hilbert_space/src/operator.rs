//! Brakets of factor states and the downcast helper for type-erased labels.

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct Braket<T> {
    pub bra: T,
    pub ket: T,
}

impl<T> Braket<T> {
    pub fn new(bra: T, ket: T) -> Self {
        Self { bra, ket }
    }
}

impl<T: Copy> Braket<T> {
    pub fn map<V>(&self, f: impl Fn(T) -> V) -> Braket<V> {
        Braket {
            bra: f(self.bra),
            ket: f(self.ket),
        }
    }
}

impl<T: PartialEq> Braket<T> {
    pub fn is_diagonal(&self) -> bool {
        self.ket == self.bra
    }
}

pub fn kron_delta<T: PartialEq, const N: usize>(brakets: [Braket<T>; N]) -> f64 {
    if brakets.iter().all(|x| x.is_diagonal()) { 1.0 } else { 0.0 }
}

/// Macro for casting given value into known variant
/// # Syntax
/// - `cast_variant!($value, $type)`
#[macro_export]
macro_rules! cast_variant {
    ($value:expr, $type:ty) => {{
        $value
            .downcast_ref::<$type>()
            .unwrap_or_else(|| panic!("Could not downcast value to `{}`", std::any::type_name::<$type>()))
    }};
}

#[cfg(test)]
mod tests {
    use std::any::Any;

    use super::*;

    #[test]
    fn test_braket() {
        let braket = Braket::new(1, 2);
        assert_eq!(braket.bra, 1);
        assert_eq!(braket.ket, 2);
        assert!(!braket.is_diagonal());
        assert!(Braket::new(3, 3).is_diagonal());

        assert_eq!(braket.map(|x| 10 * x), Braket::new(10, 20));
    }

    #[test]
    fn test_kron_delta() {
        assert_eq!(kron_delta::<i32, 0>([]), 1.0);
        assert_eq!(kron_delta([Braket::new(1, 1), Braket::new(2, 2)]), 1.0);
        assert_eq!(kron_delta([Braket::new(1, 1), Braket::new(2, 3)]), 0.0);
        assert_eq!(kron_delta([Braket::new(1, 2), Braket::new(2, 2)]), 0.0);
    }

    #[test]
    fn test_cast_variant() {
        let value: &dyn Any = &1u32;

        assert_eq!(*crate::cast_variant!(value, u32), 1);
    }

    #[test]
    #[should_panic(expected = "Could not downcast value to `i32`")]
    fn test_cast_variant_wrong_type() {
        let value: &dyn Any = &1u32;

        crate::cast_variant!(value, i32);
    }
}
