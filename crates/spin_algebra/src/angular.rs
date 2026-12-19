use clebsch_gordan::half_integer::{
    HalfI32,
    HalfU32,
};

use crate::{
    Multiplet,
    Spin,
    SpinLike,
    SpinMagLike,
};

#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct Angular {
    pub l: HalfU32,
    pub m: HalfI32,
}

impl std::fmt::Debug for Angular {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.l, self.m)
    }
}

impl SpinMagLike for Angular {
    #[inline]
    fn s(&self) -> HalfU32 {
        self.l
    }
}

impl SpinLike for Angular {
    #[inline]
    fn m(&self) -> HalfI32 {
        self.m
    }
}

impl Multiplet for Angular {
    type Magnitude = HalfU32;

    fn magnitude(&self) -> HalfU32 {
        self.l
    }
}

impl From<Spin> for Angular {
    fn from(value: Spin) -> Self {
        assert!(value.s.double_value() & 1 == 0, "Can only convert integers");
        assert!(value.m.double_value() & 1 == 0, "Can only convert integers");

        Self { l: value.s, m: value.m }
    }
}

impl From<Angular> for Spin {
    fn from(val: Angular) -> Spin {
        Spin::new(val.l, val.m)
    }
}

impl Angular {
    pub fn new(l: u32, m: i32) -> Self {
        Self {
            l: l.into(),
            m: m.into(),
        }
    }

    pub fn l_value(&self) -> u32 {
        self.l.double_value() / 2
    }

    pub fn m_value(&self) -> i32 {
        self.m.double_value() / 2
    }
}

pub fn angular_range(l_max: u32) -> Vec<Angular> {
    (0..=l_max).map(|x| Angular::new(x, 0)).collect()
}

#[cfg(test)]
mod tests {
    use clebsch_gordan::{
        hi32,
        hu32,
    };

    use super::*;

    #[test]
    fn test_angular() {
        let angular = Angular::new(3, -2);

        assert_eq!(angular.l, hu32!(3));
        assert_eq!(angular.m, hi32!(-2));
        assert_eq!(angular.l_value(), 3);
        assert_eq!(angular.m_value(), -2);
        assert_eq!(angular.s(), hu32!(3));
        assert_eq!(angular.m(), hi32!(-2));
    }

    #[test]
    fn test_spin_conversion() {
        let spin = Spin::new(hu32!(2), hi32!(-1));
        let angular = Angular::from(spin);

        assert_eq!(angular, Angular::new(2, -1));
        assert_eq!(Spin::from(angular), spin);
    }

    #[test]
    #[should_panic(expected = "Can only convert integers")]
    fn test_spin_conversion_half_integer() {
        let _ = Angular::from(Spin::new(hu32!(1 / 2), hi32!(1 / 2)));
    }

    #[test]
    fn test_angular_range() {
        assert_eq!(angular_range(0), [Angular::new(0, 0)]);
        assert_eq!(angular_range(2), [Angular::new(0, 0), Angular::new(1, 0), Angular::new(2, 0)]);
    }
}
