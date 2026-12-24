use std::sync::Arc;

use cc_propagator::single_channel::WFunction;

pub mod dispersion;
pub mod func_potential;
pub mod interpolated;
pub mod morse_long_range;
pub mod scaled;

/// Asymptotic (r going to infinity)
/// behavior for the [`Interaction`]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AsymptoteDep {
    Const,
    ExpVanishing,
    PowerLawVanishing(u8),
    Growing,
    Other,
    Unknown,
}

impl AsymptoteDep {
    /// Returns a rank that grows the slower the interaction vanishes, or `None` for `Other` and
    /// `Unknown`.
    ///
    /// `PowerLawVanishing(n)` ranks as `-n - 1`, so that it stays below `Growing` even for `n = 0`.
    fn rank(self) -> Option<i32> {
        match self {
            AsymptoteDep::Const => Some(i32::MIN),
            AsymptoteDep::ExpVanishing => Some(i32::MIN + 1),
            AsymptoteDep::PowerLawVanishing(n) => Some(-(n as i32) - 1),
            AsymptoteDep::Growing => Some(0),
            AsymptoteDep::Other | AsymptoteDep::Unknown => None,
        }
    }

    /// Returns the asymptotic behaviour of a sum of interactions with behaviours `self` and
    /// `other`.
    ///
    /// That is the slower vanishing of the two. If they are not comparable, the result is
    /// `Unknown` if either is `Unknown`, and `Other` otherwise.
    fn slowest(self, other: Self) -> Self {
        match self.partial_cmp(&other) {
            Some(std::cmp::Ordering::Less) => other,
            Some(_) => self,
            None if self == AsymptoteDep::Unknown || other == AsymptoteDep::Unknown => AsymptoteDep::Unknown,
            None => AsymptoteDep::Other,
        }
    }
}

impl PartialOrd for AsymptoteDep {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.rank()?.cmp(&other.rank()?))
    }
}

/// Trait for modeling interaction V(R)
/// in the Hamiltonian p^2/2m + V(R)
pub trait Interaction {
    fn value(&self, r: f64) -> f64;
    fn asymptote_dep(&self) -> AsymptoteDep;
}

/// Sum of two interactions or couplings, possibly of different types.
#[derive(Debug, Clone)]
pub struct Pair<P, V> {
    pub first: P,
    pub second: V,
}

impl<P, V> Pair<P, V> {
    pub fn new(first: P, second: V) -> Self {
        Self { first, second }
    }
}

impl<P: Interaction, V: Interaction> Interaction for Pair<P, V> {
    fn value(&self, r: f64) -> f64 {
        self.first.value(r) + self.second.value(r)
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        self.first.asymptote_dep().slowest(self.second.asymptote_dep())
    }
}

/// Sum of any number of interactions or couplings of the same type.
#[derive(Debug, Clone)]
pub struct Composite<P> {
    pub components: Vec<P>,
}

impl<P> Default for Composite<P> {
    fn default() -> Self {
        Self { components: Vec::new() }
    }
}

impl<P> Composite<P> {
    pub fn new(components: Vec<P>) -> Self {
        Self { components }
    }

    pub fn add_component(&mut self, component: P) -> &mut Self {
        self.components.push(component);

        self
    }
}

impl<P: Interaction> Interaction for Composite<P> {
    fn value(&self, r: f64) -> f64 {
        self.components.iter().fold(0., |acc, p| acc + p.value(r))
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        (self.components.iter()).fold(AsymptoteDep::Const, |slowest, c| slowest.slowest(c.asymptote_dep()))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NullInteraction;

impl Interaction for NullInteraction {
    fn value(&self, _r: f64) -> f64 {
        0.0
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        AsymptoteDep::Const
    }
}

/// Reduced centrifugal term l(l+1) / R^2
pub struct RedCentrifugal(u32);

impl RedCentrifugal {
    pub fn new(l: u32) -> Self {
        Self(l)
    }

    pub fn l(&self) -> u32 {
        self.0
    }
}

impl WFunction for RedCentrifugal {
    fn value(&self, r: f64) -> f64 {
        // identically zero for l = 0, also at r = 0 where the division would give NaN
        if self.0 == 0 {
            return 0.;
        }

        ((self.0 + 1) * self.0) as f64 / (r * r)
    }
}

/// Struct describing [`WFunction`] in a collision scenerio with
/// given mass, energy, angular momentum and interaction
pub struct CollisionWFunction<I> {
    mass: f64,
    energy: f64,
    interaction: I,
    centrifugal: RedCentrifugal,
}

impl<I: Interaction> CollisionWFunction<I> {
    pub fn new(interaction: I, mass: f64, energy: f64, l: u32) -> Self {
        Self {
            centrifugal: RedCentrifugal(l),
            mass,
            energy,
            interaction,
        }
    }

    pub fn l(&self) -> u32 {
        self.centrifugal.0
    }

    /// value without centrifugal term
    pub fn value_interaction(&self, r: f64) -> f64 {
        2.0 * self.mass * (self.energy - self.interaction.value(r))
    }

    pub fn interaction_asymptote_dep(&self) -> AsymptoteDep {
        self.interaction.asymptote_dep()
    }
}

impl<I: Interaction> WFunction for CollisionWFunction<I> {
    fn value(&self, r: f64) -> f64 {
        self.value_interaction(r) - self.centrifugal.value(r)
    }
}

/// Type erased [`Interaction`] implementation.
#[derive(Clone)]
pub struct DynInteraction(Arc<dyn Interaction + Send + Sync>);

impl std::fmt::Debug for DynInteraction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynInteraction").finish()
    }
}

impl DynInteraction {
    pub fn new<P: Interaction + 'static + Send + Sync>(potential: P) -> Self {
        Self(Arc::new(potential))
    }
}

impl Interaction for DynInteraction {
    fn value(&self, r: f64) -> f64 {
        self.0.value(r)
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        self.0.asymptote_dep()
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;
    use crate::interaction::func_potential::FuncPotential;

    use AsymptoteDep::*;

    #[test]
    fn test_asymptote_order() {
        let ordered = [
            Const,
            ExpVanishing,
            PowerLawVanishing(255),
            PowerLawVanishing(6),
            PowerLawVanishing(0),
            Growing,
        ];

        for (i, a) in ordered.iter().enumerate() {
            for (j, b) in ordered.iter().enumerate() {
                assert_eq!(a.partial_cmp(b), Some(i.cmp(&j)), "{a:?} vs {b:?}");
            }
        }

        for incomparable in [Other, Unknown] {
            assert_eq!(incomparable.partial_cmp(&Const), None);
            assert_eq!(Growing.partial_cmp(&incomparable), None);
            assert_eq!(incomparable.partial_cmp(&incomparable), None);
        }
    }

    fn with_dep(dep: AsymptoteDep) -> FuncPotential<impl Fn(f64) -> f64> {
        FuncPotential::new(|r| r, dep)
    }

    #[test]
    fn test_sum_asymptote() {
        let cases = [
            (Const, PowerLawVanishing(6), PowerLawVanishing(6)),
            (PowerLawVanishing(3), PowerLawVanishing(6), PowerLawVanishing(3)),
            (ExpVanishing, Growing, Growing),
            (Const, Unknown, Unknown),
            (Other, Unknown, Unknown),
            (Growing, Other, Other),
        ];

        for (first, second, expected) in cases {
            let pair = Pair::new(with_dep(first), with_dep(second));
            assert_eq!(pair.asymptote_dep(), expected, "{first:?} + {second:?}");

            let pair = Pair::new(with_dep(second), with_dep(first));
            assert_eq!(pair.asymptote_dep(), expected, "{second:?} + {first:?}");

            let composite = Composite::new(vec![with_dep(first), with_dep(Const), with_dep(second)]);
            assert_eq!(composite.asymptote_dep(), expected, "{first:?} + {second:?}");
        }

        let empty: Composite<NullInteraction> = Composite::new(vec![]);
        assert_eq!(empty.asymptote_dep(), Const);
        assert_eq!(empty.value(1.5), 0.0);
    }

    #[test]
    fn test_sum_value() {
        let pair = Pair::new(with_dep(Unknown), FuncPotential::new_unknown(|r| r * r));
        assert_eq!(pair.value(3.), 12.);

        let composite = Composite::new(vec![with_dep(Unknown), with_dep(Unknown), with_dep(Unknown)]);
        assert_eq!(composite.value(2.), 6.);
    }

    #[test]
    fn test_collision_w_function() {
        let (mass, energy, l) = (2.5, 0.3, 2);
        let interaction = FuncPotential::new(|r| 1. / r, PowerLawVanishing(1));
        let w = CollisionWFunction::new(interaction, mass, energy, l);

        assert_eq!(w.l(), l);
        assert_eq!(w.interaction_asymptote_dep(), PowerLawVanishing(1));

        for r in [0.5, 1., 7.] {
            // W = 2m (E - V) - l(l + 1) / r^2
            let w_interaction = 2. * mass * (energy - 1. / r);
            assert_approx_eq!(w.value_interaction(r), w_interaction, 1e-15, "r = {r}");
            assert_approx_eq!(w.value(r), w_interaction - 6. / (r * r), 1e-15, "r = {r}");
        }

        let centrifugal = RedCentrifugal::new(3);
        assert_eq!(centrifugal.l(), 3);
        assert_eq!(centrifugal.value(2.), 3.);
    }

    #[test]
    fn test_centrifugal_s_wave_at_origin() {
        assert_eq!(RedCentrifugal::new(0).value(0.), 0.);
    }

    #[test]
    fn test_null_and_dyn_interaction() {
        assert_eq!(NullInteraction.value(1.), 0.);
        assert_eq!(NullInteraction.asymptote_dep(), Const);

        let dynamic = DynInteraction::new(FuncPotential::new(|r| 2. * r, ExpVanishing)).clone();
        assert_eq!(dynamic.value(1.5), 3.);
        assert_eq!(dynamic.asymptote_dep(), ExpVanishing);
    }
}
