use std::f64::consts::PI;

use spline_interpolation::UniformSpline;

use crate::interaction::{
    AsymptoteDep,
    Interaction,
};
pub use spline_interpolation;

#[derive(Clone)]
pub struct InterpolatedPotential(pub UniformSpline);

impl Interaction for InterpolatedPotential {
    fn value(&self, r: f64) -> f64 {
        self.0.eval(r)
    }

    fn asymptote_dep(&self) -> super::AsymptoteDep {
        AsymptoteDep::Unknown
    }
}

#[derive(Clone, Debug)]
pub struct Transitioned<P, V, F>
where
    P: Interaction,
    V: Interaction,
    F: Fn(f64) -> f64,
{
    pub near: P,
    pub far: V,
    transition: F,
}

impl<P, V, F> Transitioned<P, V, F>
where
    P: Interaction,
    V: Interaction,
    F: Fn(f64) -> f64,
{
    /// Creates new transitioned interaction where transition
    /// is a function r -> [0, 1]. 0 correspond to only near interaction
    /// and 1 correspond to only far interaction
    pub fn new(near: P, far: V, transition: F) -> Self {
        Self { near, far, transition }
    }
}

impl<P, V, F> Interaction for Transitioned<P, V, F>
where
    P: Interaction,
    V: Interaction,
    F: Fn(f64) -> f64,
{
    fn value(&self, r: f64) -> f64 {
        let a = (self.transition)(r);
        assert!((0. ..=1.).contains(&a), "transition {a} at r = {r} is outside [0, 1]");

        if a == 0. {
            self.near.value(r)
        } else if a == 1. {
            self.far.value(r)
        } else {
            (1. - a) * self.near.value(r) + a * self.far.value(r)
        }
    }

    fn asymptote_dep(&self) -> AsymptoteDep {
        self.far.asymptote_dep()
    }
}

/// Creates transition of the form
/// 1/2 + 1/4 * sin(x) * (3 - sin^2(x))
///
/// x is in range [-pi/2, pi/2] for r in [a, b]
///
/// for r <= a it is 0 for r >= b it is 1
pub fn sin_transition(a: f64, b: f64) -> impl Fn(f64) -> f64 + Clone {
    assert!(a < b, "0 width sin transition range");

    move |r| {
        if r <= a {
            0.
        } else if r >= b {
            1.
        } else {
            let x = ((r - b) - (a - r)) / (b - a);
            0.5 + 0.25 * f64::sin(PI / 2. * x) * (3. - f64::sin(PI / 2. * x).powi(2))
        }
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use spline_interpolation::SplineBuilder;

    use super::*;
    use crate::interaction::func_potential::FuncPotential;

    /// An interpolating cubic spline reproduces a cubic exactly, also between the nodes.
    #[test]
    fn test_interpolated_potential() {
        let cubic = |r: f64| 1. - 0.5 * r + 0.1 * r.powi(3);
        let (r_start, r_end, n) = (1., 5., 9);
        let values: Vec<f64> = (0..n)
            .map(|i| cubic(r_start + (r_end - r_start) * i as f64 / (n - 1) as f64))
            .collect();

        let potential = InterpolatedPotential(SplineBuilder::new_uniform(r_start, r_end, n, &values).build());

        for i in 0..=40 {
            let r = r_start + (r_end - r_start) * i as f64 / 40.;
            assert_approx_eq!(potential.value(r), cubic(r), 1e-12, "r = {r}");
        }
        assert_eq!(potential.asymptote_dep(), AsymptoteDep::Unknown);
    }

    #[test]
    fn test_sin_transition() {
        let (a, b) = (2., 6.);
        let transition = sin_transition(a, b);

        assert_eq!(transition(1.), 0.);
        assert_eq!(transition(a), 0.);
        assert_eq!(transition(b), 1.);
        assert_eq!(transition(7.), 1.);
        assert_approx_eq!(transition(4.), 0.5, 1e-15);

        // continuous at both ends, monotonic and symmetric about the midpoint
        assert_approx_eq!(transition(a + 1e-6), 0., 1e-10);
        assert_approx_eq!(transition(b - 1e-6), 1., 1e-10);
        let values: Vec<f64> = (0..=40).map(|i| transition(a + 0.1 * i as f64)).collect();
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
        for r in [2.5, 3., 3.7] {
            assert_approx_eq!(transition(r) + transition(2. * 4. - r), 1., 1e-15, "r = {r}");
        }
    }

    #[test]
    #[should_panic(expected = "0 width sin transition range")]
    fn test_sin_transition_empty_range() {
        let _ = sin_transition(2., 2.);
    }

    #[test]
    fn test_transitioned() {
        let near = FuncPotential::new_unknown(|_| 1.);
        let far = FuncPotential::new(|_| 3., AsymptoteDep::Const);
        let transitioned = Transitioned::new(near, far, sin_transition(2., 6.));

        assert_eq!(transitioned.value(1.), 1.);
        assert_eq!(transitioned.value(7.), 3.);
        assert_approx_eq!(transitioned.value(4.), 2., 1e-15);
        assert_eq!(transitioned.asymptote_dep(), AsymptoteDep::Const);
    }

    #[test]
    #[should_panic(expected = "transition 2 at r = 1 is outside [0, 1]")]
    fn test_transition_out_of_range() {
        let transitioned = Transitioned::new(FuncPotential::new_unknown(|_| 1.), FuncPotential::new_unknown(|_| 3.), |_| 2.);

        transitioned.value(1.);
    }
}
