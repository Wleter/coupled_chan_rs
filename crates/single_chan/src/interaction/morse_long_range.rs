use crate::interaction::dispersion::PowerLaw;
use crate::interaction::{
    AsymptoteDep,
    Interaction,
};

#[derive(Clone, Debug)]
pub struct MorseLongRangeBuilder {
    pub d0: f64,
    pub r_e: f64,
    pub tail: Vec<PowerLaw>,

    pub p: Option<i32>,
    pub q: Option<i32>,

    pub r_ref: Option<f64>,
    pub rho: Option<f64>,
    pub betas: Vec<f64>,
}

impl MorseLongRangeBuilder {
    pub fn new(d0: f64, r_e: f64, tail: Vec<PowerLaw>) -> Self {
        assert!(!tail.is_empty(), "Tail is empty");
        for t in &tail {
            assert!(
                matches!(t.asymptote_dep(), AsymptoteDep::PowerLawVanishing(_)),
                "Tail should be power law vanishing"
            )
        }

        Self {
            d0,
            tail,
            p: None,
            q: None,
            r_ref: None,
            r_e,
            rho: None,
            betas: vec![],
        }
    }

    pub fn set_betas(self, betas: Vec<f64>) -> Self {
        Self { betas, ..self }
    }

    pub fn set_params(self, p: i32, q: i32, r_ref: f64, rho: f64) -> Self {
        Self {
            p: Some(p),
            q: Some(q),
            r_ref: Some(r_ref),
            rho: Some(rho),
            ..self
        }
    }

    pub fn build(self) -> MorseLongRange {
        let p = self.p.expect("`p` is not set, call `set_params` before `build`");
        let q = self.q.expect("`q` is not set, call `set_params` before `build`");
        let r_ref = self.r_ref.expect("`r_ref` is not set, call `set_params` before `build`");
        let r_e = self.r_e;
        let rho = self.rho;
        let betas = self.betas;

        let tail_re: f64 = if let Some(rho) = rho {
            self.tail
                .iter()
                .map(|tail| douketis_damping(r_e, rho, -tail.n) * tail.value(r_e))
                .sum()
        } else {
            self.tail.iter().map(|tail| tail.value(r_e)).sum()
        };

        let b_inf = (2.0f64 * self.d0 / tail_re).ln();

        MorseLongRange {
            d0: self.d0,
            tail: self.tail,
            p,
            q,
            r_ref,
            r_e,
            rho,
            betas,
            b_inf,
            tail_re,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MorseLongRange {
    d0: f64,
    tail: Vec<PowerLaw>,
    p: i32,
    q: i32,
    r_ref: f64,
    r_e: f64,
    rho: Option<f64>,
    betas: Vec<f64>,
    b_inf: f64,

    tail_re: f64,
}

impl MorseLongRange {
    fn u_lr(&self, r: f64) -> f64 {
        if let Some(rho) = self.rho {
            self.tail
                .iter()
                .map(|tail| douketis_damping(r, rho, -tail.n) * tail.value(r))
                .sum()
        } else {
            self.tail.iter().map(|tail| tail.value(r)).sum()
        }
    }

    fn beta(&self, r: f64) -> f64 {
        let y_p = y_func(r, self.p, self.r_ref);
        let y_q = y_func(r, self.q, self.r_ref);

        let beta_factor = self
            .betas
            .iter()
            .enumerate()
            .map(|(i, beta)| beta * y_q.powi(i as i32))
            .sum::<f64>();

        self.b_inf * y_p + (1. - y_p) * beta_factor
    }
}

impl Interaction for MorseLongRange {
    fn value(&self, r: f64) -> f64 {
        let exponent = (-self.beta(r) * y_func(r, self.p, self.r_e)).exp();

        self.d0 * (1. - self.u_lr(r) / self.tail_re * exponent).powi(2) - self.d0
    }

    fn asymptote_dep(&self) -> super::AsymptoteDep {
        let smallest = self.tail.iter().min_by_key(|x| {
            if let AsymptoteDep::PowerLawVanishing(w) = x.asymptote_dep() {
                w
            } else {
                unreachable!("builder asserts power law vanishing")
            }
        });

        // builder asserts at least 1 element
        smallest.unwrap().asymptote_dep()
    }
}

#[inline]
fn douketis_damping(r: f64, rho: f64, m: i32) -> f64 {
    (1. - (-(3.3 + 0.423 * rho * r) * rho * r / (m as f64)).exp()).powi(m - 1)
}

#[inline]
fn y_func(r: f64, n: i32, x: f64) -> f64 {
    (r.powi(n) - x.powi(n)) / (r.powi(n) + x.powi(n))
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;

    const D0: f64 = 0.01;
    const R_E: f64 = 8.;

    fn tail() -> Vec<PowerLaw> {
        vec![PowerLaw::new(3000., -6), PowerLaw::new(2e5, -8)]
    }

    fn builder() -> MorseLongRangeBuilder {
        MorseLongRangeBuilder::new(D0, R_E, tail())
            .set_params(4, 3, 9., 0.4)
            .set_betas(vec![-0.3, 0.1, 0.05])
    }

    #[test]
    fn test_morse_long_range() {
        let u_lr = |r: f64| tail().iter().map(|t| t.value(r)).sum::<f64>();

        for (name, builder) in [
            ("undamped", MorseLongRangeBuilder { rho: None, ..builder() }),
            ("damped", builder()),
        ] {
            let potential = builder.build();

            // well depth -d0 at r_e
            assert_approx_eq!(potential.value(R_E), -D0, 1e-13, "{name}");
            assert!(
                potential.value(0.95 * R_E) > -D0 && potential.value(1.05 * R_E) > -D0,
                "{name}"
            );

            // V -> -u_LR(r) (1 - u_LR(r) / (4 d0)) at large r; at r = 200 the switching functions
            // y_p, y_q still differ from 1 by ~1e-5, which bounds the agreement
            let r = 200.;
            let expected = -u_lr(r) * (1. - u_lr(r) / (4. * D0));
            assert_approx_eq!(potential.value(r), expected, 1e-5, "{name}");

            assert_eq!(potential.asymptote_dep(), AsymptoteDep::PowerLawVanishing(6), "{name}");
        }
    }

    #[test]
    #[should_panic(expected = "`p` is not set, call `set_params` before `build`")]
    fn test_build_without_params() {
        MorseLongRangeBuilder::new(D0, R_E, tail()).build();
    }

    #[test]
    #[should_panic(expected = "Tail should be power law vanishing")]
    fn test_growing_tail() {
        MorseLongRangeBuilder::new(D0, R_E, vec![PowerLaw::new(1., 2)]);
    }

    #[test]
    #[should_panic(expected = "Tail is empty")]
    fn test_empty_tail() {
        MorseLongRangeBuilder::new(D0, R_E, vec![]);
    }
}
