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

/// Douketis damping `D_m(r) = [1 - exp(-3.30 ρr / m - 0.423 (ρr)² / √m)]^(m - 1)` of the `r^-m`
/// tail term, Le Roy et al., Mol. Phys. 109, 435 (2011).
#[inline]
fn douketis_damping(r: f64, rho: f64, m: i32) -> f64 {
    let m_f64 = m as f64;
    let rho_r = rho * r;

    (1. - f64::exp(-3.3 * rho_r / m_f64 - 0.423 * rho_r * rho_r / m_f64.sqrt())).powi(m - 1)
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

            // minimum at r_e: central difference with error ~ h^2 V''' / 6
            let h = 1e-4;
            let derivative = (potential.value(R_E + h) - potential.value(R_E - h)) / (2. * h);
            assert_approx_eq!(derivative, 0., 1e-10, "{name}");
        }
    }

    /// At `r = r_ref` both `y_p(r; r_ref)` and `y_q(r; r_ref)` vanish, so `β(r_ref) = β_0` and
    /// `V(r_ref) = d0 (1 - u_LR(r_ref) / u_LR(r_e) e^(-β_0 y_p(r_ref; r_e)))² - d0`.
    #[test]
    fn test_morse_long_range_at_r_ref() {
        let builder = MorseLongRangeBuilder { rho: None, ..builder() };
        let (r_ref, beta_0, p) = (builder.r_ref.unwrap(), builder.betas[0], builder.p.unwrap());
        let potential = builder.build();

        let u_lr = |r: f64| tail().iter().map(|t| t.value(r)).sum::<f64>();
        let y_p = (r_ref.powi(p) - R_E.powi(p)) / (r_ref.powi(p) + R_E.powi(p));
        let expected = D0 * (1. - u_lr(r_ref) / u_lr(R_E) * (-beta_0 * y_p).exp()).powi(2) - D0;

        assert_approx_eq!(potential.value(r_ref), expected, 1e-13);
    }

    /// References: the formula of Le Roy et al., Mol. Phys. 109, 435 (2011), evaluated with 30
    /// digit decimal arithmetic.
    #[test]
    fn test_douketis_damping() {
        assert_approx_eq!(douketis_damping(1., 1., 6), 0.036_071_025_431_817_2, 1e-14);
        assert_approx_eq!(douketis_damping(5., 0.5, 8), 0.347_865_940_151_183, 1e-14);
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
