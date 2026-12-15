use cc_qol_utils::Composite;

use crate::interaction::{
    AsymptoteDep,
    Interaction,
};

/// Potential of the form d0 * r^n
#[derive(Debug, Clone, Copy)]
pub struct PowerLaw {
    pub d0: f64,
    pub n: i32,
}

impl PowerLaw {
    pub fn new(d0: f64, n: i32) -> Self {
        Self { d0, n }
    }
}

impl Interaction for PowerLaw {
    fn value(&self, r: f64) -> f64 {
        self.d0 * r.powi(self.n)
    }

    fn asymptote_dep(&self) -> super::AsymptoteDep {
        if self.d0 == 0.0 {
            return AsymptoteDep::Const;
        }

        match self.n {
            0 => AsymptoteDep::Const,
            // Exponents beyond `u8::MAX` saturate; they vanish faster than any physical tail
            // anyway.
            i32::MIN..0 => AsymptoteDep::PowerLawVanishing(u8::try_from(self.n.unsigned_abs()).unwrap_or(u8::MAX)),
            1..=i32::MAX => AsymptoteDep::Growing,
        }
    }
}

/// Potential of the form d * e^(-exponent * (r - r_offset))
#[derive(Debug, Clone, Copy)]
pub struct ExpLaw {
    pub d: f64,
    pub exponent: f64,
    pub r_offset: f64,
}

impl ExpLaw {
    pub fn new(d: f64, exponent: f64, r_offset: f64) -> Self {
        Self { d, exponent, r_offset }
    }
}

impl Interaction for ExpLaw {
    fn value(&self, r: f64) -> f64 {
        self.d * f64::exp(-self.exponent * (r - self.r_offset))
    }

    fn asymptote_dep(&self) -> super::AsymptoteDep {
        if self.d == 0.0 {
            return AsymptoteDep::Const;
        }

        match self.exponent {
            x if x > 0.0 => AsymptoteDep::ExpVanishing,
            0.0 => AsymptoteDep::Const,
            x if x < 0.0 => AsymptoteDep::Growing,
            _ => AsymptoteDep::Unknown,
        }
    }
}

pub struct AnalyticInteraction {
    pub power_law: Composite<PowerLaw>,
    pub exponent_law: Composite<ExpLaw>,
}

impl Interaction for AnalyticInteraction {
    fn value(&self, r: f64) -> f64 {
        if self.power_law.components.is_empty() {
            self.exponent_law.value(r)
        } else if self.exponent_law.components.is_empty() {
            self.power_law.value(r)
        } else {
            self.power_law.value(r) * self.exponent_law.value(r)
        }
    }

    fn asymptote_dep(&self) -> super::AsymptoteDep {
        if let AsymptoteDep::Const = self.exponent_law.asymptote_dep() {
            self.power_law.asymptote_dep()
        } else {
            self.exponent_law.asymptote_dep()
        }
    }
}

/// Creates Lennard-Jones potential of the form
/// d6 ((r6/r)^12 - 2 (r6/r)^6), where
/// `d6`, `r6` are well minimum value and it's distances.
pub fn lennard_jones(d6: f64, r6: f64) -> Composite<PowerLaw> {
    let c12 = d6 * r6.powi(12);
    let c6 = -2.0 * d6 * r6.powi(6);

    Composite::new(vec![PowerLaw::new(c12, -12), PowerLaw::new(c6, -6)])
}

#[deprecated(note = "renamed to `lennard_jones`")]
pub fn lenard_jones(d6: f64, r6: f64) -> Composite<PowerLaw> {
    lennard_jones(d6, r6)
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use super::*;

    #[test]
    fn test_power_law() {
        assert_approx_eq!(PowerLaw::new(-3., -6).value(2.), -3. / 64., 1e-15);
        assert_approx_eq!(PowerLaw::new(0.5, 2).value(3.), 4.5, 1e-15);

        let cases = [
            (1., 0, AsymptoteDep::Const),
            (0., -6, AsymptoteDep::Const),
            (-1., -6, AsymptoteDep::PowerLawVanishing(6)),
            (1., -255, AsymptoteDep::PowerLawVanishing(255)),
            (1., -256, AsymptoteDep::PowerLawVanishing(255)),
            (1., i32::MIN, AsymptoteDep::PowerLawVanishing(255)),
            (-1., 2, AsymptoteDep::Growing),
        ];
        for (d0, n, expected) in cases {
            assert_eq!(PowerLaw::new(d0, n).asymptote_dep(), expected, "d0 = {d0}, n = {n}");
        }
    }

    #[test]
    fn test_exp_law() {
        assert_approx_eq!(ExpLaw::new(2., 0.5, 1.).value(3.), 2. * f64::exp(-1.), 1e-15);

        let cases = [
            (1., 0.5, AsymptoteDep::ExpVanishing),
            (1., 0., AsymptoteDep::Const),
            (0., -1., AsymptoteDep::Const),
            (1., -0.5, AsymptoteDep::Growing),
            (1., f64::NAN, AsymptoteDep::Unknown),
        ];
        for (d, exponent, expected) in cases {
            assert_eq!(
                ExpLaw::new(d, exponent, 0.).asymptote_dep(),
                expected,
                "d = {d}, exponent = {exponent}"
            );
        }
    }

    #[test]
    fn test_analytic_interaction() {
        let power_law = || Composite::new(vec![PowerLaw::new(2., -1), PowerLaw::new(1., -2)]);
        let exponent_law = || Composite::new(vec![ExpLaw::new(3., 1., 0.)]);
        let r = 2.;
        let (power_value, exp_value) = (1.25, 3. * f64::exp(-2.));

        let product = AnalyticInteraction {
            power_law: power_law(),
            exponent_law: exponent_law(),
        };
        assert_approx_eq!(product.value(r), power_value * exp_value, 1e-15);
        assert_eq!(product.asymptote_dep(), AsymptoteDep::ExpVanishing);

        let only_power = AnalyticInteraction {
            power_law: power_law(),
            exponent_law: Composite::new(vec![]),
        };
        assert_approx_eq!(only_power.value(r), power_value, 1e-15);
        assert_eq!(only_power.asymptote_dep(), AsymptoteDep::PowerLawVanishing(1));

        let only_exp = AnalyticInteraction {
            power_law: Composite::new(vec![]),
            exponent_law: exponent_law(),
        };
        assert_approx_eq!(only_exp.value(r), exp_value, 1e-15);
        assert_eq!(only_exp.asymptote_dep(), AsymptoteDep::ExpVanishing);
    }

    #[test]
    fn test_lennard_jones() {
        let (d6, r6) = (0.3, 2.5);
        let potential = lennard_jones(d6, r6);

        // minimum -d6 at r6, zero at r6 / 2^(1/6)
        assert_approx_eq!(potential.value(r6), -d6, 1e-14);
        assert!(potential.value(0.99 * r6) > -d6 && potential.value(1.01 * r6) > -d6);
        assert_approx_eq!(potential.value(r6 / 2f64.powf(1. / 6.)), 0., 1e-14);
        assert_eq!(potential.asymptote_dep(), AsymptoteDep::PowerLawVanishing(6));
    }
}
