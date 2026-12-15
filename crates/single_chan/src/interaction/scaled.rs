use crate::interaction::Interaction;

#[derive(Debug, Clone)]
pub struct Scaled<I: Interaction> {
    pub scaling: f64,
    pub interaction: I,
}

impl<I: Interaction> Scaled<I> {
    pub fn new(interaction: I) -> Self {
        Self {
            interaction,
            scaling: 1.,
        }
    }

    pub fn scale(&mut self, scaling: f64) {
        self.scaling *= scaling
    }

    pub fn set_scaling(&mut self, scaling: f64) {
        self.scaling = scaling
    }
}

impl<I: Interaction> Interaction for Scaled<I> {
    fn value(&self, r: f64) -> f64 {
        self.scaling * self.interaction.value(r)
    }

    /// Returns `Const` for zero scaling and the asymptote of the scaled interaction otherwise:
    /// [`AsymptoteDep`] describes how `|V|` behaves, which a nonzero factor of either sign
    /// does not change.
    fn asymptote_dep(&self) -> super::AsymptoteDep {
        if self.scaling == 0.0 {
            super::AsymptoteDep::Const
        } else {
            self.interaction.asymptote_dep()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interaction::AsymptoteDep;
    use crate::interaction::dispersion::PowerLaw;

    #[test]
    fn test_scaled() {
        let mut scaled = Scaled::new(PowerLaw::new(2., -6));
        assert_eq!(scaled.value(1.), 2.);
        assert_eq!(scaled.asymptote_dep(), AsymptoteDep::PowerLawVanishing(6));

        scaled.scale(3.);
        scaled.scale(0.5);
        assert_eq!(scaled.scaling, 1.5);
        assert_eq!(scaled.value(1.), 3.);

        scaled.set_scaling(0.);
        assert_eq!(scaled.value(1.), 0.);
        assert_eq!(scaled.asymptote_dep(), AsymptoteDep::Const);
    }

    /// `-V` vanishes or grows like `V`.
    #[test]
    fn test_negative_scaling() {
        use crate::interaction::dispersion::ExpLaw;

        let mut scaled = Scaled::new(PowerLaw::new(2., -6));
        scaled.set_scaling(-0.5);
        assert_eq!(scaled.value(1.), -1.);
        assert_eq!(scaled.asymptote_dep(), AsymptoteDep::PowerLawVanishing(6));

        let mut scaled = Scaled::new(ExpLaw::new(1., 0.5, 0.));
        scaled.set_scaling(-1.);
        assert_eq!(scaled.asymptote_dep(), AsymptoteDep::ExpVanishing);

        let mut scaled = Scaled::new(PowerLaw::new(1., 2));
        scaled.set_scaling(-1.);
        assert_eq!(scaled.asymptote_dep(), AsymptoteDep::Growing);
    }
}
