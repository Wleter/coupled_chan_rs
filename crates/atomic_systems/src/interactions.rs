pub mod pec;
pub mod pes;

use std::fmt::Display;
use std::fs::File;
use std::path::PathBuf;

use coupled_chan::dispersion::{
    AnalyticInteraction,
    ExpLaw,
    PowerLaw,
    lennard_jones,
};
use coupled_chan::interpolated::spline_interpolation::SplineBuilder;
use coupled_chan::interpolated::{
    InterpolatedPotential,
    Transitioned,
    sin_transition,
};
use coupled_chan::scaled::Scaled;
use coupled_chan::{
    Composite,
    DynInteraction,
    NullInteraction,
    morse_long_range,
};
use serde::Deserialize;
use spin_algebra::half_integer::HalfU32;
use spin_algebra::hu32;
use unit_systems::atomic_units;
use unit_systems::quantities::phys_quantities::{
    Energy,
    Length,
};
use unit_systems::quantities::{
    Inv,
    Scalar,
};

use crate::interactions::pec::{
    PecScaling,
    PecScalingType,
    ScalingValue,
};

/// Power law interaction of the form V(r) = d * (r_e / r)^n
#[derive(Clone, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[allow(non_camel_case_types)]
#[schemars(deny_unknown_fields)]
pub struct C_N {
    /// value of the interaction at `r_e`, negative for an attractive one
    pub d: Scalar<Energy>,
    /// power `n`, e.g. 6 for the dispersion
    pub n: i8,
    /// distance where the interaction has the value `d`; with 1 bohr and `d` in hartree, `d` is the
    /// coefficient `C_n` in atomic units
    pub r_e: Scalar<Length>,
}

impl C_N {
    pub fn interaction(&self) -> PowerLaw {
        let converter = atomic_units::units_converter();
        let d = converter.scalar_value(&self.d);
        let r_e = converter.scalar_value(&self.r_e);
        let n = self.n as i32;

        PowerLaw::new(d * r_e.powi(n), -n)
    }
}

/// Exponential interaction of the form V(r) = d * e^(-exponent * (r - r_offset))
#[derive(Clone, Debug, Default, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Exp {
    /// value of the interaction at `r_offset`
    d: Scalar<Energy>,
    /// inverse of the distance over which the interaction falls by a factor of `e`
    exponent: Scalar<Inv<Length>>,
    /// distance where the interaction has the value `d`
    r_offset: Scalar<Length>,
}

impl Exp {
    pub fn interaction(&self) -> ExpLaw {
        let converter = atomic_units::units_converter();
        let d = converter.scalar_value(&self.d);
        let exponent = converter.scalar_value(&self.exponent);
        let offset = converter.scalar_value(&self.r_offset);

        ExpLaw::new(d, exponent, offset)
    }
}

/// The product of two sums, of power laws and of exponentials; only one of the sums if the other
/// has no terms.
#[derive(Clone, Default, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(default)]
#[schemars(deny_unknown_fields)]
pub struct Analytic {
    /// terms of the sum of power laws
    pub power_law: Vec<C_N>,
    /// terms of the sum of exponentials
    pub exp_law: Vec<Exp>,
}

impl Analytic {
    pub fn interaction(&self) -> AnalyticInteraction {
        AnalyticInteraction {
            power_law: Composite::new(self.power_law.iter().map(|x| x.interaction()).collect()),
            exponent_law: Composite::new(self.exp_law.iter().map(|x| x.interaction()).collect()),
        }
    }
}

/// Lenard-Jones interaction V(r) = d_e ((r_e/r)^12 - 2 (r_e/r)^6)
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct LenardJones {
    /// well depth value
    pub d_e: Scalar<Energy>,
    /// well equilibrium position
    pub r_e: Scalar<Length>,
}

impl LenardJones {
    pub fn interaction(&self) -> Composite<PowerLaw> {
        let converter = atomic_units::units_converter();

        lennard_jones(converter.scalar_value(&self.d_e), converter.scalar_value(&self.r_e))
    }
}

/// Morse/long-range potential `V(r) = d0 (1 - u(r) / u(r_e) e^(-β(r) y(r)))^2 - d0`, with the
/// long-range tail `u(r)`, `y(r) = (r^p - r_e^p) / (r^p + r_e^p)`, and optional Douketis damping of
/// the tail at short range.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct MorseLongRange {
    /// well depth
    pub d0: Scalar<Energy>,
    /// distance of the minimum
    pub r_e: Scalar<Length>,
    /// terms of `u(r)`, positive for an attractive tail: the potential approaches `-u(r)` at large
    /// distances
    pub tail: Vec<C_N>,

    /// power `p` in `y(r)`, and in the approach of `β(r)` to its limit at large distances; has to
    /// be given
    pub p: Option<i32>,
    /// power `q` of the variable `(r^q - r_ref^q) / (r^q + r_ref^q)` of the polynomial `betas`; has
    /// to be given
    pub q: Option<i32>,

    /// reference distance of `β(r)`, where it equals the first of `betas`; has to be given
    pub r_ref: Option<Scalar<Length>>,
    /// range parameter of the damping of the tail, no damping if absent
    pub rho: Option<Scalar<Inv<Length>>>,
    /// coefficients of the polynomial in `β(r)`, from the constant one
    pub betas: Vec<f64>,
}

impl MorseLongRange {
    pub fn interaction(&self) -> morse_long_range::MorseLongRange {
        let converter = atomic_units::units_converter();

        morse_long_range::MorseLongRangeBuilder {
            d0: converter.scalar_value(&self.d0),
            r_e: converter.scalar_value(&self.r_e),
            tail: self.tail.iter().map(|x| x.interaction()).collect(),
            p: self.p,
            q: self.q,
            r_ref: self.r_ref.as_ref().map(|r_ref| converter.scalar_value(r_ref)),
            rho: self.rho.as_ref().map(|rho| converter.scalar_value(rho)),
            betas: self.betas.clone(),
        }
        .build()
    }
}

/// Spline interpolation of data points, constant outside their range.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct Spline {
    /// path to a json file with the data points: `distance_units`, `value_units`, `distances`
    /// (ascending) and `values`. The points are resampled with the spacing of the first two, so it
    /// should be the smallest one
    path: PathBuf,
    /// degree of the spline, from 1 to 5, default = 3
    #[serde(default)]
    k: Option<u32>,
}

#[derive(Deserialize)]
pub struct PotentialData {
    distance_units: Box<str>,
    value_units: Box<str>,
    distances: Vec<f64>,
    values: Vec<f64>,
}

impl Spline {
    pub fn interaction(&self) -> InterpolatedPotential {
        let file = File::open(&self.path).expect("Could not open potential data");
        let data: PotentialData = serde_json::from_reader(file).expect("Could not parse potential data");

        let converter = atomic_units::units_converter();
        let distance_conversion = converter.scalar_value(&Scalar::new(1.0, Length, &data.distance_units));
        let value_conversion = converter.scalar_value(&Scalar::new(1.0, Energy, &data.value_units));
        let distances: Vec<f64> = data.distances.into_iter().map(|x| x * distance_conversion).collect();
        let values: Vec<f64> = data.values.into_iter().map(|x| x * value_conversion).collect();

        let mut builder = SplineBuilder::new(&distances, &values);
        if let Some(k) = self.k {
            builder = builder.with_degree(k)
        }

        InterpolatedPotential(builder.build())
    }
}

/// Switching function to use between short-range and long-range regions
#[derive(Clone, Copy, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum SwitchingRegion {
    /// smooth function of the sine of the distance, with continuous first derivatives at both ends
    SinTransition,
}

/// A potential curve.
#[derive(Clone, Debug, PartialEq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum Interactions {
    /// no interaction
    Null,
    /// Lennard-Jones potential
    LenardJones(LenardJones),
    /// sum of power laws, sum of exponentials, or the product of both
    Analytic(Analytic),
    /// Morse/long-range potential
    MorseLongRange(MorseLongRange),
    /// spline interpolation of data points from a file
    Spline(Spline),
    /// one curve at short range and another at long range, with a smooth transition between them
    Transition {
        /// curve at distances below `r_start_switch`
        near: Box<Interactions>,
        /// curve at distances above `r_end_switch`
        far: Box<Interactions>,
        /// distance where the transition starts
        r_start_switch: Scalar<Length>,
        /// distance where the transition ends
        r_end_switch: Scalar<Length>,
        /// function that gives the weight of `far` in the transition
        switching: SwitchingRegion,
    },
    /// sum of curves
    Composite(Vec<Interactions>),
}

pub fn null_interactions() -> Interactions {
    Interactions::Null
}

impl Interactions {
    pub fn interactions(&self) -> DynInteraction {
        match self {
            Interactions::Null => DynInteraction::new(NullInteraction),
            Interactions::LenardJones(lennard_jones) => DynInteraction::new(lennard_jones.interaction()),
            Interactions::Analytic(analytic) => DynInteraction::new(analytic.interaction()),
            Interactions::MorseLongRange(morse_long_range) => DynInteraction::new(morse_long_range.interaction()),
            Interactions::Spline(spline) => DynInteraction::new(spline.interaction()),
            Interactions::Transition {
                near,
                far,
                r_start_switch,
                r_end_switch,
                switching,
            } => {
                let converter = atomic_units::units_converter();
                let r_start = converter.scalar_value(r_start_switch);
                let r_end = converter.scalar_value(r_end_switch);

                match switching {
                    SwitchingRegion::SinTransition => DynInteraction::new(Transitioned::new(
                        near.interactions(),
                        far.interactions(),
                        sin_transition(r_start, r_end),
                    )),
                }
            }
            Interactions::Composite(items) => {
                DynInteraction::new(Composite::new(items.iter().map(|x| x.interactions()).collect()))
            }
        }
    }

    pub fn scaled_interactions(&self, scaling: PecScaling) -> DynInteraction {
        match self {
            Interactions::Null => DynInteraction::new(NullInteraction),
            Interactions::LenardJones(lennard_jones) => {
                let mut lennard_jones = lennard_jones.clone();
                lennard_jones.d_e.scale(scaling.short_range.0 * scaling.full.0);
                // make C6 = 2.0 * d_e * r_e^6 independent of short_range
                // and scaling linearly with long_range or full scaling
                lennard_jones
                    .r_e
                    .scale((scaling.long_range.0 / scaling.short_range.0).powf(1. / 6.));

                DynInteraction::new(lennard_jones.interaction())
            }
            Interactions::MorseLongRange(morse_long_range) => {
                let mut mlr = morse_long_range.clone();
                mlr.d0.scale(scaling.short_range.0 * scaling.full.0);
                for t in mlr.tail.iter_mut() {
                    t.d.scale(scaling.long_range.0 * scaling.full.0);
                }
                DynInteraction::new(mlr.interaction())
            }
            Interactions::Transition {
                near,
                far,
                r_start_switch,
                r_end_switch,
                switching,
            } => {
                let converter = atomic_units::units_converter();
                let r_start = converter.scalar_value(r_start_switch);
                let r_end = converter.scalar_value(r_end_switch);

                match switching {
                    SwitchingRegion::SinTransition => DynInteraction::new(Transitioned::new(
                        near.scaled_interactions(PecScaling::new(
                            scaling.short_range.0 * scaling.full.0,
                            PecScalingType::Full,
                        )),
                        far.scaled_interactions(PecScaling::new(
                            scaling.long_range.0 * scaling.full.0,
                            PecScalingType::Full,
                        )),
                        sin_transition(r_start, r_end),
                    )),
                }
            }
            Interactions::Composite(items) => {
                DynInteraction::new(Composite::new(items.iter().map(|x| x.scaled_interactions(scaling)).collect()))
            }
            Interactions::Analytic(analytic) => {
                assert_eq!(
                    scaling.short_range,
                    ScalingValue::one(),
                    "Analytic interaction does not support short range scaling"
                );
                assert_eq!(
                    scaling.long_range,
                    ScalingValue::one(),
                    "Analytic interaction does not support long range scaling"
                );

                if scaling.full == ScalingValue::one() {
                    DynInteraction::new(analytic.interaction())
                } else {
                    DynInteraction::new(Scaled {
                        interaction: analytic.interaction(),
                        scaling: scaling.full.0,
                    })
                }
            }
            Interactions::Spline(spline) => {
                assert_eq!(
                    scaling.long_range,
                    ScalingValue::one(),
                    "Spline interpolated interaction does not support short range scaling"
                );
                assert_eq!(
                    scaling.short_range,
                    ScalingValue::one(),
                    "Spline interpolated interaction does not support long range scaling"
                );

                if scaling.full == ScalingValue::one() {
                    DynInteraction::new(spline.interaction())
                } else {
                    DynInteraction::new(Scaled {
                        interaction: spline.interaction(),
                        scaling: scaling.full.0,
                    })
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(deny_unknown_fields)]
pub enum SpinConfiguration {
    Spin(#[schemars(with = "crate::HalfU32Scheme")] HalfU32),
    Singlet,
    Doublet,
    Triplet,
    Quartet,
    Quintet,
    Sextet,
    Septet,
    Octet,
    Nonet,
    Decet,
}

impl SpinConfiguration {
    pub fn get_configurations(max_spin: HalfU32) -> Vec<Self> {
        let n = max_spin.double_value() as usize + 1;

        use SpinConfiguration::*;
        let named = [
            Singlet, Doublet, Triplet, Quartet, Quintet, Sextet, Septet, Octet, Nonet, Decet,
        ];

        if n <= 10 {
            named[0..n].into()
        } else {
            let mut values = Vec::from(named);
            values.extend((10..n).map(|i| Spin(HalfU32::from_doubled(i as u32))));

            values
        }
    }
}

impl Display for SpinConfiguration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpinConfiguration::Spin(half_u32) => write!(f, "{half_u32}"),
            SpinConfiguration::Singlet => write!(f, "singlet"),
            SpinConfiguration::Doublet => write!(f, "doublet"),
            SpinConfiguration::Triplet => write!(f, "triplet"),
            SpinConfiguration::Quartet => write!(f, "quartet"),
            SpinConfiguration::Quintet => write!(f, "quintet"),
            SpinConfiguration::Sextet => write!(f, "sextet"),
            SpinConfiguration::Septet => write!(f, "septet"),
            SpinConfiguration::Octet => write!(f, "octet"),
            SpinConfiguration::Nonet => write!(f, "nonet"),
            SpinConfiguration::Decet => write!(f, "decet"),
        }
    }
}

impl SpinConfiguration {
    pub fn as_spin(&self) -> HalfU32 {
        match self {
            SpinConfiguration::Spin(half_u32) => *half_u32,
            SpinConfiguration::Singlet => hu32!(0),
            SpinConfiguration::Doublet => hu32!(1 / 2),
            SpinConfiguration::Triplet => hu32!(1),
            SpinConfiguration::Quartet => hu32!(3 / 2),
            SpinConfiguration::Quintet => hu32!(2),
            SpinConfiguration::Sextet => hu32!(5 / 2),
            SpinConfiguration::Septet => hu32!(3),
            SpinConfiguration::Octet => hu32!(7 / 2),
            SpinConfiguration::Nonet => hu32!(4),
            SpinConfiguration::Decet => hu32!(9 / 2),
        }
    }
}

impl PartialEq for SpinConfiguration {
    fn eq(&self, other: &Self) -> bool {
        self.as_spin() == other.as_spin()
    }
}

impl std::hash::Hash for SpinConfiguration {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_spin().hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn test_spin_configuration_collection() {
        let hash = HashMap::from([
            (SpinConfiguration::Singlet, 0.0f64),
            (SpinConfiguration::Spin(hu32!(1)), 1.0f64),
        ]);

        assert_eq!(SpinConfiguration::Doublet, SpinConfiguration::Spin(hu32!(1 / 2)));

        assert_eq!(hash[&SpinConfiguration::Triplet], 1.0);
        assert_eq!(hash[&SpinConfiguration::Spin(hu32!(0))], 0.0);
    }
}
