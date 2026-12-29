use std::mem::swap;

use anyhow::Result;
use cc_system::System;
use hilbert_space::faer::complex::Complex64;
use schemars::{
    JsonSchema,
    Schema,
    SchemaGenerator,
};
use serde::Deserialize;
use unit_systems::quantities::phys_quantities::Length;

use crate::calculations::bound_states::{
    BoundStateCalcInput,
    BoundStateData,
    BoundStatesCalc,
    DependantSearch,
    set_parameter,
};
use crate::calculations::scattering::{
    ScatteringCalc,
    ScatteringCalcInput,
};
use crate::dependence::SingleCalc;
use crate::parameter_schema::set_property_type;
use crate::record::Record;

#[derive(Clone, Debug, Record)]
pub struct ResonancesData {
    parameter_res: f64,
    #[record(quantity = Length)]
    a_bg: Option<f64>,
    width: Option<f64>,
    decay_width: Option<f64>,
}

impl ResonancesData {
    pub fn new_res(parameter_res: f64) -> Self {
        Self {
            parameter_res,
            a_bg: None,
            width: None,
            decay_width: None,
        }
    }
}

/// The input of a resonance calculation, see [`refine_resonance`] for the fit.
#[derive(Clone, Deserialize, schemars::JsonSchema)]
#[schemars(deny_unknown_fields)]
pub struct ResonancesInput {
    /// The scattering calculation that gives the scattering length near a resonance.
    pub scattering_input: ScatteringCalcInput,
    /// The search of the bound states from which the resonances are located, over a parameter of
    /// the problem, e.g. a magnetic field.
    pub bound_input: BoundStateCalcInput,

    /// The distance of the middle point of the fit from the resonance is one to two times `t_min`,
    /// in units of the width.
    #[serde(default = "default_t_min")]
    pub t_min: f64,
    /// The distance of the farthest point of the fit from the resonance is one to two times
    /// `t_max`, in units of the width.
    #[serde(default = "default_t_max")]
    pub t_max: f64,

    /// The accuracy of the resonance position, in units of `err` of the bound-state search.
    #[serde(default = "default_eps")]
    eps: f64,

    /// The largest number of iterations of the fit.
    #[serde(default = "default_max_iter")]
    max_iter: usize,
}

fn default_t_min() -> f64 {
    0.1
}
fn default_t_max() -> f64 {
    1.0
}
fn default_eps() -> f64 {
    1e-4
}
fn default_max_iter() -> usize {
    20
}

/// The settings of [`refine_resonance`], from a [`ResonancesInput`].
#[derive(Clone, Copy, Debug)]
pub struct ResonanceFit {
    pub t_min: f64,
    pub t_max: f64,
    pub eps: f64,
    pub max_iter: usize,
}

impl ResonancesInput {
    /// Returns the settings of the resonance refinement.
    pub fn fit(&self) -> ResonanceFit {
        ResonanceFit {
            t_min: self.t_min,
            t_max: self.t_max,
            eps: self.eps,
            max_iter: self.max_iter,
        }
    }
}

/// Returns the resonance near the bound state at the parameter `p_bound`, located to within
/// `|p_err|`, from the scattering lengths `s_length(p)`.
///
/// Fits `a(p) = a_bg (1 - Δ / (p - p_res))` through the real parts at three parameters, starting
/// at `p_bound` and `p_bound ± |p_err|`, and replaces one of them per iteration (at most
/// `max_iter`). The fit has converged when, in units of `Δ`, the farthest point lies between
/// `t_max` and `2 t_max` from `p_res`, the middle one between `t_min` and `2 t_min` on the other
/// side, and the closest within `eps |p_err|` (in `p`).
///
/// Returns only the resonance position if the fit did not converge (with a message on standard
/// error) or the width is below `eps |p_err|` or not finite, and `p_bound` alone if `p_res` lies
/// more than `50 |p_err|` from it (with a message).
pub fn refine_resonance(
    fit: ResonanceFit,
    p_bound: f64,
    p_err: f64,
    mut s_length: impl FnMut(f64) -> anyhow::Result<Complex64>,
) -> anyhow::Result<ResonancesData> {
    let p_err = p_err.abs();
    let ResonanceFit {
        t_min,
        t_max,
        eps,
        max_iter,
    } = fit;
    let min_bound = p_bound - 50.0 * p_err;
    let max_bound = p_bound + 50.0 * p_err;

    let mut p1 = p_bound;
    let mut p2 = p1 - p_err;
    let mut p3 = p1 + p_err;
    let mut s1 = s_length(p1)?;
    let mut s2 = s_length(p2)?;
    let mut s3 = s_length(p3)?;

    for _ in 0..max_iter {
        let (a_bg, p_res, width) = get_resonance([(p1, s1), (p2, s2), (p3, s3)]);

        let mut d1 = (p_res - p1) / width;
        let mut d2 = (p_res - p2) / width;
        let mut d3 = (p_res - p3) / width;

        if d1.abs() > d2.abs() {
            swap(&mut d1, &mut d2);
            swap(&mut s1, &mut s2);
            swap(&mut p1, &mut p2);
        }
        if d2.abs() > d3.abs() {
            swap(&mut d2, &mut d3);
            swap(&mut s2, &mut s3);
            swap(&mut p2, &mut p3);
        }
        if d1.abs() > d2.abs() {
            swap(&mut d1, &mut d2);
            swap(&mut s1, &mut s2);
            swap(&mut p1, &mut p2);
        }

        let mut converged = true;
        if t_max > d3.abs() || 2.0 * t_max < d3.abs() {
            swap(&mut d3, &mut d2);
            swap(&mut s3, &mut s2);
            swap(&mut p3, &mut p2);
            converged = false
        } else if t_min > d2.abs() || 2.0 * t_min < d2.abs() || d2 * d3 > 0.0 {
            converged = false
        } else if (d1 * width).abs() > eps * p_err {
            swap(&mut d1, &mut d2);
            swap(&mut s1, &mut s2);
            swap(&mut p1, &mut p2);
            converged = false
        }

        if converged {
            if !(min_bound..=max_bound).contains(&p_res) {
                eprintln!("Resonance outside of the searched region, returning threshold bound-state estimate");

                return Ok(ResonancesData::new_res(p_bound));
            }
            if eps * p_err > width.abs() || !width.is_finite() {
                return Ok(ResonancesData::new_res(p_res));
            }

            return Ok(ResonancesData {
                parameter_res: p_res,
                a_bg: Some(a_bg),
                width: Some(width),
                decay_width: None,
            });
        }

        if d3.abs() < t_max {
            p2 = p_res + d3.signum() * 1.5 * t_max * width
        } else if d1.abs() < t_min {
            p2 = p_res + d3.signum() * 1.5 * t_min * width
        } else {
            p2 = p_res
        }
        s2 = s_length(p2)?;
    }

    let (_, p_res, width) = get_resonance([(p1, s1), (p2, s2), (p3, s3)]);
    if !(min_bound..=max_bound).contains(&p_res) {
        eprintln!("Resonance outside of the searched region, returning threshold bound-state estimate");

        return Ok(ResonancesData::new_res(p_bound));
    }
    if eps * p_err > width.abs() || !width.is_finite() {
        return Ok(ResonancesData::new_res(p_res));
    }

    eprintln!(
        "Could not obtain resonance characterization in {max_iter} iterations, returning threshold bound-state estimate"
    );
    Ok(ResonancesData::new_res(p_res))
}

fn get_resonance(s: [(f64, Complex64); 3]) -> (f64, f64, f64) {
    let [(p1, s1), (p2, s2), (p3, s3)] = s;
    let a1 = s1.re;
    let a2 = s2.re;
    let a3 = s3.re;

    let rho = (p3 - p1) / (p2 - p1) * (a2 - a1) / (a3 - a1);
    let p_res = (p3 - p2 * rho) / (1.0 - rho);
    let a_bg_width = (p3 - p_res) * (p1 - p_res) * (a3 - a1) / (p3 - p1);
    let a_bg = a1 + a_bg_width / (p1 - p_res);
    let width = a_bg_width / a_bg;

    (a_bg, p_res, width)
}

/// The resonances in the dependant parameter of the bound-state input: its bound states (at the
/// collision energy), each refined by fitting the scattering length near it
/// ([`refine_resonance`]).
///
/// The scattering input is separate from the bound-state input, so the dependant affects the
/// scattering only if it is a system input.
pub struct ResonancesCalc<I> {
    bound: BoundStatesCalc<I>,
}

impl<I> ResonancesCalc<I> {
    /// Creates the calculation locating the bound states with `bound`.
    pub fn new(bound: BoundStatesCalc<I>) -> Self {
        Self { bound }
    }
}

impl<I> SingleCalc<I> for ResonancesCalc<I> {
    type Input = ResonancesInput;
    type Data = ResonancesData;

    /// Returns the schema of the input, with that of the bound-state calculation in `bound_input`.
    fn input_schema(&self, generator: &mut SchemaGenerator) -> Schema {
        let mut schema = ResonancesInput::json_schema(generator);
        let bound_input = self.bound.input_schema(generator);
        set_property_type(&mut schema, "bound_input", "BoundStateCalcInput", bound_input, generator);

        schema
    }

    fn validate_input(&self, input: &ResonancesInput) -> Result<()> {
        self.bound.validate_input(&input.bound_input)
    }

    fn calculate(
        &self,
        system: &mut System<I>,
        input: &mut ResonancesInput,
    ) -> impl IntoIterator<Item = Result<ResonancesData>> {
        let states: Vec<Result<BoundStateData>> =
            (self.bound).calculate(system, &mut input.bound_input).into_iter().collect();

        let bound_input = &input.bound_input;
        let mut dependant = match DependantSearch::new(&self.bound.registry, &bound_input.dependant, &bound_input.search) {
            Ok(dependant) => dependant,
            Err(error) => return vec![Err(error)],
        };
        let fit = input.fit();

        (states.into_iter())
            .map(|state| {
                refine_resonance(fit, state?.parameter, dependant.tolerance, |p| {
                    set_parameter(&mut *dependant.modifier, p)?;
                    dependant.modifier.apply(&mut system.inputs_mut(), &mut input.bound_input);

                    let data = (ScatteringCalc
                        .calculate(system, &mut input.scattering_input)
                        .into_iter()
                        .next())
                    .expect("the scattering calculation has one result")?;
                    Ok(data.s_matrix.scattering_length())
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use cc_math_utils::assert_approx_eq;

    use cc_dataset::arrow_array::RecordBatch;
    use cc_dataset::arrow_array::cast::AsArray;
    use cc_dataset::arrow_array::types::Float64Type;

    use super::*;
    use crate::record::test_utils::record_batch;

    const FIT: ResonanceFit = ResonanceFit {
        t_min: 0.1,
        t_max: 1.0,
        eps: 1e-4,
        max_iter: 20,
    };

    /// The scattering length `a_bg (1 - Δ / (p - p_res)) + slope (p - p_res)`.
    fn s_length(a_bg: f64, width: f64, p_res: f64, slope: f64) -> impl FnMut(f64) -> anyhow::Result<Complex64> {
        move |p| Ok(Complex64::new(a_bg * (1.0 - width / (p - p_res)) + slope * (p - p_res), 0.0))
    }

    /// The refinement returns the parameters of the model scattering length, from either side and
    /// for either sign of `p_err`.
    ///
    /// The model has a linear background, as without it the three-point fit is exact: the
    /// refinement then evaluates exactly at the pole and fails (CALC-13). The relative errors are
    /// up to `7e-15` in `p_res` and, as the fit neglects the background, `5.6e-5` in `a_bg` and
    /// `6.2e-5` in the width.
    #[test]
    fn test_refine_resonance() {
        let (a_bg, width, p_res, slope) = (50.0, 2e-3, 1.0, 1.0);

        for (p_bound, p_err) in [(p_res + 1e-4, 1e-5), (p_res - 2e-4, -1e-5)] {
            let data = refine_resonance(FIT, p_bound, p_err, s_length(a_bg, width, p_res, slope)).unwrap();

            assert_approx_eq!(data.parameter_res, p_res, 1e-13);
            assert_approx_eq!(data.a_bg.unwrap(), a_bg, 1e-4);
            assert_approx_eq!(data.width.unwrap(), width, 1e-4);
        }
    }

    /// A resonance farther than `50 |p_err|` from the bound state gives the bound-state parameter.
    #[test]
    fn test_refine_resonance_outside() {
        let data = refine_resonance(FIT, 1.01, 1e-5, s_length(50.0, 2e-3, 1.0, 1.0)).unwrap();

        assert_eq!(data.parameter_res, 1.01);
        assert!(data.a_bg.is_none() && data.width.is_none());
    }

    #[test]
    fn test_record() {
        let mut data = ResonancesData {
            parameter_res: 1.0,
            a_bg: Some(2.0),
            width: Some(3.0),
            decay_width: None,
        };
        let value = |row: &RecordBatch, name: &str| row[name].as_primitive::<Float64Type>().iter().next().unwrap();

        let row = record_batch(&data);
        let values = ["parameter_res", "a_bg", "width", "decay_width"].map(|name| value(&row, name));
        assert_eq!(values, [Some(1.0), Some(2.0), Some(3.0), None]);

        data.decay_width = Some(4.0);
        assert_eq!(value(&record_batch(&data), "decay_width"), Some(4.0));
    }
}
