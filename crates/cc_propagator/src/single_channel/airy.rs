use crate::single_channel::imbedding::{
    ReducedImbeddings,
    reference_nodes,
};
use crate::single_channel::{
    SingleChanLogDerivMethod,
    SingleChanLogDerivPropagator,
    WFunction,
};
use crate::step_strategy::{
    AiryStepErrors,
    LinearRefStepStrat,
};
use crate::{
    Boundary,
    ConnectionWatcher,
    LogDeriv,
    Nodes,
    Propagator,
    Solution,
    WithConnectionWatcher,
    WithNodeCount,
    step_towards,
};

pub(crate) const SQRT_3: f64 = 1.732050807568877293527446341505872367_f64;
pub(crate) const FRAC_1_SQRT_3: f64 = 0.577350269189625764509148780501957456_f64;

/// The Airy log-derivative method with its step strategy, creating [`AiryLogDerivative`]
/// propagators.
#[derive(Clone, Debug)]
pub struct AiryMethod {
    pub step: LinearRefStepStrat,
}

impl SingleChanLogDerivMethod for AiryMethod {
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: Boundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> {
        Box::new(AiryLogDerivative::new(w, self.step.clone(), boundary))
    }
}

/// based on multichannel-channel version of airy log-derivative
pub struct AiryLogDerivative<'a, W: WFunction> {
    w_function: &'a W,
    step: LinearRefStepStrat,
    nodes: Nodes,
    wave_storage: Option<&'a mut dyn ConnectionWatcher<f64>>,

    dr_prev: f64,
    w_ref_prev: f64,
    step_errors: AiryStepErrors,

    solution: Solution<LogDeriv<f64>>,
}

impl<'a, W: WFunction> AiryLogDerivative<'a, W> {
    pub fn new(w_function: &'a W, step: LinearRefStepStrat, boundary: Boundary<f64>) -> Self {
        let r = boundary.r_start;

        let dr = boundary.direction.signed_step(step.init_step(r));
        let sol = LogDeriv(boundary.derivative / boundary.value);

        let w_function_plus = w_function.value(r + dr / 2. * (-1. + FRAC_1_SQRT_3));
        let w_function_minus = w_function.value(r + dr / 2. * (-1. - FRAC_1_SQRT_3));
        let w_ref = (w_function_plus + w_function_minus) / 2.0;

        Self {
            w_function,
            dr_prev: dr,
            w_ref_prev: w_ref,
            step_errors: AiryStepErrors::new(dr),
            step,
            solution: Solution { r, dr, sol },
            nodes: Nodes(0),
            wave_storage: None,
        }
    }

    /// Estimated errors of the last step, from which `ErrorEstimated` chose the next step; before
    /// the first step there are none.
    pub fn step_errors(&self) -> &AiryStepErrors {
        &self.step_errors
    }

    fn step_r_target(&mut self, r: Option<f64>) {
        let (h, r_end) = step_towards(self.solution.r, r, self.solution.dr);
        self.solution.dr = h;

        let w_function_plus = self.w_function.value(self.solution.r + h / 2. * (1. + FRAC_1_SQRT_3));
        let w_function_minus = self.w_function.value(self.solution.r + h / 2. * (1. - FRAC_1_SQRT_3));

        let w_ref = (w_function_plus + w_function_minus) / 2.0;
        let w_deriv_ref = (w_function_plus - w_function_minus) * SQRT_3 / h;

        let imbeddings = ReducedImbeddings::linear(w_ref, w_deriv_ref, h);
        let step = imbeddings.step(self.solution.sol.0, h);

        if let Some(wave_storage) = &mut self.wave_storage {
            wave_storage.connection_at(r_end, &step.connection)
        }

        self.nodes.0 += step.node as u64;
        self.nodes.0 += reference_nodes(w_ref, w_deriv_ref, h, imbeddings.y23 + 1. / h);

        let dr_mid = (self.dr_prev + h) / 2.;
        let w_dderiv_estimate = 2. / (dr_mid * dr_mid) * (w_ref - self.w_ref_prev - w_deriv_ref * dr_mid);
        self.step_errors = AiryStepErrors::new(h);
        self.step_errors.set_curvature(w_dderiv_estimate, w_ref.abs().sqrt());
        let errors = &self.step_errors;
        let dr_new = self.step.get_step(r_end, h, |tolerance| errors.largest_step(tolerance));

        self.w_ref_prev = w_ref;
        self.solution.sol.0 = step.log_deriv;
        self.solution.r = r_end;
        self.dr_prev = h;
        self.solution.dr = dr_new;
    }
}

impl<W: WFunction> Propagator<LogDeriv<f64>> for AiryLogDerivative<'_, W> {
    fn step(&mut self) -> &Solution<LogDeriv<f64>> {
        self.step_r_target(None);
        &self.solution
    }

    fn propagate_to(&mut self, r: f64) -> &Solution<LogDeriv<f64>> {
        while (self.solution.r - r) * self.solution.dr.signum() < 0. {
            self.step_r_target(Some(r));
        }

        &self.solution
    }
}

impl<W: WFunction> WithNodeCount for AiryLogDerivative<'_, W> {
    fn nodes(&self) -> crate::Nodes {
        self.nodes
    }
}

impl<'a, W: WFunction> WithConnectionWatcher<'a, f64> for AiryLogDerivative<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<f64>) {
        self.wave_storage = Some(wave_storage)
    }
}
