use crate::single_channel::imbedding::ReducedImbeddings;
use crate::single_channel::{
    SingleChanLogDerivMethod,
    SingleChanLogDerivPropagator,
    WFunction,
    local_wavelength,
};
use crate::step_strategy::ConstRefStepStrat;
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

/// The log-derivative method with its step strategy, creating [`LogDerivative`] propagators.
#[derive(Clone, Debug)]
pub struct LogDerivativeMethod {
    pub step: ConstRefStepStrat,
}

impl SingleChanLogDerivMethod for LogDerivativeMethod {
    fn propagator<'a, W: WFunction>(
        &self,
        boundary: Boundary<f64>,
        w: &'a W,
    ) -> Box<dyn SingleChanLogDerivPropagator<'a> + 'a> {
        Box::new(LogDerivative::new(w, self.step.clone(), boundary))
    }
}

/// based on multi-channel log_derivative with manolopoulos imbedding
pub struct LogDerivative<'a, W: WFunction> {
    w_function: &'a W,
    step: ConstRefStepStrat,
    nodes: Nodes,
    wave_storage: Option<&'a mut dyn ConnectionWatcher<f64>>,

    solution: Solution<LogDeriv<f64>>,
    w_function_value: f64,
}

impl<'a, W: WFunction> LogDerivative<'a, W> {
    pub fn new(w_function: &'a W, step: ConstRefStepStrat, boundary: Boundary<f64>) -> Self {
        let r = boundary.r_start;
        let dr = boundary.direction.signed_step(step.init_step(r));

        let w_function_value = w_function.value(r);

        let sol = LogDeriv(boundary.derivative / boundary.value);

        Self {
            w_function,
            step,
            solution: Solution { r, dr, sol },
            nodes: Nodes(0),
            wave_storage: None,

            w_function_value,
        }
    }

    fn step_r_target(&mut self, r: Option<f64>) {
        let wavelength = local_wavelength(self.w_function_value);
        let dr = self.step.get_step(self.solution.r, self.solution.dr, wavelength);

        let (dr, r_end) = step_towards(self.solution.r, r, dr);
        self.solution.dr = dr;

        let w_function_half = self.w_function.value(self.solution.r + dr / 2.);
        let w_function_new = self.w_function.value(r_end);

        // The reference is `W` at the middle of the step. The difference from it enters by the
        // Simpson rule, with weights `dr / 6` at the ends, and vanishes at the middle.
        let mut imbeddings = ReducedImbeddings::constant(w_function_half, dr);
        imbeddings.y1 += dr / 6. * (w_function_half - self.w_function_value);
        imbeddings.y4 += dr / 6. * (w_function_half - w_function_new);

        let step = imbeddings.step(self.solution.sol.0, dr);

        if let Some(wave_storage) = &mut self.wave_storage {
            wave_storage.connection_at(r_end, &step.connection)
        }

        self.nodes.0 += step.node as u64;

        self.solution.sol.0 = step.log_deriv;
        self.w_function_value = w_function_new;
        self.solution.r = r_end;
    }
}

impl<W: WFunction> Propagator<LogDeriv<f64>> for LogDerivative<'_, W> {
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

impl<W: WFunction> WithNodeCount for LogDerivative<'_, W> {
    fn nodes(&self) -> crate::Nodes {
        self.nodes
    }
}

impl<'a, W: WFunction> WithConnectionWatcher<'a, f64> for LogDerivative<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<f64>) {
        self.wave_storage = Some(wave_storage)
    }
}
