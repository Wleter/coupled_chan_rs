use crate::multi_channel::diabatic_log_derivative::{
    diag_mat_mul_inplace,
    mat_diag_add_inplace,
    mat_diag_mul_inplace,
};
use crate::multi_channel::{
    Matrix,
    WMatrix,
};
use crate::single_channel::airy::{
    FRAC_1_SQRT_3,
    SQRT_3,
};
use crate::single_channel::imbedding::{
    ReducedImbeddings,
    reference_nodes,
};
use crate::step_strategy::LinearRefStepStrat;
use crate::{
    Boundary,
    ConnectionWatcher,
    Direction,
    LogDeriv,
    Nodes,
    Propagator,
    Solution,
    WithConnectionWatcher,
    WithNodeCount,
    step_towards,
};
use cc_matrix_utils::faer::{
    copy_lower_to_upper,
    get_ldlt_inverse_buffer,
    get_self_adjoint_evd_buffer,
    inverse_ldlt_inplace_nodes,
    self_adjoint_evd_inplace,
};
use faer::diag::Diag;
use faer::dyn_stack::MemBuffer;
use faer::linalg::matmul::triangular::BlockStructure;
use faer::linalg::matmul::{
    matmul,
    triangular,
};
use faer::linalg::solvers::DenseSolveCore;
use faer::matrix_free::LinOp;
use faer::{
    Shape,
    make_guard,
    unzip,
    zip,
};

pub struct AiryLogDerivative<'a, W: WMatrix<f64>> {
    w_matrix: &'a W,
    solution_local: Solution<LogDeriv<Matrix>>,
    solution: Solution<LogDeriv<Matrix>>,
    nodes: Nodes,

    step: AiryLogDerivativeStep<'a>,
}

impl<'a, W: WMatrix<f64>> AiryLogDerivative<'a, W> {
    pub fn new(w_matrix: &'a W, step_strat: LinearRefStepStrat, boundary: Boundary<Matrix>) -> Self {
        let r = boundary.r_start;
        let dr = match boundary.direction {
            Direction::Inwards => -(step_strat.init_step(r).abs()),
            Direction::Outwards => step_strat.init_step(r).abs(),
        };

        let mut step = AiryLogDerivativeStep::new(w_matrix.size(), step_strat, dr);
        step.get_init_prev_w_ref(r, dr, w_matrix);

        let mut sol = Solution {
            r,
            dr,
            sol: LogDeriv(boundary.derivative * boundary.value.partial_piv_lu().inverse()),
        };
        sol.sol.0 = &step.adiabatic_transf * sol.sol.0 * step.adiabatic_transf.transpose();

        Self {
            step,
            solution_local: sol.clone(),
            solution: sol,
            nodes: Nodes(0),
            w_matrix,
        }
    }

    pub fn from_log_derivative(
        w_matrix: &'a W,
        step_strat: LinearRefStepStrat,
        solution: Solution<LogDeriv<Matrix>>,
        nodes: Nodes,
    ) -> Self {
        let mut step = AiryLogDerivativeStep::new(w_matrix.size(), step_strat, solution.dr);
        step.get_init_prev_w_ref(solution.r, solution.dr, w_matrix);

        let mut sol_local = solution.clone();
        sol_local.sol.0 = &step.adiabatic_transf * sol_local.sol.0 * step.adiabatic_transf.transpose();

        Self {
            step,
            solution_local: sol_local,
            solution,
            nodes,
            w_matrix,
        }
    }

    fn step_r_target(&mut self, r: Option<f64>) {
        let (dr, r_end) = step_towards(self.solution_local.r, r, self.step.dr_next);
        self.step.dr_next = dr;

        self.step
            .perform_step(&mut self.solution_local, r_end, &mut self.nodes, self.w_matrix);
    }
}

impl<W: WMatrix<f64>> Propagator<LogDeriv<Matrix>> for AiryLogDerivative<'_, W> {
    fn step(&mut self) -> &Solution<LogDeriv<Matrix>> {
        self.step_r_target(None);

        self.solution.r = self.solution_local.r;
        self.solution.dr = self.solution_local.dr;
        matmul(
            self.step.buffer1.as_mut(),
            faer::Accum::Replace,
            self.step.adiabatic_transf.as_ref().transpose(),
            self.solution_local.sol.0.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        matmul(
            self.solution.sol.0.as_mut(),
            faer::Accum::Replace,
            self.step.buffer1.as_ref(),
            self.step.adiabatic_transf.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        &self.solution
    }

    fn propagate_to(&mut self, r: f64) -> &Solution<LogDeriv<Matrix>> {
        while (self.solution_local.r - r) * self.solution_local.dr.signum() < 0. {
            self.step_r_target(Some(r));
        }

        self.solution.r = self.solution_local.r;
        self.solution.dr = self.solution_local.dr;
        matmul(
            self.step.buffer1.as_mut(),
            faer::Accum::Replace,
            self.step.adiabatic_transf.as_ref().transpose(),
            self.solution_local.sol.0.as_ref(),
            1.0,
            faer::Par::Seq,
        );
        matmul(
            self.solution.sol.0.as_mut(),
            faer::Accum::Replace,
            self.step.buffer1.as_ref(),
            self.step.adiabatic_transf.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        &self.solution
    }
}

impl<W: WMatrix<f64>> WithNodeCount for AiryLogDerivative<'_, W> {
    fn nodes(&self) -> Nodes {
        self.nodes
    }
}

impl<'a, W: WMatrix<f64>> WithConnectionWatcher<'a, Matrix> for AiryLogDerivative<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<Matrix>) {
        self.step.wave_storage = Some(wave_storage)
    }
}

pub struct AiryLogDerivativeStep<'a> {
    step_strat: LinearRefStepStrat,
    dr_next: f64,

    w_ref: Diag<f64>,
    w_deriv_ref: Matrix,

    adiabatic_transf: Matrix,
    adiabatic_connection_buffer: Matrix,

    /// Reduced imbedding `a = y1 - 1/h`, with the step `h`.
    y1: Diag<f64>,
    /// `factor` and `shift` of [`ReducedImbeddings::factor_and_shift`].
    factor: Diag<f64>,
    shift: Diag<f64>,
    buffer1: Matrix,
    buffer2: Matrix,

    inverse_buffer: MemBuffer,
    diagonalisation_buffer: MemBuffer,
    wave_storage: Option<&'a mut dyn ConnectionWatcher<Matrix>>,
}

impl AiryLogDerivativeStep<'_> {
    pub fn new(size: usize, step_strat: LinearRefStepStrat, dr_next: f64) -> Self {
        Self {
            step_strat,
            dr_next,
            w_ref: Diag::zeros(size),
            w_deriv_ref: Matrix::zeros(size, size),
            y1: Diag::zeros(size),
            factor: Diag::zeros(size),
            shift: Diag::zeros(size),
            buffer1: Matrix::zeros(size, size),
            buffer2: Matrix::zeros(size, size),

            adiabatic_transf: Matrix::zeros(size, size),
            adiabatic_connection_buffer: Matrix::zeros(size, size),

            inverse_buffer: get_ldlt_inverse_buffer(size),
            diagonalisation_buffer: get_self_adjoint_evd_buffer(size),
            wave_storage: None,
        }
    }

    #[rustfmt::skip]
    fn perform_step(&mut self, sol: &mut Solution<LogDeriv<Matrix>>, r_end: f64, nodes: &mut Nodes, w_matrix: &impl WMatrix<f64>) {
        let h = self.dr_next;
        self.get_w_ref_local(sol.r, self.dr_next, sol.dr, w_matrix);

        // calculate a = y1 - 1/h (held in self.y1), factor and shift of the reduced imbeddings
        let mut nodes_ref = 0;
        {
	        make_guard!(n);
            let n = self.w_ref.nrows().bind(n);

            let mut y1 = self.y1.as_shape_mut(n);
            let mut factor = self.factor.as_shape_mut(n);
            let mut shift = self.shift.as_shape_mut(n);

            let w_ref = self.w_ref.as_shape(n);
            let w_deriv_ref = self.w_deriv_ref.diagonal().as_shape(n);

            for i in n.indices() {
                let imbeddings = ReducedImbeddings::linear(w_ref[i], w_deriv_ref[i], h);

                y1[i] = imbeddings.y1;
                (factor[i], shift[i]) = imbeddings.factor_and_shift(h);
                nodes_ref += reference_nodes(w_ref[i], w_deriv_ref[i], h, imbeddings.y23 + 1. / h);
            }
        }

        // transform Y_{n-1} to local basis
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            sol.sol.0.as_ref(),
            self.adiabatic_connection_buffer.transpose(),
            1.0,
            faer::Par::Seq
        );
        matmul(
            sol.sol.0.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_connection_buffer.as_ref(),
            self.buffer1.as_ref(),
            1.0,
            faer::Par::Seq
        );

        mat_diag_add_inplace(sol.sol.0.as_mut(), self.y1.as_ref());
        // sol is now Y + a

        zip!(self.buffer1.as_mut(), sol.sol.0.as_ref())
        .for_each(|unzip!(m, y)| {
            *m = h * y
        });
        zip!(self.buffer1.diagonal_mut()).for_each(|unzip!(m)| *m += 1.);

        // 1 + h (Y + a) = h (Y + y1), since y1 = 1/h + a. The nodes are the negative eigenvalues of
        // Y + y1 outwards (h > 0) and the positive ones inwards (h < 0), so in both directions the
        // negative eigenvalues of h (Y + y1).
        let nodes_new = inverse_ldlt_inplace_nodes(self.buffer1.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
        // buffer2 is (1 + h (Y + a))^-1

        // The product is symmetric, since both factors are functions of Y + a. Only its lower
        // triangle is calculated and mirrored: an antisymmetric rounding error left in Y would
        // grow from step to step until it dominates the solution.
        triangular::matmul(
            self.buffer1.as_mut(),
            BlockStructure::TriangularLower,
            faer::Accum::Replace,
            self.buffer2.as_ref(),
            BlockStructure::Rectangular,
            sol.sol.0.as_ref(),
            BlockStructure::Rectangular,
            1.0,
            faer::Par::Seq
        );
        copy_lower_to_upper(self.buffer1.as_mut());
        // buffer1 is S = (1 + h (Y + a))^-1 (Y + a)

        if let Some(wave_storage) = &mut self.wave_storage {
            mat_diag_mul_inplace(self.buffer2.as_mut(), self.factor.as_ref());
            matmul(
                sol.sol.0.as_mut(),
                faer::Accum::Replace,
                self.adiabatic_transf.as_ref().transpose(),
                self.buffer2.as_ref(),
                1.0,
                faer::Par::Seq
            );
            matmul(
                self.buffer2.as_mut(),
                faer::Accum::Replace,
                sol.sol.0.as_ref(),
                self.adiabatic_transf.as_ref(),
                1.0,
                faer::Par::Seq
            );

            wave_storage.connection_at(r_end, &self.buffer2)
        }

        sol.sol.0.copy_from(&self.buffer1);
        mat_diag_mul_inplace(sol.sol.0.as_mut(), self.factor.as_ref());
        diag_mat_mul_inplace(self.factor.as_ref(), sol.sol.0.as_mut());
        mat_diag_add_inplace(sol.sol.0.as_mut(), self.shift.as_ref());
        // sol is Y_new = shift + factor S factor in local basis

        nodes.0 += nodes_new + nodes_ref;

        sol.dr = h;
        sol.r = r_end;
    }

    /// calculates initial previous step w_ref, w_deriv_ref, adiabatic_transf
    /// and calculates dr_next
    fn get_init_prev_w_ref(&mut self, r: f64, dr: f64, w_matrix: &impl WMatrix<f64>) {
        w_matrix.value_inplace(r + dr / 2. * (-1. + FRAC_1_SQRT_3), &mut self.buffer1);
        w_matrix.value_inplace(r + dr / 2. * (-1. - FRAC_1_SQRT_3), &mut self.buffer2);

        self.w_deriv_ref.copy_from(&self.buffer1);
        zip!(self.w_deriv_ref.as_mut(), self.buffer2.as_ref()).for_each(|unzip!(w, b)| *w = (*w - b) * SQRT_3 / dr);

        zip!(self.buffer1.as_mut(), self.buffer2.as_ref()).for_each(|unzip!(w, b)| *w = (*w + b) / 2.0);

        // get in local basis: w_ref, adiabatic_transf
        self_adjoint_evd_inplace(
            self.buffer1.as_ref(),
            self.w_ref.as_mut(),
            Some(self.buffer2.as_mut()),
            &mut self.diagonalisation_buffer,
        );
        self.adiabatic_transf.copy_from(self.buffer2.transpose());

        // convert w_deriv_ref to local basis
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            self.w_deriv_ref.as_ref(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq,
        );
        matmul(
            self.w_deriv_ref.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_transf.as_ref(),
            self.buffer1.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        let mut w_deriv_off_estimate = 0.0;
        zip!(self.w_deriv_ref.as_ref()).for_each_triangular_lower(faer::linalg::zip::Diag::Skip, |unzip!(x)| {
            w_deriv_off_estimate = f64::max(x.abs(), w_deriv_off_estimate)
        });

        let mut average_wave_length = 0.0;
        let n = w_matrix.size();
        zip!(self.w_ref.as_ref()).for_each(|unzip!(x)| average_wave_length += f64::sqrt(x.abs()));
        average_wave_length /= n as f64;

        self.dr_next = self
            .step_strat
            .get_step(r, dr, average_wave_length, w_deriv_off_estimate, None)
    }

    /// calculates current step w_ref, w_deriv_ref, adiabatic_transf, adiabatic_connection_buffer
    /// and calculates dr_next
    fn get_w_ref_local(&mut self, r: f64, dr: f64, dr_prev: f64, w_matrix: &impl WMatrix<f64>) {
        self.y1.copy_from(self.w_ref.as_ref());
        // y1 temporarily contains old w_ref values for second derivative estimation

        // calculate w_ref, w_deriv_ref
        w_matrix.value_inplace(r + dr / 2. * (1. + FRAC_1_SQRT_3), &mut self.buffer1);
        w_matrix.value_inplace(r + dr / 2. * (1. - FRAC_1_SQRT_3), &mut self.buffer2);

        self.w_deriv_ref.copy_from(&self.buffer1);
        zip!(self.w_deriv_ref.as_mut(), self.buffer2.as_ref()).for_each(|unzip!(w, b)| *w = (*w - b) * SQRT_3 / dr);

        zip!(self.buffer1.as_mut(), self.buffer2.as_ref()).for_each(|unzip!(w, b)| *w = (*w + b) / 2.0);

        // get in local basis: w_ref, adiabatic_transf, adiabatic_connection_buffer
        self_adjoint_evd_inplace(
            self.buffer1.as_ref(),
            self.w_ref.as_mut(),
            Some(self.buffer2.as_mut()),
            &mut self.diagonalisation_buffer,
        );
        matmul(
            self.adiabatic_connection_buffer.as_mut(),
            faer::Accum::Replace,
            self.buffer2.transpose(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq,
        );
        self.adiabatic_transf.copy_from(self.buffer2.transpose());

        // convert w_deriv_ref to local basis
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            self.w_deriv_ref.as_ref(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq,
        );
        matmul(
            self.w_deriv_ref.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_transf.as_ref(),
            self.buffer1.as_ref(),
            1.0,
            faer::Par::Seq,
        );

        let mut w_deriv_off_estimate = 0.0;
        zip!(self.w_deriv_ref.as_ref()).for_each_triangular_lower(faer::linalg::zip::Diag::Skip, |unzip!(x)| {
            w_deriv_off_estimate = f64::max(x.abs(), w_deriv_off_estimate)
        });

        let mut average_wave_vector = 0.0;
        let n = w_matrix.size();
        zip!(self.w_ref.as_ref()).for_each(|unzip!(x)| average_wave_vector += f64::sqrt(x.abs()));
        average_wave_vector /= n as f64;

        let mut w_dderiv_estimate = 0.0;
        {
            make_guard!(n);
            let n = self.w_ref.nrows().bind(n);

            let w_ref_prev = self.y1.as_shape_mut(n);
            let w_ref = self.w_ref.as_shape_mut(n);
            let w_deriv_ref = self.w_deriv_ref.diagonal().as_shape(n);

            let dr_mid = (dr + dr_prev) / 2.0;
            for i in n.indices() {
                w_dderiv_estimate += 2. / (dr_mid * dr_mid) * (w_ref[i] - w_ref_prev[i] - w_deriv_ref[i] * dr_mid).abs()
            }
        }
        w_dderiv_estimate /= n as f64;

        self.dr_next =
            self.step_strat
                .get_step(r + dr, dr, average_wave_vector, w_deriv_off_estimate, Some(w_dderiv_estimate))
    }
}
