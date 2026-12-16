use std::f64::consts::PI;

use crate::multi_channel::diabatic_log_derivative::{
    diag_mat_mul_inplace,
    identity_plus_scaled,
    mat_diag_add_inplace,
    mat_diag_mul_inplace,
    mat_diag_sub_inplace,
    symmetric_matmul,
};
use crate::multi_channel::{
    Matrix,
    WMatrix,
};
use crate::single_channel::imbedding::ReducedImbeddings;
use crate::step_strategy::ConstRefStepStrat;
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
    get_ldlt_inverse_buffer,
    get_self_adjoint_evd_buffer,
    inverse_ldlt_inplace_nodes,
    self_adjoint_evd_inplace,
};
use faer::Accum::Replace;
use faer::diag::Diag;
use faer::dyn_stack::MemBuffer;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::DenseSolveCore;
use faer::matrix_free::LinOp as _;
use faer::{
    Shape,
    make_guard,
    unzip,
    zip,
};

pub struct QuasiAdiabaticLogDerivative<'a, W>
where
    W: WMatrix<f64>,
{
    w_matrix: &'a W,
    solution: Solution<LogDeriv<Matrix>>,
    solution_local: Solution<LogDeriv<Matrix>>,
    nodes: Nodes,

    step: LogDerivativeStep<'a>,
    step_strat: ConstRefStepStrat,
}

impl<'a, W: WMatrix<f64>> QuasiAdiabaticLogDerivative<'a, W> {
    pub fn new(w_matrix: &'a W, step_strat: ConstRefStepStrat, boundary: Boundary<Matrix>) -> Self {
        let r = boundary.r_start;
        let dr = match boundary.direction {
            Direction::Inwards => -(step_strat.init_step(r).abs()),
            Direction::Outwards => step_strat.init_step(r).abs(),
        };
        let solution = Solution {
            r,
            dr,
            sol: LogDeriv(boundary.derivative * boundary.value.partial_piv_lu().inverse()),
        };

        let mut step = LogDerivativeStep::new(w_matrix.size());
        w_matrix.value_inplace(r, &mut step.w_matrix_buffer);
        self_adjoint_evd_inplace(
            step.w_matrix_buffer.as_ref(),
            step.w_ref.as_mut(),
            None,
            &mut step.diagonalisation_buffer,
        );

        Self {
            step,
            // adiabatic_transformation is initialized to Id
            solution_local: solution.clone(),
            solution,
            nodes: Nodes(0),
            step_strat,
            w_matrix,
        }
    }

    pub fn from_log_derivative(
        w_matrix: &'a W,
        step_strat: ConstRefStepStrat,
        solution: Solution<LogDeriv<Matrix>>,
        nodes: Nodes,
    ) -> Self {
        let mut step = LogDerivativeStep::new(w_matrix.size());
        w_matrix.value_inplace(solution.r, &mut step.w_matrix_buffer);
        self_adjoint_evd_inplace(
            step.w_matrix_buffer.as_ref(),
            step.w_ref.as_mut(),
            None,
            &mut step.diagonalisation_buffer,
        );

        Self {
            step,
            step_strat,
            // adiabatic_transformation is initialized to Id
            solution_local: solution.clone(),
            solution,
            nodes,
            w_matrix,
        }
    }

    fn step_r_target(&mut self, r: Option<f64>) {
        let wavelength = {
            let max_g_val = self
                .step
                .w_ref
                .column_vector()
                .iter()
                .max_by(|a, b| a.partial_cmp(b).unwrap())
                .unwrap();

            2. * PI / max_g_val.abs().sqrt()
        };
        let dr = self
            .step_strat
            .get_step(self.solution_local.r, self.solution_local.dr, wavelength);

        let (dr, r_end) = step_towards(self.solution_local.r, r, dr);
        self.solution_local.dr = dr;

        self.step
            .perform_step(&mut self.solution_local, r_end, &mut self.nodes, self.w_matrix);
    }
}

impl<W: WMatrix<f64>> Propagator<LogDeriv<Matrix>> for QuasiAdiabaticLogDerivative<'_, W> {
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

impl<W: WMatrix<f64>> WithNodeCount for QuasiAdiabaticLogDerivative<'_, W> {
    fn nodes(&self) -> Nodes {
        self.nodes
    }
}

impl<'a, W: WMatrix<f64>> WithConnectionWatcher<'a, Matrix> for QuasiAdiabaticLogDerivative<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<Matrix>) {
        self.step.wave_storage = Some(wave_storage)
    }
}

/// Step `dr` from `r_a` to `r_b` in the eigenbasis of `W` at its middle, with the eigenvalues as
/// the reference `W_ref` (<https://doi.org/10.1016/0010-4655(94)90200-3>).
///
/// The difference from the reference vanishes at the middle and enters by the Simpson rule, with
/// weights `dr / 6` at the ends. The imbeddings are `~1 / dr`, which cancels in the new
/// log-derivative and would lose `~ε / dr` to rounding, so the step is written without it. With the
/// reduced imbedding `a = y1 - 1/dr` of the reference, the `factor` `f` and `shift` `g` of
/// [`ReducedImbeddings::factor_and_shift`], and `1` the identity matrix,
///
/// ```text
/// A = a - dr/6 (W_a - W_ref),    S = (1 + dr (Y + A))^-1 (Y + A),
/// Y_new = g - dr/6 (W_b - W_ref) + f S f,    Psi(r_a) = (1 + dr (Y + A))^-1 f Psi(r_b).
/// ```
struct LogDerivativeStep<'a> {
    buffer1: Matrix,
    buffer2: Matrix,

    inverse_buffer: MemBuffer,
    diagonalisation_buffer: MemBuffer,

    /// `a`
    y1: Diag<f64>,
    factor: Diag<f64>,
    shift: Diag<f64>,

    w_matrix_buffer: Matrix,
    w_ref: Diag<f64>,
    adiabatic_transf: Matrix,
    adiabatic_connection: Matrix,

    wave_storage: Option<&'a mut dyn ConnectionWatcher<Matrix>>,
}

impl LogDerivativeStep<'_> {
    pub fn new(size: usize) -> Self {
        Self {
            buffer1: Matrix::zeros(size, size),
            buffer2: Matrix::zeros(size, size),
            inverse_buffer: get_ldlt_inverse_buffer(size),
            diagonalisation_buffer: get_self_adjoint_evd_buffer(size),

            y1: Diag::zeros(size),
            factor: Diag::zeros(size),
            shift: Diag::zeros(size),

            w_matrix_buffer: Matrix::zeros(size, size),
            w_ref: Diag::zeros(size),
            adiabatic_transf: Matrix::identity(size, size),
            adiabatic_connection: Matrix::zeros(size, size),

            wave_storage: None,
        }
    }

    #[rustfmt::skip]
    fn perform_step(&mut self, sol: &mut Solution<LogDeriv<Matrix>>, r_end: f64, nodes: &mut Nodes, w_matrix: &impl WMatrix<f64>) {
        let dr = sol.dr;

        // get w_ref, adiabatic_transf and adiabatic_connection
        w_matrix.value_inplace(sol.r + dr / 2., &mut self.buffer1);
        self_adjoint_evd_inplace(
            self.buffer1.as_ref(),
            self.w_ref.as_mut(),
            Some(self.buffer2.as_mut()),
            &mut self.diagonalisation_buffer
        );
        matmul(
            self.adiabatic_connection.as_mut(),
            Replace,
            self.buffer2.transpose(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq,
        );
        self.adiabatic_transf.copy_from(self.buffer2.transpose());

        // calculate y1, factor and shift of the reduced imbeddings
        {
	        make_guard!(n);
            let n = self.w_ref.nrows().bind(n);

            let mut y1 = self.y1.as_shape_mut(n);
            let mut factor = self.factor.as_shape_mut(n);
            let mut shift = self.shift.as_shape_mut(n);

            let w_ref = self.w_ref.as_shape(n);

            for i in n.indices() {
                let imbeddings = ReducedImbeddings::constant(w_ref[i], dr);

                y1[i] = imbeddings.y1;
                (factor[i], shift[i]) = imbeddings.factor_and_shift(dr);
            }
        }

        // transform Y_{n-1} to local basis
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            sol.sol.0.as_ref(),
            self.adiabatic_connection.transpose(),
            1.0,
            faer::Par::Seq
        );
        matmul(
            sol.sol.0.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_connection.as_ref(),
            self.buffer1.as_ref(),
            1.0,
            faer::Par::Seq
        );

        // transform W(a) to local basis
        matmul(
            self.buffer2.as_mut(),
            faer::Accum::Replace,
            self.w_matrix_buffer.as_ref(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq
        );
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_transf.as_ref(),
            self.buffer2.as_ref(),
            1.0,
            faer::Par::Seq
        );
        // buffer1 has W(a) in local basis

        mat_diag_sub_inplace(self.buffer1.as_mut(), self.w_ref.as_ref());
        zip!(sol.sol.0.as_mut(), self.buffer1.as_ref())
        .for_each(|unzip!(y, w_a)| {
            *y -= dr / 6. * w_a
        });
        mat_diag_add_inplace(sol.sol.0.as_mut(), self.y1.as_ref());
        // sol is now Y + A

        // 1 + dr (Y + A) = dr (Y + y1), with the imbedding y1 = 1/dr + A of the step. The nodes are
        // the negative eigenvalues of Y + y1 outwards (dr > 0) and the positive ones inwards
        // (dr < 0), so in both directions the negative eigenvalues of dr (Y + y1).
        identity_plus_scaled(self.buffer1.as_mut(), dr, sol.sol.0.as_ref());
        nodes.0 += inverse_ldlt_inplace_nodes(self.buffer1.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
        // buffer2 is (1 + dr (Y + A))^-1

        // symmetric, since both factors are functions of Y + A
        symmetric_matmul(self.buffer1.as_mut(), self.buffer2.as_ref(), sol.sol.0.as_ref(), 1.);
        // buffer1 is S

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
        // sol is now g + f S f

        w_matrix.value_inplace(r_end, &mut self.w_matrix_buffer);
        // transform W(b) to local basis
        matmul(
            self.buffer2.as_mut(),
            faer::Accum::Replace,
            self.w_matrix_buffer.as_ref(),
            self.adiabatic_transf.transpose(),
            1.0,
            faer::Par::Seq
        );
        matmul(
            self.buffer1.as_mut(),
            faer::Accum::Replace,
            self.adiabatic_transf.as_ref(),
            self.buffer2.as_ref(),
            1.0,
            faer::Par::Seq
        );
        // buffer1 has W(b) in local basis

        mat_diag_sub_inplace(self.buffer1.as_mut(), self.w_ref.as_ref());
        zip!(sol.sol.0.as_mut(), self.buffer1.as_ref())
        .for_each(|unzip!(y, w_b)| {
            *y -= dr / 6. * w_b
        });
        // sol is Y_new in local basis

        sol.r = r_end;
    }
}
