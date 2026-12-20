use std::marker::PhantomData;

use crate::multi_channel::{
    LogDerivMethod,
    LogDerivativePropagator,
    Matrix,
    WMatrix,
    diag_mat_mul_inplace,
    identity_plus_scaled,
    local_wavelength,
    mat_diag_add_inplace,
    mat_diag_mul_inplace,
    mat_diag_sub_inplace,
    symmetric_matmul,
};
use crate::single_channel::imbedding::ReducedImbeddings;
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
use cc_matrix_utils::faer::{
    copy_lower_to_upper,
    get_ldlt_inverse_buffer,
    inverse_ldlt_inplace,
    inverse_ldlt_inplace_nodes,
};
use faer::Accum::{
    Add,
    Replace,
};
use faer::Par::Seq;
use faer::diag::Diag;
use faer::dyn_stack::MemBuffer;
use faer::linalg::matmul::triangular::BlockStructure;
use faer::linalg::matmul::{
    matmul,
    triangular,
};
use faer::linalg::solvers::DenseSolveCore;
use faer::matrix_free::LinOp as _;
use faer::{
    Shape,
    make_guard,
    unzip,
    zip,
};

/// Constant diagonal reference of the log-derivative steps (doi: 10.1063/1.451472).
pub trait LogDerivReference {
    /// Sets `w_ref` to the reference of a step with the value `w_c` of `W` at its middle.
    fn w_ref(w_c: &Matrix, w_ref: &mut Diag<f64>);
}

pub type JohnsonLogDerivative<'a, W> = DiabaticLogDerivative<'a, Johnson, W>;
pub type ManolopoulosLogDerivative<'a, W> = DiabaticLogDerivative<'a, DiabaticManolopoulos, W>;

/// The Johnson log-derivative method with its step strategy, creating [`JohnsonLogDerivative`]
/// propagators.
#[derive(Clone, Debug)]
pub struct JohnsonMethod {
    pub step: ConstRefStepStrat,
}

impl LogDerivMethod for JohnsonMethod {
    fn propagator<'a, W: WMatrix<f64>>(
        &self,
        boundary: Boundary<Matrix>,
        w: &'a W,
    ) -> Box<dyn LogDerivativePropagator<'a> + 'a> {
        Box::new(JohnsonLogDerivative::new(w, self.step.clone(), boundary))
    }
}

/// The diabatic Manolopoulos log-derivative method with its step strategy, creating
/// [`ManolopoulosLogDerivative`] propagators.
#[derive(Clone, Debug)]
pub struct ManolopoulosMethod {
    pub step: ConstRefStepStrat,
}

impl LogDerivMethod for ManolopoulosMethod {
    fn propagator<'a, W: WMatrix<f64>>(
        &self,
        boundary: Boundary<Matrix>,
        w: &'a W,
    ) -> Box<dyn LogDerivativePropagator<'a> + 'a> {
        Box::new(ManolopoulosLogDerivative::new(w, self.step.clone(), boundary))
    }
}

pub struct Johnson;
impl LogDerivReference for Johnson {
    fn w_ref(_w_c: &Matrix, w_ref: &mut Diag<f64>) {
        zip!(w_ref.as_mut()).for_each(|unzip!(w)| *w = 0.);
    }
}

pub struct DiabaticManolopoulos;
impl LogDerivReference for DiabaticManolopoulos {
    fn w_ref(w_c: &Matrix, w_ref: &mut Diag<f64>) {
        zip!(w_ref.as_mut(), w_c.diagonal()).for_each(|unzip!(w, w_c)| *w = *w_c);
    }
}

pub struct DiabaticLogDerivative<'a, R, W>
where
    R: LogDerivReference,
    W: WMatrix<f64>,
{
    w_matrix: &'a W,
    solution: Solution<LogDeriv<Matrix>>,
    nodes: Nodes,

    step: LogDerivativeStep<'a, R>,
    step_strat: ConstRefStepStrat,
}

impl<'a, R: LogDerivReference, W: WMatrix<f64>> DiabaticLogDerivative<'a, R, W> {
    pub fn new(w_matrix: &'a W, step_strat: ConstRefStepStrat, boundary: Boundary<Matrix>) -> Self {
        let r = boundary.r_start;
        let solution = Solution {
            r,
            dr: boundary.direction.signed_step(step_strat.init_step(r)),
            sol: LogDeriv(boundary.derivative * boundary.value.partial_piv_lu().inverse()),
        };

        Self::from_log_derivative(w_matrix, step_strat, solution, Nodes(0))
    }

    pub fn from_log_derivative(
        w_matrix: &'a W,
        step_strat: ConstRefStepStrat,
        solution: Solution<LogDeriv<Matrix>>,
        nodes: Nodes,
    ) -> Self {
        let mut step = LogDerivativeStep::new(w_matrix.size());
        w_matrix.value_inplace(solution.r, &mut step.w_matrix_buffer);

        Self {
            step,
            step_strat,
            solution,
            nodes,
            w_matrix,
        }
    }

    fn step_r_target(&mut self, r: Option<f64>) {
        let wavelength = local_wavelength(&self.step.w_matrix_buffer);
        let dr = self.step_strat.get_step(self.solution.r, self.solution.dr, wavelength);

        let (dr, r_end) = step_towards(self.solution.r, r, dr);
        self.solution.dr = dr;

        self.step
            .perform_step(&mut self.solution, r_end, &mut self.nodes, self.w_matrix);
    }
}

impl<R: LogDerivReference, W: WMatrix<f64>> Propagator<LogDeriv<Matrix>> for DiabaticLogDerivative<'_, R, W> {
    fn step(&mut self) -> &Solution<LogDeriv<Matrix>> {
        self.step_r_target(None);

        &self.solution
    }

    fn propagate_to(&mut self, r: f64) -> &Solution<LogDeriv<Matrix>> {
        while (self.solution.r - r) * self.solution.dr.signum() < 0. {
            self.step_r_target(Some(r));
        }

        &self.solution
    }
}

impl<R: LogDerivReference, W: WMatrix<f64>> WithNodeCount for DiabaticLogDerivative<'_, R, W> {
    fn nodes(&self) -> Nodes {
        self.nodes
    }
}

impl<'a, R: LogDerivReference, W: WMatrix<f64>> WithConnectionWatcher<'a, Matrix> for DiabaticLogDerivative<'a, R, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<Matrix>) {
        self.step.wave_storage = Some(wave_storage)
    }
}

/// Step `dr` over two half steps `h = dr / 2`, from `r_a` through `r_c` to `r_b`
/// (<https://doi.org/10.1016/0010-4655(94)90200-3>).
///
/// The imbeddings of the method are all `~1 / dr`, which cancels in the new log-derivative and
/// would lose `~ε / dr` to rounding, so the step is written without it. The reference `W_ref` has
/// over a half step the reduced imbedding `a = y1 - 1/h`, and the `factor` `f` and `shift` `g` of
/// [`ReducedImbeddings::factor_and_shift`]. With `1` the identity matrix,
///
/// ```text
/// X = h²/6 (W_c - W_ref),    G = a - 2h/3 (1 + X)^-1 (W_c - W_ref),
/// E = (g - a + f (1 + h G)^-1 G f) / 2,
/// ```
///
/// where `1/dr - E` is the imbedding `y23` of the whole step, after elimination of `r_c`. Then
///
/// ```text
/// A = a - h/3 (W_a - W_ref) + E,    T = (1 + dr (Y + A))^-1 (Y + A + E),
/// Y_new = a - h/3 (W_b - W_ref) + 2 E + (1 - dr E) T,
/// Psi(r_a) = (1 + dr (Y + A))^-1 (1 - dr E) Psi(r_b).
/// ```
///
/// The connection equals `1 - dr T`, but this difference is inaccurate next to a zero of the
/// wavefunction at `r_b`, where `T` is large.
struct LogDerivativeStep<'a, R: LogDerivReference> {
    buffer1: Matrix,
    buffer2: Matrix,
    inverse_buffer: MemBuffer,

    /// `E`
    e: Matrix,
    w_ref: Diag<f64>,
    /// `a`
    y1: Diag<f64>,
    factor: Diag<f64>,
    shift: Diag<f64>,

    reference: PhantomData<R>,
    w_matrix_buffer: Matrix,

    wave_storage: Option<&'a mut dyn ConnectionWatcher<Matrix>>,
}

impl<R: LogDerivReference> LogDerivativeStep<'_, R> {
    pub fn new(size: usize) -> Self {
        Self {
            buffer1: Matrix::zeros(size, size),
            buffer2: Matrix::zeros(size, size),
            inverse_buffer: get_ldlt_inverse_buffer(size),

            e: Matrix::zeros(size, size),
            w_ref: Diag::zeros(size),
            y1: Diag::zeros(size),
            factor: Diag::zeros(size),
            shift: Diag::zeros(size),

            w_matrix_buffer: Matrix::zeros(size, size),

            reference: PhantomData,
            wave_storage: None,
        }
    }

    #[rustfmt::skip]
    fn perform_step(&mut self, sol: &mut Solution<LogDeriv<Matrix>>, r_end: f64, nodes: &mut Nodes, w_matrix: &impl WMatrix<f64>) {
        let dr = sol.dr;
        let h = dr / 2.0;

        w_matrix.value_inplace(sol.r + h, &mut self.e);
        R::w_ref(&self.e, &mut self.w_ref);
        self.get_reference_imbeddings(h);

        mat_diag_sub_inplace(self.e.as_mut(), self.w_ref.as_ref());
        // e is W_c - W_ref

        identity_plus_scaled(self.buffer1.as_mut(), h * h / 6., self.e.as_ref());
        inverse_ldlt_inplace(self.buffer1.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
        // buffer2 is (1 + X)^-1

        symmetric_matmul(self.buffer1.as_mut(), self.buffer2.as_ref(), self.e.as_ref(), -2. * h / 3.);
        mat_diag_add_inplace(self.buffer1.as_mut(), self.y1.as_ref());
        // buffer1 is G

        identity_plus_scaled(self.e.as_mut(), h, self.buffer1.as_ref());
        inverse_ldlt_inplace(self.e.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
        // buffer2 is (1 + h G)^-1

        symmetric_matmul(self.e.as_mut(), self.buffer2.as_ref(), self.buffer1.as_ref(), 1.);
        mat_diag_mul_inplace(self.e.as_mut(), self.factor.as_ref());
        diag_mat_mul_inplace(self.factor.as_ref(), self.e.as_mut());
        mat_diag_add_inplace(self.e.as_mut(), self.shift.as_ref());
        mat_diag_sub_inplace(self.e.as_mut(), self.y1.as_ref());
        self.e *= 0.5;
        // e is E

        mat_diag_sub_inplace(self.w_matrix_buffer.as_mut(), self.w_ref.as_ref());
        self.w_matrix_buffer *= -h / 3.;
        mat_diag_add_inplace(self.w_matrix_buffer.as_mut(), self.y1.as_ref());
        zip!(self.w_matrix_buffer.as_mut(), self.e.as_ref(), sol.sol.0.as_ref())
        .for_each(|unzip!(y, e, sol)| {
            *y += e + sol
        });
        // w_matrix_buffer is Y + A

        // 1 + dr (Y + A) = dr (Y + y1), with the imbedding y1 = 1/dr + A of the whole step. The
        // nodes are the negative eigenvalues of Y + y1 outwards (dr > 0) and the positive ones
        // inwards (dr < 0), so in both directions the negative eigenvalues of dr (Y + y1).
        identity_plus_scaled(self.buffer1.as_mut(), dr, self.w_matrix_buffer.as_ref());
        nodes.0 += inverse_ldlt_inplace_nodes(self.buffer1.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
        // buffer2 is (1 + dr (Y + A))^-1

        zip!(self.w_matrix_buffer.as_mut(), self.e.as_ref())
        .for_each(|unzip!(y, e)| {
            *y += e
        });
        matmul(self.buffer1.as_mut(), Replace, self.buffer2.as_ref(), self.w_matrix_buffer.as_ref(), 1.0, Seq);
        // buffer1 is T, which is not symmetric

        if let Some(wave_storage) = &mut self.wave_storage {
            self.w_matrix_buffer.copy_from(&self.buffer2);
            matmul(self.w_matrix_buffer.as_mut(), Add, self.buffer2.as_ref(), self.e.as_ref(), -dr, Seq);
            wave_storage.connection_at(r_end, &self.w_matrix_buffer)
        }

        w_matrix.value_inplace(r_end, &mut self.w_matrix_buffer);

        // T - dr E T is symmetric only as a sum, so the lower triangle of the whole Y_new is
        // calculated and then mirrored
        triangular::matmul(
            sol.sol.0.as_mut(),
            BlockStructure::TriangularLower,
            Replace,
            self.e.as_ref(),
            BlockStructure::Rectangular,
            self.buffer1.as_ref(),
            BlockStructure::Rectangular,
            -dr,
            Seq,
        );
        zip!(sol.sol.0.as_mut(), self.buffer1.as_ref(), self.e.as_ref(), self.w_matrix_buffer.as_ref())
        .for_each_triangular_lower(faer::linalg::zip::Diag::Include, |unzip!(y, t, e, w_b)| {
            *y += t + 2. * e - h / 3. * w_b
        });
        zip!(sol.sol.0.diagonal_mut(), self.y1.as_ref(), self.w_ref.as_ref())
        .for_each(|unzip!(y, y1, w_ref)| {
            *y += y1 + h / 3. * w_ref
        });
        copy_lower_to_upper(sol.sol.0.as_mut());
        // sol is Y_new

        sol.r = r_end;
    }

    /// Calculates `y1`, `factor` and `shift` of the reference `w_ref` over the half step `h`.
    fn get_reference_imbeddings(&mut self, h: f64) {
        make_guard!(n);
        let n = self.w_ref.nrows().bind(n);

        let mut y1 = self.y1.as_shape_mut(n);
        let mut factor = self.factor.as_shape_mut(n);
        let mut shift = self.shift.as_shape_mut(n);
        let w_ref = self.w_ref.as_shape(n);

        for i in n.indices() {
            let imbeddings = ReducedImbeddings::constant(w_ref[i], h);

            y1[i] = imbeddings.y1;
            (factor[i], shift[i]) = imbeddings.factor_and_shift(h);
        }
    }
}
