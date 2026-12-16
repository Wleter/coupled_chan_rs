use std::mem::swap;

use crate::multi_channel::{
    Matrix,
    WMatrix,
    local_wavelength,
};
use crate::single_channel::numerov::{
    taylor_solution,
    w_derivatives,
};
use crate::step_strategy::ConstRefStepStrat;
use crate::{
    Boundary,
    ConnectionWatcher,
    Direction,
    Propagator,
    Ratio,
    Solution,
    WithConnectionWatcher,
};
use cc_matrix_utils::faer::{
    get_ldlt_inverse_buffer,
    inverse_ldlt_inplace,
};
use faer::dyn_stack::MemBuffer;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::DenseSolveCore;
use faer::{
    Accum,
    Par,
    unzip,
    zip,
};

// todo! look whether V(r) is evaluated at correct values

/// 10.1063/1.436421
pub struct RatioNumerov<'a, W: WMatrix<f64>> {
    w_matrix: &'a W,
    step: ConstRefStepStrat,

    solution: Solution<Ratio<Matrix>>,

    // `W` at `r`, `r - dr` and `r - 2 dr`
    w_matrix_buffer: Matrix,
    w_last: Matrix,
    w_prev_last: Matrix,
    prev_sol: Ratio<Matrix>,

    // `f = 1 + dr² W / 12` at `r`, `r - dr` and `r - 2 dr`
    f: Matrix,
    f_last: Matrix,
    f_prev_last: Matrix,

    id: Matrix,
    buffer1: Matrix,
    buffer2: Matrix,
    buffer3: Matrix,
    inverse_buffer: MemBuffer,

    wave_storage: Option<&'a mut dyn ConnectionWatcher<Matrix>>,
}

/// Sets `f` to the Numerov factor `1 + dr² W / 12` of `F = f Psi`, with `id` the identity.
fn set_numerov_f(f: &mut Matrix, id: &Matrix, dr: f64, w: &Matrix) {
    zip!(f.as_mut(), id.as_ref(), w.as_ref()).for_each(|unzip!(f, u, w)| *f = u + dr * dr / 12. * w);
}

impl<'a, W: WMatrix<f64>> RatioNumerov<'a, W> {
    pub fn new(w_matrix: &'a W, step: ConstRefStepStrat, boundary: Boundary<Matrix>) -> Self {
        let size = w_matrix.size();
        let r = boundary.r_start;
        let dr = match boundary.direction {
            Direction::Inwards => -(step.init_step(r).abs()),
            Direction::Outwards => step.init_step(r).abs(),
        };

        // W(r + k dr) for k = -2..=2
        let w = [-2., -1., 0., 1., 2.].map(|k| {
            let mut value = Matrix::zeros(size, size);
            w_matrix.value_inplace(r + k * dr, &mut value);

            value
        });
        let w_matrix_buffer = w[2].clone();
        let w_last = w[1].clone();
        let w_prev_last = w[0].clone();

        let id = Matrix::identity(size, size);

        let f_last = &id + dr * dr / 12. * &w[1];
        let f_prev_last = &id + dr * dr / 12. * &w[0];
        let f = &id + dr * dr / 12. * &w_matrix_buffer;

        // The ratios F(r) F(r - dr)^-1 and F(r - dr) F(r - 2 dr)^-1 of `F = f Psi` need Psi behind
        // the start
        let [psi_last, psi_prev_last] = taylor_solution(
            &w_derivatives(w, dr),
            boundary.value.clone(),
            boundary.derivative,
            [-dr, -2. * dr],
            |a, b| a * b,
        );

        let sol = Ratio(&f * &boundary.value * (&f_last * &psi_last).partial_piv_lu().inverse());
        let prev_sol = Ratio(&f_last * &psi_last * (&f_prev_last * &psi_prev_last).partial_piv_lu().inverse());

        Self {
            w_matrix,
            step,
            solution: Solution { r, dr, sol },
            f,
            f_last,
            f_prev_last,
            prev_sol,

            w_matrix_buffer,
            w_last,
            w_prev_last,

            id,
            buffer1: Matrix::zeros(size, size),
            buffer2: Matrix::zeros(size, size),
            buffer3: Matrix::zeros(size, size),
            inverse_buffer: get_ldlt_inverse_buffer(size),

            wave_storage: None,
        }
    }

    // The `f` factors of a new step size are rebuilt from the stored `W`, not rescaled as
    // `f / 4 + 3 / 4` or `4 f - 3`: for a small `dr`, `f` holds `dr² W / 12` only to a rounding
    // error `~ ε` large relative to it, and rescaling by 4 at each doubling would keep that
    // relative error while the term grows.

    fn halve_the_step(&mut self) {
        // f^-1 R f_last = Psi(r) Psi(r - dr)^-1, then the ratio of `F` for the halved step
        inverse_ldlt_inplace(self.f.as_ref(), self.buffer1.as_mut(), &mut self.inverse_buffer);

        matmul(
            self.buffer2.as_mut(),
            Accum::Replace,
            self.buffer1.as_ref(),
            self.solution.sol.0.as_ref(),
            1.,
            Par::Seq,
        );

        matmul(
            self.solution.sol.0.as_mut(),
            Accum::Replace,
            self.buffer2.as_ref(),
            self.f_last.as_ref(),
            1.,
            Par::Seq,
        );

        self.solution.dr /= 2.0;
        let dr = self.solution.dr;
        set_numerov_f(&mut self.f, &self.id, dr, &self.w_matrix_buffer);
        set_numerov_f(&mut self.f_last, &self.id, dr, &self.w_last);

        matmul(
            self.buffer1.as_mut(),
            Accum::Replace,
            self.f.as_ref(),
            self.solution.sol.0.as_ref(),
            1.,
            Par::Seq,
        );

        inverse_ldlt_inplace(self.f_last.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);

        matmul(
            self.solution.sol.0.as_mut(),
            Accum::Replace,
            self.buffer1.as_ref(),
            self.buffer2.as_ref(),
            1.,
            Par::Seq,
        );

        // F(r - dr) from the Numerov recurrence F(r) + F(r - 2 dr) = U(r - dr) F(r - dr); `W` and
        // `f` at `r - dr` go to the `prev_last` slots and are swapped into the `last` ones at the
        // end
        self.w_matrix.value_inplace(self.solution.r - dr, &mut self.w_prev_last);
        set_numerov_f(&mut self.f_prev_last, &self.id, dr, &self.w_prev_last);

        zip!(self.buffer1.as_mut(), self.id.as_ref(), self.f_prev_last.as_ref())
            .for_each(|unzip!(b1, u, f)| *b1 = 12. * u - 10. * f);
        // buffer1 is (2 + 10T_n)

        inverse_ldlt_inplace(self.buffer1.as_ref(), self.buffer3.as_mut(), &mut self.inverse_buffer);
        // buffer3 is (2 + 10T_n)^-1

        matmul(
            self.buffer1.as_mut(),
            Accum::Replace,
            self.f_prev_last.as_ref(),
            self.buffer3.as_ref(),
            1.,
            Par::Seq,
        );
        // buffer1 is U_n^-1

        zip!(self.buffer2.as_mut(), self.solution.sol.0.as_ref(), self.id.as_ref())
            .for_each(|unzip!(b2, sol, u)| *b2 = sol + u);

        matmul(
            self.prev_sol.0.as_mut(),
            Accum::Replace,
            self.buffer1.as_ref(),
            self.buffer2.as_ref(),
            1.,
            Par::Seq,
        );

        inverse_ldlt_inplace(self.prev_sol.0.as_ref(), self.buffer1.as_mut(), &mut self.inverse_buffer);

        matmul(
            self.buffer2.as_mut(),
            Accum::Replace,
            self.solution.sol.0.as_ref(),
            self.buffer1.as_ref(),
            1.,
            Par::Seq,
        );

        swap(&mut self.solution.sol.0, &mut self.buffer2);
        swap(&mut self.f_prev_last, &mut self.f_last);
        swap(&mut self.w_prev_last, &mut self.w_last);
    }

    fn double_the_step(&mut self) {
        // f^-1 R R_prev f_prev_last = Psi(r) Psi(r - 2 dr)^-1, then the ratio of `F` for the
        // doubled step
        matmul(
            self.buffer1.as_mut(),
            Accum::Replace,
            self.solution.sol.0.as_ref(),
            self.prev_sol.0.as_ref(),
            1.,
            Par::Seq,
        );

        inverse_ldlt_inplace(self.f.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);

        matmul(
            self.buffer3.as_mut(),
            Accum::Replace,
            self.buffer2.as_ref(),
            self.buffer1.as_ref(),
            1.,
            Par::Seq,
        );

        matmul(
            self.solution.sol.0.as_mut(),
            Accum::Replace,
            self.buffer3.as_ref(),
            self.f_prev_last.as_ref(),
            1.,
            Par::Seq,
        );

        self.solution.dr *= 2.;
        let dr = self.solution.dr;
        set_numerov_f(&mut self.f, &self.id, dr, &self.w_matrix_buffer);
        set_numerov_f(&mut self.f_last, &self.id, dr, &self.w_prev_last);
        swap(&mut self.w_last, &mut self.w_prev_last);

        matmul(
            self.buffer1.as_mut(),
            Accum::Replace,
            self.f.as_ref(),
            self.solution.sol.0.as_ref(),
            1.,
            Par::Seq,
        );

        inverse_ldlt_inplace(self.f_last.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);

        matmul(
            self.solution.sol.0.as_mut(),
            Accum::Replace,
            self.buffer1.as_ref(),
            self.buffer2.as_ref(),
            1.,
            Par::Seq,
        );

        // `prev_sol`, `f_prev_last` and `w_prev_last` would need the point `r - 2 dr` of the
        // doubled step; they are unused until `perform_step` sets them
    }

    fn perform_step(&mut self) {
        self.solution.r += self.solution.dr;

        inverse_ldlt_inplace(self.f.as_ref(), self.buffer3.as_mut(), &mut self.inverse_buffer);
        // buffer3 is f_n^-1

        zip!(self.buffer2.as_mut(), self.id.as_ref(), self.buffer3.as_ref())
            .for_each(|unzip!(b3, u, f_inv)| *b3 = 12. * f_inv - 10. * u);
        // buffer2 is U_n

        inverse_ldlt_inplace(
            self.solution.sol.0.as_ref(),
            self.prev_sol.0.as_mut(),
            &mut self.inverse_buffer,
        );
        // prev_sol is R^{-1}_{n-1}

        zip!(self.prev_sol.0.as_mut(), self.buffer2.as_ref()).for_each(|unzip!(sol, u)| *sol = u - *sol);
        // prev_sol is R_n

        swap(&mut self.prev_sol, &mut self.solution.sol);

        swap(&mut self.w_prev_last, &mut self.w_last);
        swap(&mut self.w_last, &mut self.w_matrix_buffer);
        self.w_matrix.value_inplace(self.solution.r, &mut self.w_matrix_buffer);

        swap(&mut self.f_prev_last, &mut self.f_last);
        swap(&mut self.f_last, &mut self.f);
        set_numerov_f(&mut self.f, &self.id, self.solution.dr, &self.w_matrix_buffer);

        if let Some(w) = &mut self.wave_storage {
            inverse_ldlt_inplace(self.solution.sol.0.as_ref(), self.buffer2.as_mut(), &mut self.inverse_buffer);
            // buffer2 is R_n^-1

            w.connection_at(self.solution.r, &(&self.buffer3 * &self.buffer2 * &self.f));
        }
    }
}

impl<W: WMatrix<f64>> Propagator<Ratio<Matrix>> for RatioNumerov<'_, W> {
    fn step(&mut self) -> &Solution<Ratio<Matrix>> {
        let wavelength = local_wavelength(&self.w_matrix_buffer);
        let dr = self.step.get_step(self.solution.r, self.solution.dr, wavelength).abs();

        if dr >= 2.0 * self.solution.dr.abs() {
            self.double_the_step()
        }

        while dr < self.solution.dr.abs() {
            self.halve_the_step();
        }

        self.perform_step();

        &self.solution
    }

    fn propagate_to(&mut self, r: f64) -> &Solution<Ratio<Matrix>> {
        while (self.solution.r - r) * self.solution.dr.signum() < 0. {
            self.step();
        }

        &self.solution
    }
}

impl<'a, W: WMatrix<f64>> WithConnectionWatcher<'a, Matrix> for RatioNumerov<'a, W> {
    fn insert_watcher(&mut self, wave_storage: &'a mut dyn ConnectionWatcher<Matrix>) {
        self.wave_storage = Some(wave_storage)
    }
}
