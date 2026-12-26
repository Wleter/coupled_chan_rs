//! Operators in the eigenstates of one factor, in a basis with other factors: assembled in a space
//! with the factor replaced by its eigenstates (`FactorSpace::replaced`).

use std::sync::Arc;

use diol::prelude::*;
use hilbert_space::factor_operator::FactorOperator;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
};
use hilbert_space::faer::Mat;
use hilbert_space::{
    factor_diag_mel,
    factor_mel,
};
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::ops::dot;
use spin_algebra::{
    Spin,
    get_spin_basis,
};

/// Largest `n`; the largest `l` is the same.
const SIZES: [u32; 3] = [2, 4, 6];

fn main() -> eyre::Result<()> {
    let bench = Bench::new(Config::from_args()?);

    bench.register("non-separable", non_separable, SIZES);
    bench.register("separable", separable, SIZES);

    bench.run()?;
    Ok(())
}

fn non_separable(bencher: Bencher, size: u32) {
    let rotor = DressedRotor::new(size);

    bencher.bench(|| black_box(rotor.assemble(&rotor.non_separable())));
}

fn separable(bencher: Bencher, size: u32) {
    let rotor = DressedRotor::new(size);

    bencher.bench(|| black_box(rotor.assemble(&rotor.separable())));
}

/// A rotor `n` in its eigenstates in an electric field, with the angular momentum `l` and a spin
/// `s = 1/2`, in the states with the total projection `1/2`.
struct DressedRotor {
    n: FactorId<Spin>,
    l: FactorId<Spin>,
    basis: Basis<()>,
}

impl DressedRotor {
    fn new(max: u32) -> Self {
        let angular: Vec<Spin> = (0..=max).flat_map(|n| get_spin_basis(HalfU32::from(n))).collect();
        let mut space = FactorSpace::new();
        let n = space.push_factor(angular.clone());
        let l = space.push_factor(angular);
        let s = space.push_factor(get_spin_basis(HalfU32::from_doubled(1)));

        let field = factor_mel!([n], |[n]| {
            let value = n.ket.s.value();
            if n.bra == n.ket {
                value * (value + 1.0)
            } else if n.bra.m == n.ket.m && n.bra.s.double_value().abs_diff(n.ket.s.double_value()) == 2 {
                -1.0
            } else {
                0.0
            }
        });
        let rotor = Arc::new(space.subspace([n.erase()]));
        let states = rotor.select(|_| true, |x| x[n].m).eigenstates(&field).basis;
        let labels: Vec<(HalfI32, usize)> = (states.blocks().iter())
            .flat_map(|block| (0..block.len()).map(|i| (*block.key(), i)))
            .collect();

        let (space, d) = space.replaced(&states, labels);
        let basis = Arc::new(space).select_unblocked(|x| (x[d].0 + x[l].m + x[s].m).double_value() == 1);

        Self { n, l, basis }
    }

    /// `n · l` as one part on both factors.
    fn non_separable(&self) -> FactorOperator {
        factor_mel!([self.n, self.l], |[n, l]| dot(n, l))
    }

    /// `n_z l_z` as a product of parts on one factor.
    fn separable(&self) -> FactorOperator {
        factor_diag_mel!([self.n], |[n]| n.m.value()).tensor(&factor_diag_mel!([self.l], |[l]| l.m.value()))
    }

    // Kept out of line so that the measured code does not depend on where it is called from.
    #[inline(never)]
    fn assemble(&self, operator: &FactorOperator) -> Mat<f64> {
        operator.assemble(&self.basis)
    }
}
