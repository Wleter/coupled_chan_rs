use std::sync::Arc;

use diol::prelude::*;
use hilbert_space::factor_mel;
use hilbert_space::factor_space::{
    Basis,
    FactorId,
    FactorSpace,
};
use hilbert_space::faer::Mat;
use spin_algebra::half_integer::{
    HalfI32,
    HalfU32,
};
use spin_algebra::ops::dot;
use spin_algebra::{
    Spin,
    get_spin_basis,
};

const SIZES: [u32; 4] = [2, 4, 8, 16];

fn main() -> eyre::Result<()> {
    for size in SIZES {
        let difference = (DynamicOperator::new(size).build() - ManualOperator::new(size).build()).norm_max();
        assert!(
            difference < 1e-12,
            "operators differ by {difference:e} for doubled spin {size}"
        );
    }

    let bench = Bench::new(Config::from_args()?);

    bench.register("dynamic operator", dynamic_operator, SIZES);
    bench.register("manual operator", manual_operator, SIZES);

    bench.run()?;
    Ok(())
}

pub fn dynamic_operator(bencher: Bencher, size: u32) {
    let dynamic = DynamicOperator::new(size);

    bencher.bench(|| {
        let mut operator = dynamic.build();

        black_box(&mut operator);
    });
}

pub fn manual_operator(bencher: Bencher, size: u32) {
    let manual = ManualOperator::new(size);

    bencher.bench(|| {
        let mut operator = manual.build();

        black_box(&mut operator);
    });
}

/// `S2 · S4` in the basis of four spins `s = size / 2` with zero total projection, built with
/// `hilbert_space` (a `factor_mel!` operator assembled in the selected basis).
struct DynamicOperator {
    basis: Basis<()>,
    s2: FactorId<Spin>,
    s4: FactorId<Spin>,
}

impl DynamicOperator {
    fn new(size: u32) -> Self {
        let spins = get_spin_basis(HalfU32::from_doubled(size));

        let mut space = FactorSpace::new();
        let s1 = space.push_factor(spins.clone());
        let s2 = space.push_factor(spins.clone());
        let s3 = space.push_factor(spins.clone());
        let s4 = space.push_factor(spins);

        let basis = Arc::new(space)
            .select_unblocked(|labels| (labels[s1].m + labels[s2].m + labels[s3].m + labels[s4].m).double_value() == 0);

        Self { basis, s2, s4 }
    }

    // Kept out of line so that the measured code does not depend on where it is called from.
    #[inline(never)]
    fn build(&self) -> Mat<f64> {
        factor_mel!([self.s2, self.s4], |[s2, s4]| dot(s2, s4)).assemble(&self.basis)
    }
}

/// The same operator as [`DynamicOperator`], built by hand with the states in the same order
/// (first spin varying fastest).
struct ManualOperator {
    states: Vec<[HalfI32; 4]>,
    s_squared: f64,
}

impl ManualOperator {
    fn new(size: u32) -> Self {
        let s = HalfU32::from_doubled(size);
        let m = get_spin_basis(s).iter().map(|x| x.m).collect::<Vec<HalfI32>>();

        let mut states = vec![];
        for &m4 in &m {
            for &m3 in &m {
                for &m2 in &m {
                    for &m1 in &m {
                        if (m1 + m2 + m3 + m4).double_value() == 0 {
                            states.push([m1, m2, m3, m4]);
                        }
                    }
                }
            }
        }

        Self {
            states,
            s_squared: s.value() * (s.value() + 1.),
        }
    }

    // Kept out of line so that the measured code does not depend on where it is called from.
    #[inline(never)]
    fn build(&self) -> Mat<f64> {
        let states = &self.states;
        // <m'|S_±|m> for m' = m ± 1
        let ladder = |m_bra: HalfI32, m_ket: HalfI32| (self.s_squared - m_bra.value() * m_ket.value()).sqrt();

        Mat::from_fn(states.len(), states.len(), |i, j| unsafe {
            let ms_bra = *states.get_unchecked(i);
            let ms_ket = *states.get_unchecked(j);

            if ms_bra[0] != ms_ket[0] || ms_bra[2] != ms_ket[2] {
                return 0.0;
            }

            let mut value = 0.0;

            if ms_bra[1] == ms_ket[1] && ms_bra[3] == ms_ket[3] {
                value += ms_bra[1].value() * ms_bra[3].value()
            }

            // S2+ S4- / 2
            if ms_bra[1].double_value() == ms_ket[1].double_value() + 2
                && ms_bra[3].double_value() + 2 == ms_ket[3].double_value()
            {
                value += 0.5 * ladder(ms_bra[1], ms_ket[1]) * ladder(ms_bra[3], ms_ket[3])
            }

            // S2- S4+ / 2
            if ms_bra[1].double_value() + 2 == ms_ket[1].double_value()
                && ms_bra[3].double_value() == ms_ket[3].double_value() + 2
            {
                value += 0.5 * ladder(ms_bra[1], ms_ket[1]) * ladder(ms_bra[3], ms_ket[3])
            }

            value
        })
    }
}
