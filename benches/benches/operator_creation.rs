use diol::prelude::*;
use hilbert_space::faer::Mat;
use hilbert_space::operator::Operator;
use hilbert_space::operator_mel;
use hilbert_space::space::{
    BasisElements,
    BasisId,
    SpaceBasis,
    SubspaceBasisOf,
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

const SIZES: [u32; 4] = [2, 4, 8, 16];

fn main() -> eyre::Result<()> {
    for size in SIZES {
        let difference = (DynamicOperator::new(size).build().0 - ManualOperator::new(size).build()).norm_max();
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
/// `hilbert_space`.
struct DynamicOperator {
    basis: BasisElements,
    s2_id: BasisId<Spin>,
    s4_id: BasisId<Spin>,
}

impl DynamicOperator {
    fn new(size: u32) -> Self {
        let spins = get_spin_basis(HalfU32::from_doubled(size));

        let mut basis = SpaceBasis::default();
        let s1_id = basis.push_subspace(SubspaceBasisOf::new(spins.clone()));
        let s2_id = basis.push_subspace(SubspaceBasisOf::new(spins.clone()));
        let s3_id = basis.push_subspace(SubspaceBasisOf::new(spins.clone()));
        let s4_id = basis.push_subspace(SubspaceBasisOf::new(spins.clone()));

        let basis = basis.get_filtered_basis(|elements| {
            let s1 = elements[s1_id];
            let s2 = elements[s2_id];
            let s3 = elements[s3_id];
            let s4 = elements[s4_id];

            (s1.m + s2.m + s3.m + s4.m).double_value() == 0
        });

        Self { basis, s2_id, s4_id }
    }

    // Kept out of line so that the measured code does not depend on where it is called from.
    #[inline(never)]
    fn build(&self) -> Operator<Mat<f64>> {
        let (s2_id, s4_id) = (self.s2_id, self.s4_id);

        operator_mel!(&self.basis, [s2_id, s4_id], |[s2, s4]| dot(s2, s4))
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
