use hilbert_space::operator::Braket;
use spin_algebra::ops::{
    clebsch_gordan_coef,
    triangle_condition,
};
use spin_algebra::{
    SpinLike,
    SpinMagLike,
    SpinPair,
    get_spin_basis_iter,
};

pub fn dot_coupled(f: SpinPair<impl SpinMagLike, impl SpinMagLike>) -> f64 {
    (f.spin.squared() - f.pair.0.squared() - f.pair.1.squared()) / 2.
}

pub fn spin_sum_projection_uncoupled(
    s1: Braket<impl SpinLike>,
    s2: Braket<impl SpinLike>,
    s_tot_projected: impl SpinMagLike,
) -> f64 {
    let spins = get_spin_basis_iter(s_tot_projected.s());

    if s1.bra.m() + s2.bra.m() != s1.ket.m() + s2.ket.m()
        || !triangle_condition(s1.bra, s2.bra, s_tot_projected)
        || !triangle_condition(s1.ket, s2.ket, s_tot_projected)
    {
        return 0.;
    }

    spins
        .map(|s| clebsch_gordan_coef(s1.bra, s2.bra, s) * clebsch_gordan_coef(s1.ket, s2.ket, s))
        .sum()
}
