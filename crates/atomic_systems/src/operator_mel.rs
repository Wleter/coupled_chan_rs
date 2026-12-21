use hilbert_space::operator::Braket;
use spin_algebra::half_integer::HalfI32;
use spin_algebra::ops::{
    clebsch_gordan_coef,
    red_reduced_harmonics_mel,
    red_spin_mel,
    tensor_product_separation,
    triangle_condition,
    wigner_eckart_factor,
};
use spin_algebra::{
    Spin,
    SpinLike,
    SpinMagLike,
    SpinPair,
    get_spin_basis_iter,
    spin,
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

/// Returns the spin `s_1 + s_2` with projection `m_1 + m_2`, which carries the projections of two
/// uncoupled spins through [`dot_product_separation`].
///
/// [`dot_product_separation`]: spin_algebra::ops::dot_product_separation
pub fn combined_projection(s_1: Braket<impl SpinLike>, s_2: Braket<impl SpinLike>) -> Braket<Spin> {
    Braket {
        bra: spin!(s_1.bra.s() + s_2.bra.s(), s_1.bra.m() + s_2.bra.m()),
        ket: spin!(s_1.ket.s() + s_2.ket.s(), s_1.ket.m() + s_2.ket.m()),
    }
}

/// Returns the element of the component `q` of `[s_1 ⊗ s_2]^(2)` between uncoupled spins.
pub fn rank_two_spin_product(s_1: Braket<impl SpinLike>, s_2: Braket<impl SpinLike>, q: HalfI32) -> f64 {
    tensor_product_separation(
        s_1,
        s_2,
        1,
        1,
        spin!(2, q),
        |q| wigner_eckart_factor(s_1, spin!(1, q)) * red_spin_mel(s_1.bra),
        |q| wigner_eckart_factor(s_2, spin!(1, q)) * red_spin_mel(s_2.bra),
    )
}

/// Returns `⟨l' m'|C^(k)_q|l m⟩`, the element of the component `q` of the reduced spherical
/// harmonic `C^(k)` between angular states.
pub fn harmonic_component(l: Braket<impl SpinLike>, k: u32, q: HalfI32) -> f64 {
    wigner_eckart_factor(l, spin!(k, q)) * red_reduced_harmonics_mel(l, k)
}
