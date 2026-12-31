import math

import numpy as np
import pytest
from test_rates import MASS, PROJECTION, dataset, named, s_matrix

from cc_analysis.differential import _harmonics, differential_cross_sections
from cc_analysis.rates import cross_sections, sum_over

K = 0.1
NODES, WEIGHTS = np.polynomial.legendre.leggauss(40)
ANGLES = np.arccos(NODES)


def signed(s, label, degeneracy, **kwargs):
    """S matrix as `named`, with consistent signs."""
    s = named(s, label, degeneracy, **kwargs)
    object.__setattr__(s, "signs_given", True)

    return s


def integral(table, process):
    """The integral over the solid angle for results at `ANGLES`."""
    return 2 * math.pi * np.sum(WEIGHTS * table[f"dsigma_{process}"].to_numpy())


def random_elements(size, seed=1):
    random = np.random.default_rng(seed)

    return random.uniform(-1, 1, (size, size)) + 1j * random.uniform(-1, 1, (size, size))


def test_harmonics():
    cos, phi = np.array([0.3, -0.8, 1.0]), np.array([0.4, 2.5, 0.0])
    sin = np.sqrt(1 - cos**2)
    y = _harmonics(12, cos, phi)

    # closed forms with the Condon-Shortley phase
    np.testing.assert_allclose(y[:, 1], math.sqrt(3 / (8 * math.pi)) * sin * np.exp(-1j * phi), atol=1e-15)
    np.testing.assert_allclose(y[:, 2], math.sqrt(3 / (4 * math.pi)) * cos, rtol=1e-14)
    np.testing.assert_allclose(y[:, 3], -math.sqrt(3 / (8 * math.pi)) * sin * np.exp(1j * phi), atol=1e-15)
    np.testing.assert_allclose(y[:, 6], math.sqrt(5 / (16 * math.pi)) * (3 * cos**2 - 1), rtol=1e-14)

    # addition theorem between the first two directions
    cos_between = cos[0] * cos[1] + sin[0] * sin[1] * math.cos(phi[0] - phi[1])
    for l in range(13):
        waves = slice(l**2, (l + 1) ** 2)
        legendre = np.polynomial.legendre.Legendre.basis(l)(cos_between)
        assert y[0, waves] @ y[1, waves].conj() == pytest.approx((2 * l + 1) / (4 * math.pi) * legendre, abs=1e-13)


def test_central_potential():
    # f = 1/2ik Σ (2l + 1) (exp(2iδ_l) - 1) P_l(cos θ), partial waves as separate points
    phases = [1.1, 0.7, -0.4, 0.05]
    rows = [(1.0, l, signed([[np.exp(2j * phase)]], [(l, 0, 0.5)], [2 * l + 1])) for l, phase in enumerate(phases)]
    theta = np.linspace(0, math.pi, 7)

    f = sum(
        (2 * l + 1) * (np.exp(2j * phase) - 1) * np.polynomial.legendre.Legendre.basis(l)(np.cos(theta))
        for l, phase in enumerate(phases)
    ) / (2j * K)
    for incident in (None, 1.2):
        table = differential_cross_sections(dataset(rows), theta, PROJECTION, incident=incident)
        assert [*table.columns] == [
            "magnetic_field", "entrance_state", "entrance_threshold", "collision_energy", "theta", "dsigma_elastic", "dsigma_inelastic",
        ]  # fmt: skip
        np.testing.assert_allclose(table["theta"], theta)
        np.testing.assert_allclose(table["dsigma_elastic"], np.abs(f) ** 2, rtol=1e-12)
        assert np.all(table["dsigma_inelastic"] == 0)

    # optical theorem: the forward amplitude gives the integral cross section
    total = integral(differential_cross_sections(dataset(rows), ANGLES, PROJECTION), "elastic")
    assert total == pytest.approx(4 * math.pi / K * f[0].imag, rel=1e-12)


def test_identical_bosons():
    # even partial waves only: |f(θ) + f(π - θ)|² / 2 of distinguishable particles with all waves
    phases = [1.1, 0.7, -0.4]
    elements = [signed([[np.exp(2j * phase)]], [(l, 0, 0.5)], [2 * l + 1], exchange_factor=2) for l, phase in enumerate(phases)]
    table = differential_cross_sections(dataset([(1.0, l, elements[l]) for l in (0, 2)]), [0.6], PROJECTION)

    f = [
        sum(
            (2 * l + 1) * (np.exp(2j * phase) - 1) * np.polynomial.legendre.Legendre.basis(l)(cos)
            for l, phase in enumerate(phases)
        ) / (2j * K)
        for cos in (math.cos(0.6), -math.cos(0.6))
    ]  # fmt: skip
    assert table["dsigma_elastic"][0] == pytest.approx(abs(f[0] + f[1]) ** 2 / 2, rel=1e-12)

    distinguishable = differential_cross_sections(dataset([(1.0, l, elements[l]) for l in (0, 2)]), [0.6], PROJECTION, g=1)
    assert distinguishable["dsigma_elastic"][0] == pytest.approx(table["dsigma_elastic"][0] / 2)


def spherical_bessel(l, x):
    # Poisson integral j_l(x) = (-i)^l / 2 ∫ exp(ixu) P_l(u) du
    u, w = np.polynomial.legendre.leggauss(60)

    return ((-1j) ** l / 2 * np.exp(1j * np.outer(x, u)) @ (w * np.polynomial.legendre.Legendre.basis(l)(u))).real


def test_born_approximation():
    """The potential `V = exp(-r²) (1 + i r Y_10 + r² Y_20)` in the first Born approximation, whose
    amplitude is a Fourier transform, with the momentum transfer `q`,

        f = -μ/2π ∫ exp(-iqr) V = -μ/2π π^(3/2) exp(-q²/4) (1 + q/2 Y_10(q) - (q/2)² Y_20(q)).

    It couples `l` with `l ± 1` and `l ± 2`, so it checks the phases between them. The odd term is
    imaginary to interfere with the others, otherwise the sign of the phase of `l ± 1` cancels."""
    k, l_max = 1.0, 9
    waves = [(l, m) for l in range(l_max + 1) for m in range(-l, l + 1)]

    r, w = np.polynomial.legendre.leggauss(80)
    r, w = 4 * (r + 1), 4 * w
    bessel = np.array([spherical_bessel(l, k * r) for l in range(l_max + 1)])
    y = _harmonics(l_max, NODES, np.zeros(len(NODES))).real
    potential = np.zeros((len(waves), len(waves)), dtype=complex)
    for power, angles in enumerate([np.ones(len(NODES)), 1j * y[:, 2], y[:, 6]]):
        radial = np.einsum("ir,jr,r->ij", bessel, bessel, w * r ** (2 + power) * np.exp(-(r**2)))
        angular = 2 * math.pi * np.einsum("xi,xj,x->ij", y, y, WEIGHTS * angles)
        waves_l = [l for l, _ in waves]
        potential += radial[np.ix_(waves_l, waves_l)] * angular

    # K = -2μk ∫ j_l' V j_l r² dr, S = 1 + 2iK, a point for each projection
    rows = []
    for projection in range(-l_max, l_max + 1):
        selected = [i for i, (_, m) in enumerate(waves) if m == projection]
        k_matrix = -2 * MASS * k * potential[np.ix_(selected, selected)]
        s = signed(np.eye(len(selected)) + 2j * k_matrix, [(*waves[i], 0.5) for i in selected], [1] * len(selected))
        object.__setattr__(s, "momentum", np.full(len(selected), k))
        rows.append((1.0, projection, s))

    theta = np.linspace(0, math.pi, 9)
    q = 2 * k * np.sin(theta / 2)
    fourier = MASS / (2 * math.pi) * math.pi**1.5 * np.exp(-(q**2) / 4)
    scale = np.max(fourier**2)

    # over the directions of q the harmonics are orthogonal, with the average 1/4π of their squares
    averaged = differential_cross_sections(dataset(rows), theta, PROJECTION)
    expected = fourier**2 * (1 + ((q / 2) ** 2 + (q / 2) ** 4) / (4 * math.pi))
    np.testing.assert_allclose(averaged["dsigma_elastic"], expected, rtol=0, atol=1e-9 * scale)

    # for the initial direction along the axis q has the angle π/2 + θ/2 to it
    axial = differential_cross_sections(dataset(rows), theta, PROJECTION, incident=0.0)
    cos = -np.sin(theta / 2)
    y_10, y_20 = math.sqrt(3 / (4 * math.pi)) * cos, math.sqrt(5 / (16 * math.pi)) * (3 * cos**2 - 1)
    expected = (fourier * (1 + q / 2 * y_10 - (q / 2) ** 2 * y_20)) ** 2
    np.testing.assert_allclose(axial["dsigma_elastic"], expected, rtol=0, atol=1e-9 * scale)


def test_integral():
    # all projections with couplings that do not conserve anything, divided over two final states
    label = [(l, m, m_a) for m_a in (0.5, -0.5) for l in range(4) for m in range(-l, l + 1)]
    data = dataset([(1.0, 0, signed(random_elements(len(label)), label, [1] * len(label), exchange_factor=2))])
    expected = cross_sections(data)

    table = differential_cross_sections(data, ANGLES)
    for process in ("elastic", "inelastic"):
        assert integral(table, process) == pytest.approx(expected[f"sigma_{process}"][0], rel=1e-12)

    # the average over initial directions is that of beams at all angles to the axis
    beams = [differential_cross_sections(data, [0.7], incident=beta)["dsigma_inelastic"][0] for beta in ANGLES]
    averaged = differential_cross_sections(data, [0.7])["dsigma_inelastic"][0]
    assert np.sum(WEIGHTS / 2 * beams) == pytest.approx(averaged, rel=1e-12)


def test_points():
    # two fields, at the second one a partial wave is missing
    waves = [signed([[0.5j]], [(l, 0, 0.5)], [2 * l + 1]) for l in range(2)]
    data = dataset([(2.0, 0, waves[0]), (1.0, 1, waves[1]), (1.0, 0, waves[0])])
    with pytest.warns(UserWarning, match="1 points do not have results for all 2 values"):
        table = differential_cross_sections(data, ANGLES, PROJECTION)
    with pytest.warns(UserWarning, match="their sums are NaN"):
        expected = sum_over(cross_sections(data), PROJECTION)

    first = table[table["magnetic_field"] == 1.0]
    assert len(table) == 2 * len(ANGLES) and len(first) == len(ANGLES)
    assert integral(first, "elastic") == pytest.approx(expected["sigma_elastic"][0], rel=1e-12)
    assert table[table["magnetic_field"] == 2.0]["dsigma_elastic"].isna().all()


def test_errors():
    def calculate(*s, **kwargs):
        differential_cross_sections(dataset([(1.0, i, x) for i, x in enumerate(s)]), [0.0], PROJECTION, **kwargs)

    with pytest.raises(ValueError, match="no names"):
        calculate(s_matrix([[0.5]]), g=1)
    with pytest.raises(ValueError, match="signs of the channels are arbitrary"):
        calculate(named([[0.5]], [(0, 0, 0.5)], [1]))
    s = signed([[0.5]], [(1, 0, 0.5)], [3])
    with pytest.raises(ValueError, match="given twice"):
        calculate(s, s)
    with pytest.raises(ValueError, match="neither all projections"):
        calculate(s, signed([[0.5]], [(1, 1, 0.5)], [1]))
    with pytest.raises(ValueError, match="different entrance states"):
        calculate(s, signed([[0.5]], [(0, 0, -0.5)], [1]))
