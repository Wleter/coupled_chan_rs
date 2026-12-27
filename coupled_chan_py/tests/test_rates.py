import math
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cc_analysis.dataset import SMatrix
from cc_analysis.rates import cross_sections, sum_over, thermal_average

MASS = 2.0
PROJECTION = "input.basis_recipe.projection"


def s_matrix(s, s_0=None, state=(0,), entrance=0, threshold=0.0, k=0.1):
    size = len(state)
    s_0 = None if s_0 is None else np.array(s_0)

    return SMatrix(np.array(s), s_0, np.array(state), np.arange(size), np.full(size, threshold), np.full(size, k), entrance)


def named(s, label, degeneracy, exchange_factor=1, entrance=0):
    """S matrix with the numbers `l`, `m_l`, `m_a` of each channel in `label`, thresholds are equal."""
    label = np.array(label, dtype=float)
    states, state = np.unique(label[:, 2], return_inverse=True)
    levels = np.stack([state, np.zeros_like(state)], axis=1)
    names = {"fields": ["l", "m_l", "m_a"], "label": label, "levels": levels, "exchange_factor": exchange_factor}

    l = label[:, 0].astype(int)

    return replace(s_matrix(s, state=state, entrance=entrance), l=l, degeneracy=np.array(degeneracy), **names)


def dataset(rows):
    """Table of a scattering dataset with the given fields, projections and S matrices."""
    data = pd.DataFrame(rows, columns=["magnetic_field", PROJECTION, "s_matrix"])
    error = ["failed" if s is None else None for s in data["s_matrix"]]

    return data.assign(total_energy=1.0, reduced_mass=MASS, flux_defect=0.0, scattering_length=0j, error=error)


def test_hard_sphere():
    # s wave at low energy: σ = 4π a², 8π a² for identical bosons
    a, k = 5.0, 1e-4
    data = dataset([(1.0, 0, s_matrix([[np.exp(-2j * k * a)]], k=k))])

    for g, expected in [(1.0, 4 * math.pi * a**2), (2.0, 8 * math.pi * a**2)]:
        row = cross_sections(data, g).iloc[0]
        assert row["sigma_elastic"] == pytest.approx(expected, rel=1e-6)  # corrections (ka)²/3
        assert row["rate_elastic"] == pytest.approx(expected * k / MASS, rel=1e-6)
        assert row["collision_energy"] == pytest.approx(k**2 / (2 * MASS), rel=1e-14)
        assert row["sigma_inelastic"] == row["sigma_reactive"] == 0


def test_processes():
    s = s_matrix([[0.1, 0.2], [0.3, 0.4]], [[0.5, 0.6]], state=(0, 1), entrance=1)
    rates = cross_sections(dataset([(1.0, 0, s)]), g=1)
    assert list(rates.columns[:4]) == ["magnetic_field", PROJECTION, "entrance_state", "entrance_threshold"]

    for process, probability in [("elastic", 0.6**2), ("inelastic", 0.2**2), ("reactive", 0.6**2)]:
        assert rates[f"sigma_{process}"][0] == pytest.approx(math.pi / 0.1**2 * probability)
        assert rates[f"rate_{process}"][0] == pytest.approx(math.pi / (0.1 * MASS) * probability)


def test_m_degeneracy():
    # l = 0, 1 of the entrance state and l = 2 of another one, the weights are of the entrance channels
    s = s_matrix([[0.1, 0.2, 0.0], [0.3, 0.4, 0.0], [0.5, 0.6, 0.0]], [[0.7, 0.8, 0.0]], state=(0, 0, 1))
    data = dataset([(1.0, 0, s)])

    for args, w in [({}, 1), ({"m_degeneracy": True}, 3)]:
        rates = cross_sections(data, g=1, **args)
        for process, probability in [
            ("elastic", 0.9**2 + 0.3**2 + w * (0.2**2 + 0.6**2)),
            ("inelastic", 0.5**2 + w * 0.6**2),
            ("reactive", 0.7**2 + w * 0.8**2),
        ]:
            assert rates[f"sigma_{process}"][0] == pytest.approx(math.pi / 0.1**2 * probability)
            assert rates[f"rate_{process}"][0] == pytest.approx(math.pi / (0.1 * MASS) * probability)


def test_named_channels():
    # (l, m_l) = (0, 0), (2, 0), (2, 1) of the entrance state m_a = 1/2 and (2, 1) of m_a = -1/2
    label = [(0, 0, 0.5), (2, 0, 0.5), (2, 1, 0.5), (2, 1, -0.5)]
    s = np.array([[0.1, 0.2, 0.0, 0.0], [0.3, 0.4, 0.0, 0.0], [0.5, 0.6, 1.0, 0.0], [0.7, 0.8, 0.0, 1.0]])
    data = dataset([(1.0, 0, named(s, label, degeneracy=[1, 5, 1, 1], exchange_factor=2))])

    rates = cross_sections(data)
    assert rates["entrance_state"][0] == "m_a = 0.5"
    # a change of l or m_l is elastic, of m_a inelastic also at an equal threshold
    elastic = 0.9**2 + 0.3**2 + 0.5**2 + 5 * (0.2**2 + 0.6**2 + 0.6**2)
    inelastic = 0.7**2 + 5 * 0.8**2
    assert rates["sigma_elastic"][0] == pytest.approx(2 * math.pi / 0.1**2 * elastic)
    assert rates["sigma_inelastic"][0] == pytest.approx(2 * math.pi / 0.1**2 * inelastic)

    np.testing.assert_allclose(cross_sections(data, g=1)["sigma_elastic"], rates["sigma_elastic"] / 2)
    # the saved degeneracy is overridden by 1 or 2l + 1
    for m_degeneracy, w in [(False, 1), (True, 5)]:
        inelastic = 0.7**2 + w * 0.8**2
        rates = cross_sections(data, m_degeneracy=m_degeneracy)
        assert rates["sigma_inelastic"][0] == pytest.approx(2 * math.pi / 0.1**2 * inelastic)


def test_missing_exchange_factor():
    with pytest.raises(ValueError, match="give g"):
        cross_sections(dataset([(1.0, 0, s_matrix([[0.5]]))]))


def test_sum_over_projections():
    # 0.1 + 0.2 and 0.3 are the same field
    fields = [(0.3, 0, 0.5), (2.0, 0, 0.6), (0.1 + 0.2, 1, 0.7), (2.0, 1, 0.8)]
    rates = cross_sections(dataset([(field, m, s_matrix([[s]])) for field, m, s in fields]), g=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        total = sum_over(rates, PROJECTION)

    assert PROJECTION not in total
    np.testing.assert_allclose(total["magnetic_field"], [0.3, 2.0])
    np.testing.assert_allclose(total["sigma_elastic"], math.pi / 0.1**2 * np.array([0.5**2 + 0.3**2, 0.4**2 + 0.2**2]))
    np.testing.assert_allclose(total["rate_elastic"], total["sigma_elastic"] * 0.1 / MASS)
    np.testing.assert_allclose(total["collision_energy"], 0.1**2 / (2 * MASS))


def test_sum_with_missing_terms():
    # the projection 1 failed at the field 2 and was not calculated at 3
    s = s_matrix([[0.5]])
    rates = cross_sections(dataset([(1.0, 0, s), (1.0, 1, s), (2.0, 0, s), (2.0, 1, None), (3.0, 0, s)]), g=1)
    with pytest.warns(UserWarning, match="2 points do not have results for all 2 values"):
        total = sum_over(rates, PROJECTION)

    assert list(total["rate_elastic"].isna()) == [False, True, True]
    assert total["collision_energy"].notna().all()


def test_sum_of_different_states():
    data = dataset([(1.0, 0, s_matrix([[0.5]])), (1.0, 1, s_matrix([[0.5]], threshold=1e-3))])
    rates = cross_sections(data, g=1)
    with pytest.raises(ValueError, match="different entrance states"):
        sum_over(rates, PROJECTION)

    with pytest.raises(ValueError, match="not parameters"):
        sum_over(rates, "projection")


def test_sum_of_named_states():
    def total(m_a):
        rows = [(1.0, m, named([[0.5]], [(0, 0, x)], [1])) for m, x in enumerate(m_a)]
        return sum_over(cross_sections(dataset([*rows, (2.0, 0, None)])), PROJECTION)

    with pytest.warns(UserWarning, match="1 points"):
        rates = total([0.5, 0.5])
    assert rates["entrance_state"][0] == "m_a = 0.5"
    assert rates["sigma_elastic"][0] == pytest.approx(math.pi / 0.1**2 * 2 * 0.5**2)
    assert rates["entrance_state"].isna()[1]

    # the thresholds are equal
    with pytest.raises(ValueError, match="different entrance states"):
        total([0.5, -0.5])


@pytest.mark.parametrize("size", [1, 2, 7, 300])
def test_constant_rate(size):
    energy = np.geomspace(1e-9, 1e-3, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        average = thermal_average(energy, np.full(size, 3.0), [1e-12, 1e-6, 1e-4, 1.0])
    np.testing.assert_allclose(average, 3.0, rtol=1e-13)


def test_power_laws():
    # <E^p> = Γ(p + 3/2) / Γ(3/2) (k_B T)^p, energies not sorted
    kt = np.array([1e-6, 3e-6])
    energy = np.geomspace(1e-10, 1e-4, 2000)[::-1]

    # the interpolation is exact for p = 1/2, its error for the others is ~ the squared step of the grid
    for p, tolerance in [(0.5, 1e-8), (1.0, 6e-6), (2.0, 4e-5)]:
        expected = math.gamma(p + 1.5) / math.gamma(1.5) * kt**p
        np.testing.assert_allclose(thermal_average(energy, energy**p, kt), expected, rtol=tolerance)


def test_temperature_outside_of_energies():
    energy = np.geomspace(1e-3, 20, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert thermal_average(energy, np.ones(50), 1.0).shape == ()

    # below E = k_B T is erf(1) - 2/√(π) / e = 42.8% of the distribution
    with pytest.warns(UserWarning, match="42.8%"):
        thermal_average([1.0, 50.0], [1.0, 1.0], 1.0)
    with pytest.warns(UserWarning, match="57.2%"):
        thermal_average([0.0, 1.0], [1.0, 1.0], 1.0)


def test_wrong_energies():
    with pytest.raises(ValueError, match="repeated"):
        thermal_average([1.0, 1.0], [1.0, 2.0], 1.0)
    with pytest.raises(ValueError, match="equal length"):
        thermal_average([1.0, 2.0], [1.0], 1.0)
    with pytest.raises(ValueError, match="negative"):
        thermal_average([-1.0, 2.0], [1.0, 1.0], 1.0)
