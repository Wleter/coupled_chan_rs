"""Tests of the units in `units.atomic_units`."""

import numpy as np
import pandas as pd
import pytest

from units.atomic_units import INPUT_UNITS, GHz, Hartree, bohr
from units.quantity import CODATA_2022


@pytest.mark.parametrize("values", [np.array([[1.0, 2.0], [3.0, 4.0]]), pd.Series([1.0, 2.0])])
def test_arrays_are_converted_to_floats(values):
    factor = 1.0 * GHz

    for converted, expected in [(values * GHz, values * factor), (values / GHz, values / factor)]:
        assert type(converted) is type(values)
        assert converted.dtype == np.float64
        np.testing.assert_allclose(converted, expected, rtol=1e-15)


@pytest.mark.parametrize(
    ("name", "in_atomic_units"),
    [("au", 1), ("Kelvin", 3.166811563e-6), ("Gauss", 4.254382157e-10), ("kV/cm", 1.944690381e-7), ("D", 0.3934302695)],
)
def test_input_units(name, in_atomic_units):
    assert 1 / INPUT_UNITS[name] == pytest.approx(in_atomic_units, rel=1e-8)


def test_planck_constant_is_exact():
    """`h` is exact in SI, so `hbar` must not be rounded to the digits given by CODATA."""
    assert 2 * np.pi * CODATA_2022.reduced_planck == pytest.approx(6.626_070_15e-34, rel=1e-15, abs=0)


def test_atomic_units():
    assert 0.1 * Hartree == pytest.approx(0.1, rel=1e-15)
    assert 0.1 * bohr == pytest.approx(0.1, rel=1e-15)
