"""Tests of the units in `units.atomic_units`."""

import numpy as np
import pandas as pd
import pytest
from units.atomic_units import GHz


@pytest.mark.parametrize("values", [np.array([[1.0, 2.0], [3.0, 4.0]]), pd.Series([1.0, 2.0])])
def test_arrays_are_converted_to_floats(values):
    factor = 1.0 * GHz

    for converted, expected in [(values * GHz, values * factor), (values / GHz, values / factor)]:
        assert type(converted) is type(values)
        assert converted.dtype == np.float64
        np.testing.assert_allclose(converted, expected, rtol=1e-15)
