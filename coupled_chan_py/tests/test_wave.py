import numpy as np
import pytest

from cc_analysis.wave import WaveFunction


def grid(n, start=0.0, end=np.pi):
    """`n` distances with spacings growing 5 times."""
    return start + (end - start) * (5 ** np.linspace(0, 1, n) - 1) / 4


def box_state(n, points):
    """The state `sqrt(2/π) sin(n r)` of a box of length π, divided between two channels as 0.36 : 0.64."""
    r = grid(points)
    psi = np.sqrt(2 / np.pi) * np.sin(n * r)

    return WaveFunction(r, np.stack([0.6 * psi, 0.8 * psi], axis=1))


def test_polynomials():
    # a spline of degree 5 reproduces r^5 - 1 and r^2, which integrate from 0 to 2 to closed forms
    r = grid(9, end=2)
    wave = WaveFunction(r, np.stack([r**5 - 1, r**2], axis=1))

    x = np.array([[0.0, 0.3], [1.1, 2.0]])
    np.testing.assert_allclose(wave(x), np.stack([x**5 - 1, x**2], axis=-1), atol=1e-13)
    mixed = 2**8 / 8 - 2**3 / 3
    expected = [[2**11 / 11 - 2**6 / 3 + 2, mixed], [mixed, 2**5 / 5]]
    np.testing.assert_allclose(wave.integrals(), expected, rtol=1e-13)
    np.testing.assert_allclose(wave.occupations(), np.diag(expected), rtol=1e-13)
    # weight r
    np.testing.assert_allclose(wave.integrals(weight=lambda r: r)[1, 1], 2**6 / 6, rtol=1e-13)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_few_distances(n):
    # n points determine r^(n - 1)
    r = grid(n, end=1)
    wave = WaveFunction(r, r[:, None] ** (n - 1))
    np.testing.assert_allclose(wave.occupations(), 1 / (2 * n - 1), rtol=1e-13)


def test_box_states():
    # saved at different distances, 15 per half wave or more: spline errors below 1e-7
    states = [box_state(n, points) for n, points in [(1, 60), (2, 75), (3, 90)]]
    overlaps = [[a.overlap(b) for b in states] for a in states]
    np.testing.assert_allclose(overlaps, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(states[2].occupations(), [0.36, 0.64], atol=1e-7)

    # <1| r |2> = -16 / (9 π)
    np.testing.assert_allclose(states[0].overlap(states[1], weight=lambda r: r), -16 / (9 * np.pi), atol=1e-7)

    r = np.linspace(0, np.pi, 1000)
    np.testing.assert_allclose(states[2](r)[:, 0], 0.6 * np.sqrt(2 / np.pi) * np.sin(3 * r), atol=1e-6)


def test_operators():
    a, b = box_state(1, 60), box_state(2, 75)
    operator = np.array([[1.0, 2.0], [-3.0, 5.0]])

    # the channels have the amplitudes c = (0.6, 0.8): c^T O c
    channels = 0.36 * 1 + 0.48 * (2 - 3) + 0.64 * 5
    np.testing.assert_allclose(a.expectation(operator), channels, atol=1e-6)
    # <1| r |1> = π / 2, <1| r |2> = -16 / (9 π)
    np.testing.assert_allclose(a.expectation(weight=lambda r: r), np.pi / 2, atol=1e-6)
    element = a.matrix_element(b, operator, weight=lambda r: r)
    np.testing.assert_allclose(element, -16 / (9 * np.pi) * channels, atol=1e-6)

    # rows of the operator belong to the first state: one channel with two
    single = WaveFunction(a.distances, a.values[:, :1] / 0.6)
    np.testing.assert_allclose(single.matrix_element(a, [[2.0, 3.0]]), 2 * 0.6 + 3 * 0.8, atol=1e-6)
    with pytest.raises(ValueError, match=r"shape \(1, 2\), got \(2, 1\)"):
        single.matrix_element(a, [[2.0], [3.0]])


def test_different_ranges():
    # the constants 1 and 2 share the range from 1 to 3
    a = WaveFunction(grid(7, 0, 3), np.ones((7, 1)))
    b = WaveFunction(grid(8, 1, 5), np.full((8, 1), 2.0))
    np.testing.assert_allclose([a.overlap(b), b.overlap(a)], 4, rtol=1e-13)
    np.testing.assert_allclose(a([-0.1, 0.0, 3.0, 3.1])[:, 0], [0, 1, 1, 0], atol=1e-13)
    np.testing.assert_allclose(a(3.1), [0])

    # ranges that only touch, and separate ones
    for start in (3, 4):
        c = WaveFunction([start, start + 1], [[1, 1], [1, 1]])
        np.testing.assert_array_equal(a.integrals(c), [[0, 0]])
        np.testing.assert_array_equal(c.integrals(a), [[0], [0]])
    assert a.overlap(WaveFunction([4, 5], [[1], [1]])) == 0


def test_invalid():
    with pytest.raises(ValueError, match="at least 2"):
        WaveFunction([1.0], [[1.0]])
    with pytest.raises(ValueError, match="expected values"):
        WaveFunction([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="expected values"):
        WaveFunction([1.0, 2.0], [[1.0], [2.0], [3.0]])
    with pytest.raises(ValueError, match="1 and 2 channels"):
        WaveFunction([1, 2], [[1], [1]]).overlap(WaveFunction([1, 2], [[1, 1], [1, 1]]))
