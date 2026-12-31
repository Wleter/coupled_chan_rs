"""Wave functions of bound states between the distances they are saved at.

Distances are in bohr, squares of normalized wave functions in 1/bohr.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import make_interp_spline

#: Degree of the splines that reproduce the saved wave functions, `spline_degree` in the metadata of
#: the column `wave_function` in the files.
SPLINE_DEGREE = 5

#: Points of the Gauss-Legendre rule between neighbouring distances, exact for products of two splines.
_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(10)


class WaveFunction:
    """A radial wave function in all channels: the spline through the values `ψ_c(r)`, with the
    indices `[distance, channel]`, at increasing `distances`, and 0 outside them.

    A bound state in a row of `Dataset.data` is

        WaveFunction(row["distances"], row["wave_function"])

    Bound states are saved only at the distances that this spline needs. Joining the saved values with
    straight lines, as in a plot or with the trapezoid rule, is much less accurate.

    Raises `ValueError` if there are fewer than 2 distances or their number differs from that of the
    values.
    """

    def __init__(self, distances: ArrayLike, values: ArrayLike) -> None:
        self.distances: NDArray[np.float64] = np.asarray(distances, dtype=float)
        self.values: NDArray[np.float64] = np.asarray(values, dtype=float)
        if self.distances.ndim != 1 or self.values.ndim != 2 or len(self.distances) != len(self.values):
            raise ValueError(
                f"expected values [distance, channel], got shape {self.values.shape} for distances {self.distances.shape}"
            )
        if len(self.distances) < 2:
            raise ValueError("a wave function needs at least 2 distances")

        degree = min(SPLINE_DEGREE, len(self.distances) - 1)
        self._spline = make_interp_spline(self.distances, self.values, k=degree)

    def __call__(self, r: ArrayLike) -> NDArray[np.float64]:
        """Returns the values at the distances `r`, with the index of the channel last."""
        r = np.asarray(r, dtype=float)
        outside = (r < self.distances[0]) | (r > self.distances[-1])

        return np.where(outside[..., None], 0.0, self._spline(r))

    def integrals(
        self,
        other: WaveFunction | None = None,
        weight: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> NDArray[np.float64]:
        """Returns the matrix `∫ ψ_i(r) weight(r) φ_j(r) dr` over the channels `i` of this wave function
        and `j` of `other`, by default the same wave function.

        The states can be saved at different distances; the integrals are 0 if their ranges do not
        overlap. They are exact for the splines without `weight`, a function of an array of distances.
        A `weight` has to be smooth on the scale of the spacing of the distances.
        """
        other = self if other is None else other
        start = max(self.distances[0], other.distances[0])
        end = min(self.distances[-1], other.distances[-1])
        if start >= end:
            return np.zeros((self.values.shape[1], other.values.shape[1]))

        edges = np.union1d(self.distances, other.distances)
        edges = edges[(edges >= start) & (edges <= end)]
        half = np.diff(edges)[:, None] / 2
        r = (edges[:-1, None] + half + half * _POINTS).ravel()
        weights = (half * _WEIGHTS).ravel()
        if weight is not None:
            weights = weights * np.asarray(weight(r))

        return (self(r) * weights[:, None]).T @ other(r)

    def occupations(self) -> NDArray[np.float64]:
        """Returns the parts `∫ ψ_c(r)² dr` of the channels in the norm."""
        return np.diag(self.integrals()).copy()

    def matrix_element(
        self,
        other: WaveFunction,
        operator: ArrayLike,
        weight: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> float:
        """Returns `⟨ψ| O weight(r) |φ⟩ = Σ_ij O_ij ∫ ψ_i(r) weight(r) φ_j(r) dr` with the state `other` = φ,
        see `integrals`. The signs of wave functions are arbitrary, so that of the result is too.

        `operator` is the real matrix `O_ij` in the basis of the channels: the basis states of the
        problem, not the states of the separated particles. The `matrices` saved by the calculation
        `hamiltonian terms` with the same basis are in it. An operator with several dependences on `r`
        is a sum of matrix elements.

        Raises `ValueError` if the shape of `operator` is not given by the numbers of channels.
        """
        operator = np.asarray(operator)
        shape = (self.values.shape[1], other.values.shape[1])
        if operator.shape != shape:
            raise ValueError(f"expected an operator of shape {shape}, got {operator.shape}")

        return float(np.sum(operator * self.integrals(other, weight)))

    def expectation(
        self,
        operator: ArrayLike | None = None,
        weight: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> float:
        """Returns `⟨ψ| O weight(r) |ψ⟩`, see `matrix_element`, by default with the identity as
        `operator`, e.g. `expectation(weight=lambda r: r)` for the mean distance. The wave function has
        to be normalized, as the saved ones are."""
        operator = np.eye(self.values.shape[1]) if operator is None else operator

        return self.matrix_element(self, operator, weight)

    def overlap(
        self,
        other: WaveFunction,
        weight: Callable[[NDArray[np.float64]], ArrayLike] | None = None,
    ) -> float:
        """Returns `∫ Σ_c ψ_c(r) weight(r) φ_c(r) dr` with a state `other` in the same channels, see
        `integrals`. The signs of wave functions are arbitrary, so that of an overlap is too.

        Raises `ValueError` if the numbers of channels differ.
        """
        if self.values.shape[1] != other.values.shape[1]:
            raise ValueError(f"the states have {self.values.shape[1]} and {other.values.shape[1]} channels")

        return float(np.trace(self.integrals(other, weight)))
