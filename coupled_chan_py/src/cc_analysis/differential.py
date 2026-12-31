"""Differential cross sections of scattering datasets.

All numbers are in atomic units, the cross sections in bohr² per steradian and the angles in radians.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from cc_analysis.dataset import _RELATIVE_FIELDS, SMatrix
from cc_analysis.rates import _ENTRANCE, _points_over, cross_sections

_PROCESSES = ("elastic", "inelastic")


def differential_cross_sections(
    data: pd.DataFrame,
    theta: ArrayLike,
    names: str | list[str] | None = None,
    g: float | None = None,
    incident: float | None = None,
) -> pd.DataFrame:
    """Returns the cross sections per solid angle at the scattering angles `theta`, from the table
    `Dataset.data` of a scattering dataset.

    `theta` is the angle between the relative momentum before and after the collision. The table has a
    row for each point and angle, with the parameters of `data`, the columns of the entrance channel as
    in `cross_sections`, `theta` and `dsigma_<process> = g Σ |f|²`, summed over the final states of the
    process, `elastic` or `inelastic`. The amplitude into each final state is

        f = 2π/ik Σ i^(l - l') Y_l'm'(final direction) (S - 1)_l'm',lm Y*_lm(initial direction)

    over the partial waves `l m` of the entrance state and `l' m'` of the final one.

    `names` are the parameters of `data` over which the partial waves are divided, e.g. `"l"` or
    `"input.basis_recipe.projection"`. In contrast to integral cross sections, these cannot be added
    afterwards, because partial waves interfere. The sum has to be complete: a missing `l` or total
    projection of the entrance state is not noticed if no point of `data` has it.

    `incident` is the angle between the initial direction and the quantization axis, e.g. of a beam and
    the magnetic field. The result is then averaged over the rotations about the axis and about the
    initial direction. By default it is averaged over all initial directions, as in a gas, and its
    integral over the solid angle `2π sin(θ) dθ`, `θ` from 0 to π, is the cross section from
    `cross_sections`, for identical particles too: particles found in opposite directions are not
    counted twice. If every channel stands for its `2l + 1` projections, the result does not depend on
    the initial direction.

    `g` is that of `cross_sections`, by default the saved one.

    Points without results for all values of `names` are NaN, with a warning. Raises `ValueError` if
    the channels do not have names with consistent signs or a projection `m_l`, if a partial wave is
    given twice, or if the rows of one point have different entrance states.
    """
    if names is None:
        names = []
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    rates = cross_sections(data, g)
    others, points = _points_over(rates, names)

    s_matrices = list(data["s_matrix"])
    amplitudes = {
        i: _amplitudes([s_matrices[x] for x in positions], g)
        for i, (positions, complete) in enumerate(points)
        if complete
    }

    # an isotropic amplitude needs one initial direction, the others an average
    results = {process: np.full((len(points), len(theta)), np.nan) for process in _PROCESSES}
    for isotropic in (True, False):
        selected = [i for i, x in amplitudes.items() if x.isotropic == isotropic]
        squares = _averaged_squares([amplitudes[i] for i in selected], theta, 0.0 if isotropic else incident)
        for process in _PROCESSES:
            results[process][selected] = squares[process]

    tables = []
    for i, (positions, _) in enumerate(points):
        point = rates.iloc[positions]
        states = point["entrance_state"].dropna()
        row = {x: point[x].iloc[0] for x in others}
        row |= {"entrance_state": states.iloc[0] if len(states) else None}
        row |= {x: point[x].max() for x in _ENTRANCE if x != "entrance_state"}  # skips failed rows
        columns = {f"dsigma_{process}": results[process][i] for process in _PROCESSES}
        tables.append(pd.DataFrame([row] * len(theta)).assign(theta=theta, **columns))

    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


@dataclass
class _Amplitudes:
    """Elements `S - 1` from the entrance state, of all its partial waves."""

    momentum: float
    #: The factor `g` of the cross section.
    g: float
    #: Whether the channels stand for all their projections `m`. Then `m = 0` in all elements.
    isotropic: bool
    #: For each final state and change `m' - m`, the elements by `(l', m', l, m)`. Those of different
    #: `m' - m` do not interfere after the average over rotations about the quantization axis.
    elements: dict[tuple[tuple[float, ...], int], dict[tuple[int, int, int, int], complex]] = field(
        default_factory=dict
    )
    entrance_state: tuple[float, ...] = ()

    def l_max(self) -> int:
        return max(max(l_out, l_in) for x in self.elements.values() for l_out, _, l_in, _ in x)


def _amplitudes(s_matrices: list[SMatrix], g: float | None) -> _Amplitudes:
    """Returns the elements of all `s_matrices`, which have different partial waves of one entrance
    state. `g` is the saved one if not given."""
    isotropic = all(s.degeneracy is not None and np.all(s.degeneracy == 2 * s.l + 1) for s in s_matrices)
    first = s_matrices[0]
    g = first.exchange_factor if g is None else g
    assert g is not None, "checked by cross_sections"
    amplitudes = _Amplitudes(first.momentum[first.entrance], g, isotropic)
    for s in s_matrices:
        if s.fields is None or s.label is None or s.degeneracy is None:
            raise ValueError("the channels have no names, which differential cross sections need")
        if not s.signs_given:
            raise ValueError("the signs of the channels are arbitrary, so their partial waves cannot be added")
        if not isotropic and ("m_l" not in s.fields or np.any(s.degeneracy != 1)):
            raise ValueError("the channels are neither all projections m_l nor equivalent for all of them")

        m_l = np.zeros_like(s.l) if isotropic else s.label[:, s.fields.index("m_l")].astype(int)
        particles = [i for i, x in enumerate(s.fields) if x not in _RELATIVE_FIELDS]
        states = [tuple(x) for x in s.label[:, particles]]
        amplitudes.entrance_state = states[s.entrance]

        t = s.s - np.eye(len(s.l))
        for j in s.entrance_channels():
            for i, state in enumerate(states):
                elements = amplitudes.elements.setdefault((state, int(m_l[i] - m_l[j])), {})
                waves = (int(s.l[i]), int(m_l[i]), int(s.l[j]), int(m_l[j]))
                if waves in elements:
                    raise ValueError(f"the partial waves (l', m', l, m) = {waves} are given twice")
                elements[waves] = t[i, j]

    return amplitudes


def _averaged_squares(
    amplitudes: list[_Amplitudes], theta: NDArray[np.float64], incident: float | None
) -> dict[str, NDArray[np.float64]]:
    """Returns `g Σ |f|²` over the final states of each process, for each of the `amplitudes` (rows) at the
    angles `theta`, averaged over the directions of `_directions`."""
    squares = {process: np.zeros((len(amplitudes), len(theta))) for process in _PROCESSES}
    if not amplitudes:
        return squares

    l_max = max(x.l_max() for x in amplitudes)
    # for each final state and change of m, the matrix between its waves (l' m') and (l m)
    transitions = []
    for point, x in enumerate(amplitudes):
        for (state, _), elements in x.elements.items():
            waves_out = sorted({(l_out, m_out) for l_out, m_out, _, _ in elements})
            waves_in = sorted({(l_in, m_in) for _, _, l_in, m_in in elements})
            t = np.zeros((len(waves_out), len(waves_in)), dtype=complex)
            for (l_out, m_out, l_in, m_in), element in elements.items():
                phase = 1j ** ((l_in - l_out) % 4)
                t[waves_out.index((l_out, m_out)), waves_in.index((l_in, m_in))] = phase * element
            t *= math.sqrt(x.g) * 2 * math.pi / x.momentum
            process = "elastic" if state == x.entrance_state else "inelastic"
            columns = [_index(l, m) for l, m in waves_out], [_index(l, m) for l, m in waves_in]
            transitions.append((process, point, *columns, t))

    isotropic = all(x.isotropic for x in amplitudes)
    for weight, beta, phi in _directions(l_max, incident, isotropic):
        initial = _harmonics(l_max, np.array([math.cos(beta)]), np.zeros(1))[0].conj()
        cos_final, phi_final = _final_directions(theta, phi, beta)
        final = _harmonics(l_max, cos_final.ravel(), phi_final.ravel())
        for process, point, out, in_, t in transitions:
            f = (final[:, out] @ (t @ initial[in_])).reshape(cos_final.shape)
            squares[process][point] += weight * np.mean(np.abs(f) ** 2, axis=1)

    return squares


def _directions(
    l_max: int, incident: float | None, isotropic: bool
) -> Iterator[tuple[float, float, NDArray[np.float64]]]:
    """Returns the angles between the initial direction and the axis, with their weights, and the
    azimuths of the final direction about the initial one, which have equal weights.

    `|f|²` has the azimuth in `exp(iqφ)` with `|q| ≤ 2 l_max`. Its average over the azimuths is a
    polynomial of the degree `4 l_max` in the cosine of the angle to the axis. Both averages are exact.
    """
    phi = np.zeros(1) if isotropic else 2 * math.pi * np.arange(2 * l_max + 1) / (2 * l_max + 1)
    if incident is not None:
        yield 1.0, incident, phi
        return

    nodes, weights = np.polynomial.legendre.leggauss(2 * l_max + 1)
    for x, weight in zip(nodes, weights):
        yield weight / 2, math.acos(x), phi


def _final_directions(
    theta: NDArray[np.float64], phi: NDArray[np.float64], beta: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Returns the cosines of the polar angle and the azimuths of the directions at `theta` (rows) and
    `phi` (columns) from the initial direction, which is at `beta` from the axis `z` in the plane `xz`."""
    x = np.sin(theta)[:, None] * np.cos(phi)
    y = np.sin(theta)[:, None] * np.sin(phi)
    z = np.repeat(np.cos(theta)[:, None], len(phi), axis=1)

    x, z = math.cos(beta) * x + math.sin(beta) * z, math.cos(beta) * z - math.sin(beta) * x

    return np.clip(z, -1, 1), np.arctan2(y, x)


def _index(l: int, m: int) -> int:
    return l * (l + 1) + m


def _harmonics(l_max: int, cos_theta: NDArray[np.float64], phi: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Returns the spherical harmonics `Y_lm` (columns, `_index(l, m)`) with the Condon–Shortley phase in
    the given directions (rows)."""
    sin_theta = np.sqrt(1 - cos_theta**2)
    harmonics = np.empty((len(cos_theta), (l_max + 1) ** 2), dtype=complex)

    # normalised Legendre functions: from l = m up at each m, which is stable
    diagonal = np.full(len(cos_theta), 1 / math.sqrt(4 * math.pi))
    for m in range(l_max + 1):
        if m > 0:
            diagonal = -math.sqrt((2 * m + 1) / (2 * m)) * sin_theta * diagonal
        phase = np.exp(1j * m * phi)

        previous, current = np.zeros_like(diagonal), diagonal
        for l in range(m, l_max + 1):
            if l > m:
                a = math.sqrt((4 * l**2 - 1) / (l**2 - m**2))
                b = math.sqrt(((l - 1) ** 2 - m**2) / (4 * (l - 1) ** 2 - 1))
                previous, current = current, a * (cos_theta * current - b * previous)
            harmonics[:, _index(l, m)] = current * phase
            harmonics[:, _index(l, -m)] = (-1) ** m * (current * phase).conj()

    return harmonics
