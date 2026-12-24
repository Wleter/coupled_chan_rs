"""Cross sections, rate constants and thermal averages of scattering datasets.

All numbers are in atomic units, temperatures are energies `k_B T`, e.g. `1e-6 / Kelvin`.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from cc_analysis.dataset import SCATTERING_RESULTS, SMatrix, _keys

_PROCESSES = ("elastic", "inelastic", "reactive")
_SUMMED = [f"{quantity}_{process}" for quantity in ("sigma", "rate") for process in _PROCESSES]
_ENTRANCE = ["entrance_threshold", "collision_energy"]

#: Difference of thresholds below which they belong to one state, relative to the threshold and to
#: the collision energy.
_THRESHOLD_TOLERANCE = 1e-10
_ENERGY_TOLERANCE = 1e-6

#: `sqrt(E / k_B T)` above which the thermal distribution is negligible, `exp(-49) = 5e-22`.
_MAX_U = 7.0
#: Gauss-Legendre nodes between two energies, exact to rounding even for an interval of `_MAX_U`.
_NODES = 32
#: Part of the thermal distribution outside the given energies that is not reported.
_MAX_OUTSIDE = 0.01


def cross_sections(data: pd.DataFrame, g: float = 1.0, m_degeneracy: bool = False) -> pd.DataFrame:
    """Returns the cross sections and rate constants of each point of `data` from `read_scattering`.

    The columns are the parameters of `data` and

    - `entrance_threshold` and `collision_energy = k² / 2μ` of the entrance channel;
    - `sigma_<process> = g π/k² P`, with `P` from the method `<process>` of `SMatrix`;
    - `rate_<process> = (k/μ) sigma_<process>`,

    where the processes are `elastic`, `inelastic` and `reactive`. They are missing for failed points.

    `g` is 1 for distinguishable particles and 2 for identical ones in the same state. The rates are
    those of collisions: the number of particles lost in each is not included.

    `P` is summed over the partial waves in the calculation, so with a conserved projection these are
    only contributions to be added with `sum_over`. States of equal threshold count as one entrance
    state and are summed, not averaged.

    With `m_degeneracy`, each partial wave `l` of the entrance state is counted `2l + 1` times. It is
    only for bases of the states `|l 0⟩` (`single` and `l_max` of the input `l`), when `l` is
    conserved and the results do not depend on its projection. If the projections are in the basis
    (`l_max_projections`) or are added with `sum_over`, it overcounts them. It is also not for the
    coupled states `|(n l) N 0⟩`, where the degeneracy is `2N + 1`: include it in `g` for a
    calculation of a single `N`.
    """
    rows = [
        _cross_sections(s, mass, g, m_degeneracy) if isinstance(s, SMatrix) else {}
        for s, mass in zip(data["s_matrix"], data["reduced_mass"])
    ]
    calculated = pd.DataFrame(rows, columns=_ENTRANCE + _SUMMED, index=data.index, dtype=float)

    return data.drop(columns=SCATTERING_RESULTS).join(calculated)


def _cross_sections(s: SMatrix, mass: float, g: float, m_degeneracy: bool) -> dict[str, float]:
    momentum = s.momentum[s.entrance]
    row = {"entrance_threshold": s.threshold[s.entrance], "collision_energy": momentum**2 / (2 * mass)}

    for process in _PROCESSES:
        sigma = g * math.pi / momentum**2 * getattr(s, process)(m_degeneracy)
        row |= {f"sigma_{process}": sigma, f"rate_{process}": momentum / mass * sigma}

    return row


def sum_over(rates: pd.DataFrame, names: str | list[str]) -> pd.DataFrame:
    """Sums the cross sections and rate constants from `cross_sections` over the parameters `names`,
    e.g. `"input.basis_recipe.projection"`.

    Rows with equal values of all other parameters are added. With several `names`, the sum is over
    their combinations present in `rates`. If one of them is missing or failed at a point, the
    sums there are NaN, with a warning.

    Raises `ValueError` if the entrance channels of the added rows have different thresholds: the
    input `entrance` can be a different state at each projection.
    """
    names = [names] if isinstance(names, str) else names
    parameters = [x for x in rates.columns if x not in _ENTRANCE + _SUMMED]
    if unknown := [x for x in names if x not in parameters]:
        raise ValueError(f"{unknown} are not parameters, expected some of {parameters}")
    others = [x for x in parameters if x not in names]

    terms = len(set(_keys(rates, names)))
    points: dict[tuple[int, ...], list[int]] = {}
    for i, key in enumerate(_keys(rates, others)):
        points.setdefault(key, []).append(i)

    rows = []
    incomplete = 0
    for _, positions in sorted(points.items()):
        point = rates.iloc[positions]
        _check_entrance(point, others)

        sums = point[_SUMMED].sum(skipna=False)
        if len(point) < terms or sums.isna().any():
            incomplete += 1
            sums[:] = np.nan
        entrance = {x: point[x].max() for x in _ENTRANCE}  # skips failed rows
        rows.append({x: point[x].iloc[0] for x in others} | entrance | sums.to_dict())

    if incomplete:
        warnings.warn(f"{incomplete} points do not have results for all {terms} values of {names}, their sums are NaN")

    return pd.DataFrame(rows, columns=others + _ENTRANCE + _SUMMED)


def _check_entrance(point: pd.DataFrame, others: list[str]) -> None:
    threshold = point["entrance_threshold"]
    tolerance = max(_THRESHOLD_TOLERANCE * threshold.abs().max(), _ENERGY_TOLERANCE * point["collision_energy"].max())

    if threshold.max() - threshold.min() > tolerance:
        raise ValueError(f"different entrance states at {point[others].iloc[0].to_dict()}, thresholds {threshold.tolist()}")


def thermal_average(energy: ArrayLike, rate: ArrayLike, temperature: ArrayLike) -> NDArray[np.float64]:
    """Returns `K(T) = 2/√π (k_B T)^(-3/2) ∫ K(E) √E exp(-E / k_B T) dE` for each `temperature` `k_B T`.

    `rate` holds `K` at each collision `energy`, in any order. Between the energies, `K` is linear in
    `√E`, as are the lowest-order threshold laws of elastic and inelastic rates; outside of them, it
    has the value at the nearest one, with a warning if more than 1% of the thermal distribution is
    there.

    The energies have to resolve the resonances of `K`.
    """
    energy, rate = np.asarray(energy, dtype=float), np.asarray(rate, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    if energy.ndim != 1 or energy.shape != rate.shape or len(energy) == 0:
        raise ValueError(f"energy and rate have to be lists of equal length, got shapes {energy.shape}, {rate.shape}")
    if not (np.all(energy >= 0) and np.all(temperature > 0)):
        raise ValueError("energies cannot be negative and temperatures have to be positive")

    order = np.argsort(energy)
    root, rate = np.sqrt(energy[order]), rate[order]
    if np.any(np.diff(root) == 0):
        raise ValueError("energies are repeated, average the rates at one value of the other parameters")

    averages = [_thermal_average(root / math.sqrt(t), rate) for t in temperature.flat]
    outside = max((x for _, x in averages), default=0.0)
    if outside > _MAX_OUTSIDE:
        warnings.warn(f"up to {outside:.1%} of the thermal distribution is outside of the given energies")

    return np.array([x for x, _ in averages]).reshape(temperature.shape)


def _thermal_average(u: NDArray[np.float64], rate: NDArray[np.float64]) -> tuple[float, float]:
    """Returns the average of `rate` at the ascending `u = sqrt(E / k_B T)`, with the distribution
    `4/√π u² exp(-u²)`, and the part of the distribution outside of the range of `u`."""
    limits = np.unique(np.concatenate([[0.0], np.minimum(u, _MAX_U), [_MAX_U]]))
    nodes, weights = np.polynomial.legendre.leggauss(_NODES)

    half = np.diff(limits)[:, None] / 2
    x = limits[:-1, None] + half * (1 + nodes)
    distribution = 4 / math.sqrt(math.pi) * x**2 * np.exp(-(x**2)) * half * weights
    outside = np.sum(distribution[(x < u[0]) | (x > u[-1])])

    return float(np.sum(distribution * np.interp(x, u, rate))), float(outside)
