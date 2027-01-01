"""Reader of the datasets written by the calculations of `cc_calculations`.

A dataset is a directory of Arrow streams (`*.arrows`), one per process that calculated a part of
the points. All numbers are in atomic units, except the inputs in `input.*` columns.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa

from units.atomic_units import INPUT_UNITS, Hartree, Unit, bohr, m_e

if TYPE_CHECKING:
    from matplotlib.axes import Axes

FORMAT_VERSION = "2"

#: Last bytes of a stream closed by its writer.
_END_MARK = b"\xff\xff\xff\xff\x00\x00\x00\x00"

#: Inputs that do not change the result of a point.
_IGNORED_INPUTS = ("worker", "workers", *(f"calculation_parameters.{x}" for x in ("save_filepath", "grid", "parallelism")))

#: Columns of a scattering dataset in `Dataset.data` that are not parameters.
SCATTERING_RESULTS = ["total_energy", "reduced_mass", "flux_defect", "s_matrix", "scattering_length", "error"]

#: Columns of a scattering dataset that describe the S matrix and its channels.
_S_MATRIX_COLUMNS = (
    "channels",
    "channel_fields",
    "signs_given",
    "entrance_channel",
    "exchange_factor",
    "s_matrix",
    "s_0_matrix",
    "s_00_matrix",
)

#: Results that are values of the parameter searched by a calculation, renamed after it.
_SEARCHED_RESULTS = {"parameter": "{}", "parameter_res": "{}_res"}

#: Other results in the unit of the searched parameter.
_SEARCHED_UNIT_RESULTS = ("width",)

#: Atomic units by the quantities of columns. Others have no name of the unit.
_ATOMIC_UNITS = {"Energy": Hartree, "Length": bohr, "Mass": m_e}

#: Parts of complex numbers in plots: function and label.
_COMPLEX_PARTS = {"real": (np.real, "Re {}"), "imag": (np.imag, "Im {}"), "abs": (np.abs, "|{}|")}

#: Colors of up to 8 groups in plots, in this order, and the first and last shade for more of them.
_GROUP_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_GROUP_SHADES = ("#84b9f3", "#0e3d7e")

#: Fields of the names of channels that describe the relative motion, the others are of the particles.
_RELATIVE_FIELDS = ("l", "m_l", "N", "M_N")

#: Relative difference below which two values of a parameter are the same.
_PARAMETER_TOLERANCE = 1e-10

#: Difference of two results that is not reported: absolute for elements of S matrices, relative to
#: the largest element for other numbers.
_RESULT_TOLERANCE = 1e-6


@dataclass(frozen=True, eq=False)
class SMatrix:
    """S matrix of the open channels, with elements `s[i, j]` from channel `j` to `i`.

    A channel is a state of the separated particles and of their relative motion, e.g. `l` and `m_l`.
    Some problems name the channels by the quantum numbers of both, see `channels` and `find`.
    """

    s: np.ndarray
    #: Block into the channels open at short range (rows), `None` without absorption.
    s_0: np.ndarray | None
    #: Number of the state of the separated particles of every channel, the same for all states of
    #: their relative motion. Without names, or with names by energy, states of equal threshold have
    #: one number.
    state: np.ndarray
    #: Partial wave of every channel.
    l: np.ndarray
    threshold: np.ndarray
    #: Wave number of every channel.
    momentum: np.ndarray
    #: Position of the entrance channel.
    entrance: int
    #: What the columns of `label` are, e.g. `l`, `m_l`, `n_a`; this and the next ones are `None`
    #: without names.
    fields: list[str] | None = None
    #: Quantum numbers of every channel (rows).
    label: np.ndarray | None = None
    #: Numbers of the energy levels of both particles, counted from 0, of every channel (rows).
    levels: np.ndarray | None = None
    #: Number of equivalent channels that every channel stands for, itself included: they differ by a
    #: projection, e.g. `m_l`, and only one of them is in the basis.
    degeneracy: np.ndarray | None = None
    #: Factor of the cross sections: 2 for identical particles in the same state, otherwise 1. Without
    #: names it is known only if the entrance channel is a prepared state of the problem.
    exchange_factor: int | None = None
    #: Whether every channel is an arbitrary mixture with others of equal threshold. Only sums over all
    #: channels of its `state` are then meaningful, not single elements. `None` in older files.
    mixed: np.ndarray | None = None
    #: Whether the channels have consistent signs, without which the phases between partial waves, and
    #: so differential cross sections, are meaningless. `None` in older files.
    signs_given: bool | None = None
    #: Block between the channels open at short range, in the order of the rows of `s_0`. `None`
    #: without the input `short_range_reflection` and in older files.
    s_00: np.ndarray | None = None

    @cached_property
    def channels(self) -> pd.DataFrame:
        """The channels as rows, in the order of `s`.

        The columns are the quantum numbers by name, `level_a`, `level_b` and `degeneracy`, or only
        `l` without names, then `state`, `threshold`, `momentum` and, except for older files, `mixed`.
        """
        columns: dict[str, np.ndarray] = {"l": self.l}
        if self.fields is not None and self.label is not None and self.levels is not None:
            columns = dict(zip(self.fields, self.label.T))
            columns |= {"level_a": self.levels[:, 0], "level_b": self.levels[:, 1], "degeneracy": self.degeneracy}

        columns |= {"state": self.state, "threshold": self.threshold, "momentum": self.momentum}
        if self.mixed is not None:
            columns["mixed"] = self.mixed

        return pd.DataFrame(columns)

    def find(self, **name: float) -> int:
        """Returns the position of the open channel with the given numbers, columns of `channels`,
        e.g. `find(l=2, m_l=0, n_a=1, m_a=0, n_b=1, m_b=0)` or `find(level_a=0, level_b=1)`.

        Numbers that are not given can have any value. Those given have to select one state of the
        particles; of its channels, the first one is returned, which has the lowest `l`. The states of
        identical particles are in the order of `channels`, not in the swapped one.

        Raises `KeyError` if there is no such open channel and `ValueError` if the numbers are of
        several states or the channel is `mixed`, so that its name does not say what it is.
        """
        if self.fields is None:
            raise ValueError("the channels have no names")
        if unknown := [x for x in name if x not in (*self.fields, "level_a", "level_b")]:
            raise ValueError(f"{unknown} are not in the names of channels, which have {self.fields}, level_a, level_b")

        found = np.ones(len(self.state), dtype=bool)
        for field, value in name.items():
            found &= self.channels[field].to_numpy() == value
        positions = np.flatnonzero(found)

        if len(positions) == 0:
            states = dict.fromkeys(self.state_name(i) for i in range(len(self.state)))
            raise KeyError(f"no open channel {name}, the states of the open channels are {[*states]}")
        if len(states := np.unique(self.state[positions])) > 1:
            raise ValueError(f"{name} are numbers of {len(states)} states of the particles")
        if self.mixed is not None and self.mixed[positions[0]]:
            raise ValueError(f"the channel {name} is an arbitrary mixture with others of equal threshold")

        return int(positions[0])

    def state_name(self, channel: int | None = None) -> str | None:
        """Quantum numbers of the particles in `channel` (the entrance one by default) as text, e.g.
        `n_a = 1, m_a = 0, n_b = 1, m_b = 0`; `None` without names."""
        if self.fields is None or self.label is None:
            return None
        numbers = zip(self.fields, self.label[self.entrance if channel is None else channel])

        return ", ".join(f"{field} = {x:g}" for field, x in numbers if field not in _RELATIVE_FIELDS)

    def scattering_length(self, channel: int | None = None) -> complex:
        """Scattering length `(1 - S) / (1 + S) / ik` of `channel` (the entrance one by default).

        Its imaginary part is negative if flux is lost from the channel.
        """
        j = self.entrance if channel is None else channel
        s = self.s[j, j]

        return complex((1 - s) / (1 + s) / (1j * self.momentum[j]))

    def entrance_channels(self) -> np.ndarray:
        """Positions of the channels of the entrance state, one for each of its partial waves."""
        return np.flatnonzero(self.state == self.state[self.entrance])

    def _weights(self, m_degeneracy: bool | None) -> np.ndarray:
        """Weights of the entrance channels in the sums over them: `2l + 1` or 1 if `m_degeneracy` is
        given, otherwise `degeneracy`, or 1 without names."""
        channels = self.entrance_channels()
        if m_degeneracy is None and self.degeneracy is not None:
            return self.degeneracy[channels]

        l = self.l[channels]

        return 2 * l + 1 if m_degeneracy else np.ones_like(l)

    def elastic(self, m_degeneracy: bool | None = None) -> float:
        """`Σ_j Σ_i |δ_ij - S_ij|²` over the entrance channels `j`, `i`, at most 4 per channel `j`.

        A change of the relative motion alone, i.e. of `l` or `m_l`, is thus elastic.

        Here and in the other processes, each channel `j` is counted `degeneracy` times, or once if
        the channels have no names. `m_degeneracy` overrides it: `True` counts the channel
        `2 l_j + 1` times, for its projections `m_l` if they are equivalent and only one is in the
        basis, and `False` once.
        """
        channels = self.entrance_channels()
        t = np.eye(len(channels)) - self.s[np.ix_(channels, channels)]

        return float(np.sum(np.abs(t) ** 2 * self._weights(m_degeneracy)))

    def inelastic(self, m_degeneracy: bool | None = None) -> float:
        """`Σ_j Σ_i |S_ij|²` over the entrance channels `j` and the channels `i` of other states."""
        others = self.state != self.state[self.entrance]

        return float(np.sum(np.abs(self.s[np.ix_(others, ~others)]) ** 2 * self._weights(m_degeneracy)))

    def reactive(self, m_degeneracy: bool | None = None) -> float:
        """Probability `Σ_j Σ_i |S_0,ij|²` of the loss at short range, summed over the entrance
        channels `j`; 0 without absorption."""
        if self.s_0 is None:
            return 0.0

        return float(np.sum(np.abs(self.s_0[:, self.entrance_channels()]) ** 2 * self._weights(m_degeneracy)))

    def flux_defect(self) -> float:
        """Largest deviation from 1 of the flux `Σ_i |S_ij|² + Σ_i |S_0,ij|²` over the channels `j`."""
        flux = np.sum(np.abs(self.s) ** 2, axis=0)
        if self.s_0 is not None:
            flux += np.sum(np.abs(self.s_0) ** 2, axis=0)

        return float(np.max(np.abs(flux - 1)))

    def partially_absorbing(self, loss_probability: float, phase: float) -> SMatrix:
        """S matrix for a partial absorption at short range, from this one for the full absorption, see
        the function `partially_absorbing`. It has no `s_00`."""
        if not 0 <= loss_probability <= 1:
            raise ValueError(f"loss probability {loss_probability} is not between 0 and 1")
        if self.s_0 is None or self.s_00 is None:
            raise ValueError(
                "no S matrix between the short-range channels, calculate it with `short_range_reflection: true` "
                "in the input of the reactive scattering"
            )

        # the waves b_0 absorbed at short range are reflected as ρ b_0: b_0 = S_0 + S_00 ρ b_0
        reflection = np.sqrt(1 - loss_probability) * np.exp(1j * phase)
        incoming = np.linalg.solve(np.eye(len(self.s_00)) - reflection * self.s_00, self.s_0)

        return replace(
            self,
            s=self.s + reflection * self.s_0.T @ incoming,
            s_0=np.sqrt(loss_probability) * incoming,
            s_00=None,
        )


@dataclass(frozen=True, eq=False, repr=False)
class Dataset:
    """Results of a calculation at all points, returned by `read`. All numbers are in atomic units.

    `dataset[name]` is a column as an array and `dataset.data` has the columns as a table. The
    representation lists the columns with their types and shapes.
    """

    #: Rows of the results, see `read`.
    data: pd.DataFrame
    #: Names of the columns that identify a point: parameters of the grid and `input.*`.
    parameters: list[str]
    #: Names of the other columns.
    results: list[str]
    #: Problem input of the newest file. Inputs that differ between the files are in `data`.
    input: dict[str, Any]
    #: Units in plots: those in the input for the parameters and the results that are values of a
    #: parameter, atomic units for the other results with a known quantity.
    units: dict[str, Unit]

    def __getitem__(self, name: str) -> np.ndarray:
        """Returns the column `name` as an array, with the rows of `data` as the first dimension.

        Results that are arrays are stacked, e.g. `energies` to `[row, level]`. If they have different
        sizes, the shorter ones are filled at the end. Missing numbers are NaN, which makes integers
        floating-point numbers, and other missing values are `None`.
        """
        column = self.data[name]
        if pd.api.types.is_integer_dtype(column.dtype):
            return column.to_numpy(dtype=float, na_value=np.nan) if column.hasnans else column.to_numpy(dtype=np.int64)
        if isinstance(column.dtype, pd.StringDtype):
            return column.to_numpy(dtype=object, na_value=None)
        if (shape := _item_shape(column)) is None:
            return column.to_numpy()

        items = [(i, x) for i, x in enumerate(column) if x is not None]
        dtype = np.result_type(*{x.dtype for _, x in items})
        complete = len(items) == len(column) and all(x.shape == shape for _, x in items)
        if complete:
            return np.stack([x for _, x in items])
        if dtype.kind in "iu":
            dtype = np.dtype(float)

        stacked = np.full((len(column), *shape), None if dtype.kind == "O" else np.nan, dtype=dtype)
        for i, x in items:
            stacked[(i, *map(slice, x.shape))] = x

        return stacked

    def skip_failed(self) -> Dataset:
        """Returns the dataset without the rows of failed calculations.

        Points where nothing was found, e.g. no bound state, are not failed and stay, with missing
        results.
        """
        return replace(self, data=self.data[self.data["error"].isna()].reset_index(drop=True))

    def print_errors(self) -> None:
        """Prints the parameters, in the units of the input, and the error of each failed calculation."""
        failed = self.data[self.data["error"].notna()]
        print(f"{len(failed)} of {len(self)} rows with errors")

        for _, row in failed.iterrows():
            point = ", ".join(f"{name} = {self._text(name, row[name])}" for name in self.parameters)
            print(f"{point}: {row['error']}" if point else row["error"])

    def cross_sections(self, g: float | None = None, m_degeneracy: bool | None = None) -> Dataset:
        """Returns the scattering dataset with the columns `sigma_<process>`, `rate_<process>` and those of
        the entrance channel from `rates.cross_sections`, which describes them and the arguments.

        To sum them over a parameter with `rates.sum_over`, use the table of `rates.cross_sections`.
        """
        # imported here because `rates` depends on this module
        from cc_analysis import rates

        if "s_matrix" not in self.results:
            raise ValueError("not a scattering dataset")
        calculated = rates.cross_sections(self.data, g, m_degeneracy).drop(columns=self.parameters)

        return replace(self, data=self.data.join(calculated), results=[*self.results, *calculated])

    def plot(
        self,
        y: str,
        x: str | None = None,
        by: str | None = None,
        unit: Unit | None = None,
        x_unit: Unit | None = None,
        part: str = "real",
        ax: Axes | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plots the column `y` against the column `x` and returns the axes.

        A list such as `energies` gives a line for each of its elements, all in one color. With `by`, the
        rows with each value of this column, e.g. `nodes`, are plotted separately: up to 8 values in
        different colors with a legend, more in shades with a color bar. Missing values are gaps in the
        lines. Points are drawn instead of lines if a value of `x` is repeated, e.g. for several
        bound states of a point without `by`.

        By default, `x` is the parameter that has several values, other than `by`; it has to be given if
        there is more than one. Values are converted to `unit` and `x_unit`, by default to the units in
        `units`; without them, numbers stay in atomic units, `a.u.` in the labels.

        Of complex numbers, e.g. `scattering_length`, the `part` is plotted: `"real"`, `"imag"` or
        `"abs"`.

        The lines are added to `ax`, or to a new figure. `kwargs` are passed to `Axes.plot`.

        Raises `ValueError` if `x` is not clear, a unit is of another quantity than the column or a column
        cannot be plotted: it is not of numbers, `x` is complex or `y` has more than one list dimension.
        """
        # imported here because it changes the default font size, which reading should not do
        from matplotlib.cbook import normalize_kwargs
        from matplotlib.lines import Line2D

        from cc_analysis.utility import plot

        x = self._scanned(by) if x is None else x
        x_values, x_label = self._plotted(x, x_unit)
        y_values, y_label = self._plotted(y, unit, part)
        if x_values.ndim > 1 or y_values.ndim > 2:
            raise ValueError(f"cannot plot {y} {[*y_values.shape]} against {x} {[*x_values.shape]}")

        if ax is None:
            _, ax = plot(layout="constrained")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

        kwargs = normalize_kwargs(kwargs, Line2D)
        for rows, style in self._groups_by(by, ax):
            rows = rows[np.argsort(x_values[rows], kind="stable")]
            if np.any(np.diff(x_values[rows]) == 0):
                style |= {"linestyle": "none", "marker": "."}
            style |= kwargs

            label = style.pop("label", None)
            lines = ax.plot(x_values[rows], y_values[rows], **style)
            if label is not None and lines:
                lines[0].set_label(label)  # one entry in the legend for all elements of a list
        if ax.get_legend_handles_labels()[0]:
            ax.legend()

        return ax

    def _scanned(self, by: str | None) -> str:
        """Returns the only parameter with several values, except `by`."""
        names = [x for x in self.parameters if x != by and self.data[x].nunique() > 1]
        if len(names) != 1:
            raise ValueError(f"give x, the parameters with several values are {names}")

        return names[0]

    def _plotted(self, name: str, unit: Unit | None = None, part: str | None = None) -> tuple[np.ndarray, str]:
        """Returns the values of the column `name` in `unit`, or its unit in `units`, and their label.
        Complex numbers are allowed only with the `part` to return."""
        values = self[name]
        label = name.replace("_", " ")
        if values.dtype.kind == "c" and part is not None:
            if part not in _COMPLEX_PARTS:
                raise ValueError(f"unknown part {part} of complex numbers, expected one of {[*_COMPLEX_PARTS]}")
            function, text = _COMPLEX_PARTS[part]
            values, label = function(values), text.format(label)
        if values.dtype.kind not in "iuf":
            raise ValueError(f"cannot plot {name}, it is not a column of real numbers: {_description(self.data[name])}")

        known = self.units.get(name)
        if unit is not None and known is not None and unit.quantity.dimension() != known.quantity.dimension():
            raise ValueError(f"{name} cannot be in {unit.symbol}, expected a unit like {known.symbol}")
        unit = known if unit is None else unit

        label = label[0].upper() + label[1:]
        if unit is not None:
            return values * unit, f"{label} [{unit.symbol}]"

        is_integer = pd.api.types.is_integer_dtype(self.data[name].dtype)

        return values, label if name in self.parameters or is_integer else f"{label} [a.u.]"

    def _text(self, name: str, value: Any) -> str:
        """Returns a value of the column `name` as text, in its unit in `units`."""
        if (unit := self.units.get(name)) is not None:
            return f"{value * unit:.10g} {unit.symbol}"

        return f"{value:.10g}" if isinstance(value, (int, float)) else str(value)

    def _groups_by(self, by: str | None, ax: Axes) -> list[tuple[np.ndarray, dict[str, Any]]]:
        """Returns the positions of the rows with each value of `by`, or of all rows, and the style of
        their lines in `ax`. If there are too many values for a legend, adds a color bar to `ax`."""
        if by is None:
            used = {line.get_color() for line in ax.get_lines()}
            color = next((x for x in _GROUP_COLORS if x not in used), _GROUP_COLORS[0])

            return [(np.arange(len(self)), {"color": color})]

        present = self.data[by].notna().to_numpy()
        numbers = _groups(pd.Series(self[by]))
        groups = [np.flatnonzero(present & (numbers == x)) for x in np.unique(numbers[present])]
        first = [self.data[by].iloc[rows[0]] for rows in groups]
        if len(groups) <= len(_GROUP_COLORS):
            labels = [f"{by.replace('_', ' ')} = {self._text(by, x)}" for x in first]

            return [(rows, {"color": c, "label": x}) for rows, c, x in zip(groups, _GROUP_COLORS, labels)]

        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap, Normalize

        values, label = self._plotted(by)
        shades = ScalarMappable(
            Normalize(np.nanmin(values), np.nanmax(values)), LinearSegmentedColormap.from_list("groups", _GROUP_SHADES)
        )
        ax.figure.colorbar(shades, ax=ax, label=label)

        return [(rows, {"color": shades.to_rgba(values[rows[0]])}) for rows in groups]

    def __len__(self) -> int:
        return len(self.data)

    def __repr__(self) -> str:
        failed = self.data["error"].notna().sum()
        lines = [f"Dataset with {len(self)} rows" + (f", {failed} with errors" if failed else "")]

        width = max(len(name) for name in self.data)
        for title, names in (("parameters", self.parameters), ("results", self.results)):
            if names:
                lines.append(f"{title}:")
                lines.extend(f"  {name:<{width}}  {_description(self.data[name])}" for name in names)

        return "\n".join(lines)


def partially_absorbing(dataset: Dataset, loss_probability: float, phase: float) -> Dataset:
    """Returns the dataset of a reactive scattering with only a part of the flux absorbed at short range.

    In each channel open at `r_min`, the wave `exp(-ik (r - r_min))` that reaches short range is
    reflected as `ρ exp(ik (r - r_min))`, with `ρ = sqrt(1 - loss_probability) exp(i phase)` the same for
    all channels. `loss_probability` is that of a single encounter with short range: 1 gives the
    results of `dataset` for any `phase`, 0 those without loss. The loss of a collision differs from it
    because of the reflections by the potential. `phase`, in radians, is defined at the `r_min` of the
    calculation.

    `dataset` has to be calculated with the input `short_range_reflection`. The S matrices, scattering
    lengths and flux defects are replaced, so cross sections have to be calculated afterwards. A
    result cannot be changed again to another absorption.
    """
    if "s_matrix" not in dataset.results:
        raise ValueError("not a scattering dataset")
    if derived := [name for name in dataset.results if name not in SCATTERING_RESULTS]:
        raise ValueError(f"the columns {derived} are for the full absorption, calculate them from the result instead")

    data = dataset.data.copy()
    s_matrices = [None if s is None else s.partially_absorbing(loss_probability, phase) for s in data["s_matrix"]]
    data["s_matrix"] = pd.Series(s_matrices, index=data.index, dtype=object)
    with np.errstate(divide="ignore", invalid="ignore"):  # infinite for S = -1
        data["scattering_length"] = [complex(math.nan, math.nan) if s is None else s.scattering_length() for s in s_matrices]
    data["flux_defect"] = [math.nan if s is None else s.flux_defect() for s in s_matrices]

    return replace(dataset, data=data)


def _item_shape(column: pd.Series) -> tuple[int, ...] | None:
    """Returns the largest size of the arrays in `column` along each dimension, `None` if its values
    are not arrays."""
    shapes = [x.shape for x in column if isinstance(x, np.ndarray)] if column.dtype == object else []

    return tuple(map(max, zip(*shapes))) if shapes else None


def _description(column: pd.Series) -> str:
    """Returns the type and shape of `Dataset[name]` for the `column` as text."""
    values = column.dropna()
    if values.empty:
        return "missing"

    first = values.iloc[0]
    if (shape := _item_shape(column)) is not None:
        kind = str(first.dtype)
    else:
        shape, kind = (), str(column.dtype).lower() if column.dtype != object else type(first).__name__
    missing = len(column) - len(values)

    return f"{kind} {[len(column), *shape]}" + (f", {missing} missing" if missing else "")


def read(path: str | Path) -> Dataset:
    """Reads the dataset in the directory `path` of any calculation.

    Every result, e.g. a bound state, is a row. The columns are:

    - the grid parameters by name, in atomic units, with the part in brackets if the values set only a
      part of the parameter, e.g. `pec_scaling[singlet, short_range]`;
    - `input.<path>` for each input that differs between the files, as written in the input files;
    - the results of the calculation by name, lists as arrays and `channels` as a list of dictionaries;
    - `error`, the message of a failed calculation, missing for a successful one.

    The value of a searched parameter has its name, e.g. `energy` of bound states and
    `magnetic_field_res` of resonances, instead of `parameter` and `parameter_res` in the files. The
    names are kept if the files are of searches over different parameters.

    Results are missing in the row of a failed calculation and in the only row of a point where
    nothing was found, e.g. no bound state in the searched range. Results have the shape they are
    written with, e.g. `[distance, channel]` for a `wave_function` and `[term, i, j]` for the `matrices`
    of the Hamiltonian terms. A `wave_function` is saved only at the distances that a spline needs, which
    `cc_analysis.wave.WaveFunction` evaluates and integrates. The S matrix with its channels is an
    `SMatrix` in the column `s_matrix`; its scattering length in the entrance channel is added as
    `scattering_length`.

    Rows are sorted by the parameters, results of one point are in the order of their calculation.
    Of points calculated several times, all rows of one file are kept: the newest one without errors,
    if possible a finished one, with a warning if the results differ. Files whose writer was stopped
    (or is still running) are read up to their last complete row, also with a warning; their last
    points can lack some of the results.
    """
    parts = _read_parts(path)
    if "s_matrix" in parts[0].results:
        return _join(parts, _scattering_row, SCATTERING_RESULTS, compared=["s_matrix"], single_row=True)

    results = parts[0].results
    compared = [x for x in results if x not in ("error", "channels")]

    return _join(parts, _row, results, compared, single_row=False)


@dataclass(frozen=True, eq=False)
class _Part:
    """Content of one file."""

    #: Problem input.
    input: dict[str, Any]
    #: Names of the parameters of the grid.
    grid: list[str]
    #: Names of the other columns.
    results: list[str]
    #: Batches with one row each.
    rows: list[pa.RecordBatch]
    #: Whether the writer closed the file.
    finished: bool


def _read_parts(path: str | Path) -> list[_Part]:
    """Returns the files of a dataset with at least one row, from the oldest to the newest."""
    files = sorted(Path(path).glob("*.arrows"))
    if not files:
        raise FileNotFoundError(f"no .arrows files in {path}")

    # the names start with the creation time
    parts = [part for file in files if (part := _read_part(file)) is not None and part.rows]
    if not parts:
        raise ValueError(f"no points in {path}")
    if any(part.results != parts[0].results for part in parts):
        names = list(dict.fromkeys(name for part in parts for name in part.results))
        differing = [name for name in names if any(name not in part.results for part in parts)]
        raise ValueError(
            f"{path} has files of different calculations or versions of the program: "
            f"only some of them have the columns {differing}"
        )

    return parts


def _read_part(path: Path) -> _Part | None:
    """Returns the content of a file, `None` if it has no complete header."""
    stream = path.read_bytes()
    try:
        reader = pa.ipc.open_stream(stream)
    except (pa.ArrowInvalid, OSError):
        warnings.warn(f"{path} has no complete header, skipped")
        return None

    metadata = {k.decode(): v.decode() for k, v in (reader.schema.metadata or {}).items()}
    version = metadata.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"{path} has format version {version}, expected {FORMAT_VERSION}")

    rows = []
    while True:
        try:
            batch = reader.read_next_batch()
        except StopIteration:
            break
        except (pa.ArrowInvalid, OSError):  # cut in the middle of a row
            break
        rows.extend(batch.slice(i, 1) for i in range(batch.num_rows))

    finished = stream.endswith(_END_MARK)
    if not finished:
        warnings.warn(f"{path} is not finished, {len(rows)} rows read")

    problem_input = json.loads(metadata["input"])
    # a column of a part of a parameter is named `parameter[part]`
    modifiers = {name for name, _ in _grid_values(problem_input["calculation_parameters"].get("grid"))}
    grid = [name for name in reader.schema.names if name.split("[")[0] in modifiers]
    results = [name for name in reader.schema.names if name not in grid]

    return _Part(problem_input, grid, results, rows, finished)


def _grid_values(grid: dict[str, Any] | None) -> Iterator[tuple[str, Any]]:
    """Yields the names of the parameters of a grid in the problem input and their values written
    there, a parameter for each of its values."""
    if grid is None:
        return
    if "components" in grid:
        for component in grid["components"]:
            yield from _grid_values(component)
    elif "name" in grid:
        yield from ((grid["name"], value) for value in grid["values"])
    else:  # a linear or log grid has limits `{name: value}`
        yield from grid["start"].items()
        yield from grid["end"].items()


def _searched_limit(problem_input: dict[str, Any]) -> tuple[str, Any] | None:
    """Returns the name of the parameter searched by the calculation and the upper limit of the search,
    `None` without a search."""
    parameters = problem_input["calculation_parameters"]
    search = parameters.get("bound_input", parameters).get("dependant")

    return None if search is None else next(iter(search["max"].items()))


def _input_unit(value: Any) -> Unit | None:
    """Returns the unit of a `[number, unit]` pair, `None` for other values and unknown units."""
    return INPUT_UNITS.get(value[1]) if isinstance(value, list) and len(value) == 2 else None


def _units(parts: list[_Part], names: dict[str, str], searched: str | None) -> dict[str, Unit]:
    """Returns the units of the parameters of the grid and of the results that are values of the
    `searched` parameter, with the new `names` of results. The newest file has precedence. Other
    results have atomic units if their quantity is in the metadata."""
    quantities = {x.name: (x.metadata or {}).get(b"quantity", b"").decode() for x in parts[0].rows[0].schema}
    units = {name: _ATOMIC_UNITS[x] for name, x in quantities.items() if x in _ATOMIC_UNITS}
    if "s_matrix" in quantities:
        units["scattering_length"] = bohr

    for part in parts:
        grid = _grid_values(part.input["calculation_parameters"].get("grid"))
        units |= {name: unit for name, x in grid if (unit := _input_unit(x))}

        limit = _searched_limit(part.input)
        if searched is not None and limit is not None and (unit := _input_unit(limit[1])):
            units |= dict.fromkeys(
                [names.get(x, x) for x in (*_SEARCHED_RESULTS, *_SEARCHED_UNIT_RESULTS) if x in part.results], unit
            )

    return units


def _join(
    parts: list[_Part],
    convert: Callable[[pa.RecordBatch], dict[str, Any]],
    results: list[str],
    compared: list[str],
    single_row: bool,
) -> Dataset:
    """Returns the rows of all `parts` with the values given by `convert`, without duplicates.

    The columns are the parameters and `results`. A point has one row if `single_row`, otherwise all
    its rows in a file belong together. Duplicates that differ in the `compared` results are reported.
    """
    grid = list(dict.fromkeys(name for part in parts for name in part.grid))
    scanned = {f"calculation_parameters.{name}" for name in grid}
    inputs = _differing([{k: v for k, v in _flatten(part.input) if k not in scanned} for part in parts])

    rows = [convert(row) | values for part, values in zip(parts, inputs) for row in part.rows]
    parameters = grid + list(inputs[0])
    data = pd.DataFrame(rows, columns=parameters + results).astype(_scalar_types(parts[0].rows[0].schema, results))

    if single_row:
        runs = list(range(len(rows)))
        complete = [True] * len(rows)
    else:
        runs = [i for i, part in enumerate(parts) for _ in part.rows]
        complete = [part.finished for part in parts for _ in part.rows]

    kept, differing = _without_duplicates(_keys(data, parameters), runs, complete, rows, compared)
    if differing:
        warnings.warn(f"{differing} points were calculated several times with different results, one of them is kept")

    limits = {None if (x := _searched_limit(part.input)) is None else x[0] for part in parts}
    searched = limits.pop() if len(limits) == 1 else None
    names = {x: new.format(searched) for x, new in _SEARCHED_RESULTS.items() if x in results} if searched else {}
    if any(x in data for x in names.values()):
        names = {}

    return Dataset(
        data=data.iloc[kept].reset_index(drop=True).rename(columns=names),
        parameters=parameters,
        results=[names.get(x, x) for x in results],
        input=parts[-1].input,
        units=_units(parts, names, searched),
    )


def _scalar_types(schema: pa.Schema, results: list[str]) -> dict[str, str]:
    """Returns the types of the columns of numbers in `results`, which can have missing values."""
    types = {name: schema.field(name).type for name in results if name in schema.names}
    integers = {name: "Int64" for name, x in types.items() if pa.types.is_integer(x)}

    return integers | {name: "float64" for name, x in types.items() if pa.types.is_floating(x)}


def _is_struct(data_type: pa.DataType, names: list[str]) -> bool:
    return pa.types.is_struct(data_type) and [x.name for x in data_type] == names


def _is_complex(data_type: pa.DataType) -> bool:
    return _is_struct(data_type, ["re", "im"])


def _numbers(values: pa.Array) -> np.ndarray:
    """Returns numbers, complex numbers or strings without missing ones as an array."""
    if not _is_complex(values.type):
        return values.to_numpy(zero_copy_only=False)

    numbers = np.empty(len(values), dtype=complex)
    numbers.real, numbers.imag = (values.field(part).to_numpy() for part in ("re", "im"))

    return numbers


def _value(column: pa.Array) -> Any:
    """Returns the value of a column with one row: a list as an array, a tensor as an array with its
    shape, but a list of structures, e.g. channels, as a list of dictionaries. A missing value is
    `None`, a missing complex number is NaN."""
    if _is_complex(column.type):
        return complex(math.nan, math.nan) if column.null_count else complex(_numbers(column)[0])
    if column.null_count:
        return None
    if _is_struct(column.type, ["data", "shape"]):
        return _numbers(column.field("data").flatten()).reshape(column.field("shape")[0].as_py())
    if not pa.types.is_list(column.type):
        return column[0].as_py()
    if pa.types.is_struct(column.type.value_type) and not _is_complex(column.type.value_type):
        return column[0].as_py()

    return _numbers(column.flatten())


def _row(batch: pa.RecordBatch) -> dict[str, Any]:
    """Returns the values of a batch with one row, see `read`."""
    return {name: _value(batch.column(name)) for name in batch.schema.names}


def _scattering_row(batch: pa.RecordBatch) -> dict[str, Any]:
    """Returns the values of a batch of a scattering dataset with one row, see `read`."""
    row = {
        name: _value(batch.column(name))
        for name in batch.schema.names
        if name not in _S_MATRIX_COLUMNS
    }
    row |= {"s_matrix": None, "scattering_length": complex(math.nan, math.nan)}
    if row["error"] is None:
        row["s_matrix"] = _s_matrix(batch)
        with np.errstate(divide="ignore", invalid="ignore"):  # infinite for S = -1
            row["scattering_length"] = row["s_matrix"].scattering_length()

    return row


def _s_matrix(batch: pa.RecordBatch) -> SMatrix:
    channels = batch.column("channels").flatten()
    size = len(channels)

    names: dict[str, Any] = {}
    if batch.column("channel_fields")[0].is_valid:
        names = {
            "fields": batch.column("channel_fields")[0].as_py(),
            "label": channels.field("label").flatten().to_numpy().reshape(size, -1),
            "levels": channels.field("levels").flatten().to_numpy().reshape(size, -1),
            "degeneracy": channels.field("degeneracy").to_numpy(),
        }
    # older files do not have them
    if "signs_given" in batch.schema.names:
        names["signs_given"] = batch.column("signs_given")[0].as_py()
        names["mixed"] = channels.field("mixed").to_numpy(zero_copy_only=False)
    if "s_00_matrix" in batch.schema.names:
        names["s_00"] = _value(batch.column("s_00_matrix"))

    return SMatrix(
        s=_value(batch.column("s_matrix")),
        s_0=_value(batch.column("s_0_matrix")),
        **{name: channels.field(name).to_numpy() for name in ("state", "l", "threshold", "momentum")},
        entrance=batch.column("entrance_channel")[0].as_py(),
        exchange_factor=batch.column("exchange_factor")[0].as_py(),
        **names,
    )


def _flatten(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """Yields the leaves of a JSON value with their paths. A `[number, unit]` pair is one leaf."""
    if isinstance(value, dict):
        for key, x in value.items():
            yield from _flatten(x, f"{path}.{key}" if path else key)
    elif isinstance(value, list) and any(isinstance(x, (dict, list)) for x in value):
        for i, x in enumerate(value):
            yield from _flatten(x, f"{path}.{i}")
    else:
        yield path, tuple(value) if isinstance(value, list) else value


def _differing(inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the inputs that are not the same in all files, `None` where a file has no value."""
    names = [
        name
        for name in dict.fromkeys(name for x in inputs for name in x)
        if not name.startswith(tuple(_IGNORED_INPUTS)) and any(x.get(name) != inputs[0].get(name) for x in inputs)
    ]

    return [{f"input.{name}": x.get(name) for name in names} for x in inputs]


def _groups(values: pd.Series) -> np.ndarray:
    """Numbers the values in ascending order, with one number for values equal up to rounding."""
    if not pd.api.types.is_numeric_dtype(values):
        return pd.factorize(values.map(repr))[0]

    x = values.to_numpy(dtype=float)
    order = np.argsort(x)  # NaN, a parameter that is not set, is last
    ordered = x[order]
    new = np.abs(np.diff(ordered)) > _PARAMETER_TOLERANCE * np.abs(ordered[1:])
    new |= np.isnan(ordered[1:]) & ~np.isnan(ordered[:-1])

    groups = np.empty(len(x), dtype=int)
    groups[order] = np.concatenate([[0], np.cumsum(new)])

    return groups


def _keys(data: pd.DataFrame, parameters: list[str]) -> list[tuple[int, ...]]:
    """Returns a key for each row, the same for rows of one point and ordered as the parameters."""
    if not parameters:
        return [()] * len(data)

    return list(zip(*(_groups(data[name]) for name in parameters)))  # pyright: ignore[reportArgumentType]


def _without_duplicates(
    keys: list[tuple[int, ...]],
    runs: list[int],
    complete: list[bool],
    rows: list[dict[str, Any]],
    compared: list[str],
) -> tuple[list[int], int]:
    """Returns the positions of the `rows` of one run for each point, sorted by `keys`, and the number
    of points with runs that differ in the `compared` values.

    Of the runs of a point, the last one without errors is chosen, if possible a `complete` one. Only
    complete runs without errors are compared.
    """
    points: dict[tuple[int, ...], dict[int, list[int]]] = {}
    for i, (key, run) in enumerate(zip(keys, runs)):
        points.setdefault(key, {}).setdefault(run, []).append(i)

    kept = []
    differing = 0
    for _, point in sorted(points.items()):
        candidates = list(point.values())
        successful = [x for x in candidates if all(rows[i]["error"] is None for i in x)]
        finished = [x for x in successful if complete[x[0]]]

        chosen = (finished or successful or candidates)[-1]
        kept.extend(chosen)
        differing += any(not _agree(rows, x, chosen, compared) for x in finished[:-1])

    return kept, differing


def _agree(rows: list[dict[str, Any]], a: list[int], b: list[int], names: list[str]) -> bool:
    """Returns whether the `rows` at `a` and `b` have the same values of `names` up to the tolerance."""
    return len(a) == len(b) and all(_close(rows[i][name], rows[j][name]) for i, j in zip(a, b) for name in names)


def _close(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, SMatrix):
        return a.s.shape == b.s.shape and np.allclose(a.s, b.s, rtol=0.0, atol=_RESULT_TOLERANCE)

    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind not in "iufc":
        return np.array_equal(a, b)

    scale = np.max(np.abs(b), initial=0.0)

    return np.allclose(a, b, rtol=0.0, atol=_RESULT_TOLERANCE * scale, equal_nan=True)
