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
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

FORMAT_VERSION = "1"

#: Last bytes of a stream closed by its writer.
_END_MARK = b"\xff\xff\xff\xff\x00\x00\x00\x00"

#: Inputs that do not change the result of a point.
_IGNORED_INPUTS = ("worker", "workers", *(f"calculation_parameters.{x}" for x in ("save_filepath", "grid", "parallelism")))

#: Columns of a scattering dataset in `Dataset.data` that are not parameters.
SCATTERING_RESULTS = ["total_energy", "reduced_mass", "flux_defect", "s_matrix", "error"]

#: Columns of a scattering dataset that describe the S matrix and its channels.
_S_MATRIX_COLUMNS = ("channels", "channel_fields", "entrance_channel", "exchange_factor", "s_matrix", "s_0_matrix")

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
    #: their relative motion. Without names, states of equal threshold have one number.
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
    #: Factor of the cross sections: 2 for identical particles in the same state, otherwise 1.
    exchange_factor: int | None = None

    @cached_property
    def channels(self) -> pd.DataFrame:
        """The channels as rows, in the order of `s`.

        The columns are the quantum numbers by name, `level_a`, `level_b` and `degeneracy`, or only
        `l` without names, then `state`, `threshold` and `momentum`.
        """
        columns: dict[str, np.ndarray] = {"l": self.l}
        if self.fields is not None and self.label is not None and self.levels is not None:
            columns = dict(zip(self.fields, self.label.T))
            columns |= {"level_a": self.levels[:, 0], "level_b": self.levels[:, 1], "degeneracy": self.degeneracy}

        return pd.DataFrame(columns | {"state": self.state, "threshold": self.threshold, "momentum": self.momentum})

    def find(self, **name: float) -> int:
        """Returns the position of the open channel with the given numbers, columns of `channels`,
        e.g. `find(l=2, m_l=0, n_a=1, m_a=0, n_b=1, m_b=0)` or `find(level_a=0, level_b=1)`.

        Numbers that are not given can have any value. Those given have to select one state of the
        particles; of its channels, the first one is returned, which has the lowest `l`. The states of
        identical particles are in the order of `channels`, not in the swapped one.

        Raises `KeyError` if there is no such open channel and `ValueError` if the numbers are of
        several states.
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
        """Prints the parameters, in atomic units, and the error of each failed calculation."""
        failed = self.data[self.data["error"].notna()]
        print(f"{len(failed)} of {len(self)} rows with errors")

        for _, row in failed.iterrows():
            point = ", ".join(f"{name} = {row[name]}" for name in self.parameters)
            print(f"{point}: {row['error']}" if point else row["error"])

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

    - the grid parameters by name, in atomic units;
    - `input.<path>` for each input that differs between the files, as written in the input files;
    - the results of the calculation by name, lists as arrays and `channels` as a list of dictionaries;
    - `error`, the message of a failed calculation, missing for a successful one.

    Results are missing in the row of a failed calculation and in the only row of a point where
    nothing was found, e.g. no bound state in the searched range. Some results are reshaped:

    - `wave_function` to `[distance, channel]`, also for a single channel;
    - `matrices` of the Hamiltonian terms to `[term, i, j]`;
    - `s_value` to a complex number;
    - the S matrix with its channels to an `SMatrix` in the column `s_matrix`.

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
    grid = _grid_names(problem_input["calculation_parameters"].get("grid"))
    results = [name for name in reader.schema.names if name not in grid]

    return _Part(problem_input, grid, results, rows, finished)


def _grid_names(grid: dict[str, Any] | None) -> list[str]:
    """Returns the names of the parameters of a grid in the problem input, each once."""
    if grid is None:
        return []
    if "components" in grid:
        return list(dict.fromkeys(name for x in grid["components"] for name in _grid_names(x)))

    # points have a name, a linear or log grid has limits `{name: value}`
    return [grid["name"]] if "name" in grid else list(grid["start"])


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

    return Dataset(data.iloc[kept].reset_index(drop=True), parameters, results, parts[-1].input)


def _scalar_types(schema: pa.Schema, results: list[str]) -> dict[str, str]:
    """Returns the types of the columns of numbers in `results`, which can have missing values."""
    types = {name: schema.field(name).type for name in results}
    integers = {name: "Int64" for name, x in types.items() if pa.types.is_integer(x)}

    return integers | {name: "float64" for name, x in types.items() if pa.types.is_floating(x)}


def _value(column: pa.Array) -> Any:
    """Returns the value of a column with one row, a list as an array, but a list of
    structures, e.g. channels, as a list of dictionaries."""
    if not pa.types.is_list(column.type):
        return column[0].as_py()
    if not column[0].is_valid:
        return None
    if pa.types.is_struct(column.type.value_type):
        return column[0].as_py()

    return column.flatten().to_numpy(zero_copy_only=False)


def _row(batch: pa.RecordBatch) -> dict[str, Any]:
    """Returns the values of a batch with one row, see `read`."""
    row = {name: _value(batch.column(name)) for name in batch.schema.names}

    if row.get("wave_function") is not None:
        row["wave_function"] = row["wave_function"].reshape(len(row["distances"]), -1)
    if row.get("matrices") is not None:
        terms = len(row["names"])
        size = math.isqrt(len(row["matrices"]) // max(terms, 1))
        row["matrices"] = row["matrices"].reshape(terms, size, size)
    if "s_value" in row:
        row["s_value"] = complex(math.nan, math.nan) if row["s_value"] is None else complex(*row["s_value"])

    return row


def _scattering_row(batch: pa.RecordBatch) -> dict[str, Any]:
    """Returns the values of a batch of a scattering dataset with one row, see `read`."""
    row = {
        name: _value(batch.column(name))
        for name in batch.schema.names
        if name not in _S_MATRIX_COLUMNS
    }
    row["s_matrix"] = _s_matrix(batch) if row["error"] is None else None

    return row


def _s_matrix(batch: pa.RecordBatch) -> SMatrix:
    channels = batch.column("channels").flatten()
    size = len(channels)

    names: dict[str, Any] = {}
    # files written before the channels had names do not have the column
    if "channel_fields" in batch.schema.names and batch.column("channel_fields")[0].is_valid:
        names = {
            "fields": batch.column("channel_fields")[0].as_py(),
            "label": channels.field("label").flatten().to_numpy().reshape(size, -1),
            "levels": channels.field("levels").flatten().to_numpy().reshape(size, -1),
            "degeneracy": channels.field("degeneracy").to_numpy(),
            "exchange_factor": batch.column("exchange_factor")[0].as_py(),
        }

    def matrix(name: str) -> np.ndarray:
        # elements row by row, each as its real and imaginary part
        return batch.column(name).flatten().to_numpy().view(np.complex128).reshape(-1, size)

    return SMatrix(
        s=matrix("s_matrix"),
        s_0=matrix("s_0_matrix") if batch.column("s_0_matrix")[0].is_valid else None,
        **{name: channels.field(name).to_numpy() for name in ("state", "l", "threshold", "momentum")},
        entrance=batch.column("entrance_channel")[0].as_py(),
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
