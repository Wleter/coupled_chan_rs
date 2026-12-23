"""Reader of the datasets written by the scattering calculations of `cc_calculations`.

A dataset is a directory of Arrow streams (`*.arrows`), one per process that calculated a part of
the points. All numbers are in atomic units, except the inputs in `input.*` columns.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

FORMAT_VERSION = "1"

#: Last bytes of a stream closed by its writer.
_END_MARK = b"\xff\xff\xff\xff\x00\x00\x00\x00"

#: Columns of the results, the other columns of a part are the parameters of its grid.
_RESULT_COLUMNS = (
    "total_energy",
    "reduced_mass",
    "channels",
    "entrance_channel",
    "s_matrix",
    "s_0_matrix",
    "flux_defect",
    "error",
)

#: Inputs that do not change the result of a point.
_IGNORED_INPUTS = ("worker", "workers", *(f"calculation_parameters.{x}" for x in ("save_filepath", "grid", "parallelism")))

#: Relative difference below which two values of a parameter are the same.
_PARAMETER_TOLERANCE = 1e-10


@dataclass(frozen=True, eq=False)
class SMatrix:
    """S matrix of the open channels, with elements `s[i, j]` from channel `j` to `i`."""

    s: np.ndarray
    #: Block into the channels open at short range (rows), `None` without absorption.
    s_0: np.ndarray | None
    #: Number of the state of the separated particles of every channel.
    state: np.ndarray
    #: Partial wave of every channel.
    l: np.ndarray
    threshold: np.ndarray
    #: Wave number of every channel.
    momentum: np.ndarray
    #: Position of the entrance channel.
    entrance: int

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

    def elastic(self) -> float:
        """`Σ_j Σ_i |δ_ij - S_ij|²` over the entrance channels `j`, `i`, at most 4 per channel `j`."""
        channels = self.entrance_channels()
        t = np.eye(len(channels)) - self.s[np.ix_(channels, channels)]

        return float(np.sum(np.abs(t) ** 2))

    def inelastic(self) -> float:
        """`Σ_j Σ_i |S_ij|²` over the entrance channels `j` and the channels `i` of other states."""
        others = self.state != self.state[self.entrance]

        return float(np.sum(np.abs(self.s[np.ix_(others, ~others)]) ** 2))

    def reactive(self) -> float:
        """Probability `Σ_j Σ_i |S_0,ij|²` of the loss at short range, summed over the entrance
        channels `j`; 0 without absorption."""
        if self.s_0 is None:
            return 0.0

        return float(np.sum(np.abs(self.s_0[:, self.entrance_channels()]) ** 2))


def read_scattering(path: str | Path) -> pd.DataFrame:
    """Reads the scattering dataset in the directory `path`, one row per point.

    The columns are:

    - the grid parameters by name, in atomic units;
    - `input.<path>` for each input that differs between the files, as written in the input files;
    - `total_energy`, `reduced_mass`, `flux_defect`;
    - `s_matrix`, the `SMatrix`, `None` if the calculation failed;
    - `error`, the message of a failed calculation, missing for a successful one.

    Rows are sorted by the parameters. Of points calculated several times the newest successful one
    is kept, with a warning if the S matrices differ. Files whose writer was stopped (or is still
    running) are read up to their last complete point, also with a warning.
    """
    files = sorted(Path(path).glob("*.arrows"))
    if not files:
        raise FileNotFoundError(f"no .arrows files in {path}")

    # the names start with the creation time, so the newest file is the last one
    parts = [part for file in files if (part := _read_part(file)) is not None]
    rows = [row for _, part_rows in parts for row in part_rows]
    if not rows:
        raise ValueError(f"no points in {path}")

    grid = list(dict.fromkeys(name for row in rows for name in row if name not in _RESULT_COLUMNS))
    scanned = {f"calculation_parameters.{name}" for name in grid}
    inputs = _differing([{k: v for k, v in header.items() if k not in scanned} for header, _ in parts])
    for (_, part_rows), values in zip(parts, inputs):
        for row in part_rows:
            row.update(values)

    parameters = grid + list(inputs[0])
    results = ["total_energy", "reduced_mass", "flux_defect", "s_matrix", "error"]
    data = pd.DataFrame(rows, columns=parameters + results)

    return _without_duplicates(data, parameters)


def _read_part(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """Returns the flattened input and the rows of a file, `None` if it has no complete header."""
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
        except (pa.ArrowInvalid, OSError):  # cut in the middle of a point
            break
        rows.extend(_row(batch.slice(i, 1)) for i in range(batch.num_rows))

    if not stream.endswith(_END_MARK):
        warnings.warn(f"{path} is not finished, {len(rows)} points read")

    return dict(_flatten(json.loads(metadata["input"]))), rows


def _row(batch: pa.RecordBatch) -> dict[str, Any]:
    """Returns the values of a batch with one row."""
    row = {
        name: batch.column(name)[0].as_py()
        for name in batch.schema.names
        if name not in ("channels", "entrance_channel", "s_matrix", "s_0_matrix")
    }
    row["s_matrix"] = _s_matrix(batch) if row["error"] is None else None

    return row


def _s_matrix(batch: pa.RecordBatch) -> SMatrix:
    channels = batch.column("channels").flatten()
    size = len(channels)

    def matrix(name: str) -> np.ndarray:
        # elements row by row, each as its real and imaginary part
        return batch.column(name).flatten().to_numpy().view(np.complex128).reshape(-1, size)

    return SMatrix(
        s=matrix("s_matrix"),
        s_0=matrix("s_0_matrix") if batch.column("s_0_matrix")[0].is_valid else None,
        **{name: channels.field(name).to_numpy() for name in ("state", "l", "threshold", "momentum")},
        entrance=batch.column("entrance_channel")[0].as_py(),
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


def _without_duplicates(data: pd.DataFrame, parameters: list[str]) -> pd.DataFrame:
    """Returns the rows sorted by `parameters`, keeping one for each point."""
    if not parameters:
        keys = np.zeros((len(data), 1), dtype=int)
    else:
        keys = np.column_stack([_groups(data[name]) for name in parameters])  # pyright: ignore[reportArgumentType]

    points: dict[tuple[int, ...], list[int]] = {}
    for i, key in enumerate(map(tuple, keys)):
        points.setdefault(key, []).append(i)

    matrices = list(data["s_matrix"])
    kept = []
    differing = 0
    for _, rows in sorted(points.items()):
        successful = [i for i in rows if matrices[i] is not None]
        kept.append((successful or rows)[-1])
        differing += any(not _agree(matrices[i], matrices[successful[-1]]) for i in successful[:-1])

    if differing:
        warnings.warn(f"{differing} points were calculated several times with different S matrices, the newest are kept")

    return data.iloc[kept].reset_index(drop=True)


def _agree(a: SMatrix, b: SMatrix) -> bool:
    return a.s.shape == b.s.shape and np.allclose(a.s, b.s, rtol=0.0, atol=1e-6)
