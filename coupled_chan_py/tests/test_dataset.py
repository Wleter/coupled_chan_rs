import json
import warnings

import numpy as np
import pyarrow as pa
import pytest

from cc_analysis.dataset import read_scattering

CHANNEL = pa.struct(
    [("index", pa.uint32()), ("state", pa.uint32()), ("l", pa.uint32()), ("threshold", pa.float64()), ("momentum", pa.float64())]
)
SCHEMA = pa.schema(
    [
        ("magnetic_field", pa.float64()),
        ("total_energy", pa.float64()),
        ("reduced_mass", pa.float64()),
        ("channels", pa.list_(CHANNEL)),
        ("entrance_channel", pa.uint32()),
        ("s_matrix", pa.list_(pa.float64())),
        ("s_0_matrix", pa.list_(pa.float64())),
        ("flux_defect", pa.float64()),
        ("error", pa.string()),
    ]
)


def elements(matrix):
    return np.asarray(matrix, dtype=complex).ravel().view(float).tolist()


def point(field, s=((1.0,),), s_0=None, states=(0,), entrance=0, error=None):
    """A point with the momentum `0.1 (i + 1)` of channel `i`."""
    row = dict.fromkeys(SCHEMA.names) | {"magnetic_field": field, "error": error}
    if error is None:
        channels = [
            {"index": i, "state": state, "l": i, "threshold": 0.0, "momentum": 0.1 * (i + 1)} for i, state in enumerate(states)
        ]
        row |= {"total_energy": 1.0, "reduced_mass": 2.0, "channels": channels, "entrance_channel": entrance, "flux_defect": 0.0}
        row |= {"s_matrix": elements(s), "s_0_matrix": None if s_0 is None else elements(s_0)}

    return row


def write(directory, name, points, projection=0):
    """Writes a finished part and returns its path."""
    problem_input = {"basis_recipe": {"projection": projection}, "parameters": {"red_mass": [2, "u"]}}
    metadata = {"format_version": "1", "input": json.dumps(problem_input)}

    path = directory / f"{name}.arrows"
    with pa.ipc.new_stream(path, SCHEMA.with_metadata(metadata)) as writer:
        for x in points:
            writer.write_batch(pa.RecordBatch.from_pylist([x], schema=SCHEMA))

    return path


def test_lossy_channel(tmp_path):
    # S = η exp(2iδ), so a = -tan(δ + i γ) / k with η = exp(-2γ)
    delta, gamma, k = 0.3, 0.2, 0.1
    s = np.exp(2j * delta - 2 * gamma)
    loss = np.sqrt(1 - np.exp(-4 * gamma))
    write(tmp_path, "1", [point(1.0, [[s]], [[0.6 * loss], [0.8j * loss]])])

    s_matrix = read_scattering(tmp_path)["s_matrix"][0]
    a = s_matrix.scattering_length()
    assert a == pytest.approx(-np.tan(delta + 1j * gamma) / k, rel=1e-13)
    assert a.imag < 0
    assert s_matrix.reactive() == pytest.approx(1 - abs(s) ** 2, rel=1e-13)
    assert s_matrix.elastic() == pytest.approx(abs(1 - s) ** 2, rel=1e-13)
    assert s_matrix.inelastic() == 0


def test_matrix_layout_and_states(tmp_path):
    # the entrance state has the channels 1 and 2, S_ij is distinct for every i, j
    s = np.array([[0.1, 0.2, 0.3], [0.4j, 0.5, 0.6], [0.7, 0.8j, 0.9]])
    s_0 = np.array([[0.1, 0.2, 0.3j]])
    write(tmp_path, "1", [point(1.0, s, s_0, states=(0, 1, 1), entrance=2)])

    s_matrix = read_scattering(tmp_path)["s_matrix"][0]
    np.testing.assert_array_equal(s_matrix.s, s)
    np.testing.assert_array_equal(s_matrix.s_0, s_0)
    np.testing.assert_array_equal(s_matrix.l, [0, 1, 2])
    assert s_matrix.inelastic() == pytest.approx(0.2**2 + 0.3**2)
    assert s_matrix.elastic() == pytest.approx(0.5**2 + 0.6**2 + 0.8**2 + 0.1**2)
    assert s_matrix.reactive() == pytest.approx(0.2**2 + 0.3**2)


def test_join_parts(tmp_path):
    write(tmp_path, "1", [point(3.0), point(1.0)])
    write(tmp_path, "2", [point(2.0)])
    data = read_scattering(tmp_path)
    assert list(data["magnetic_field"]) == [1.0, 2.0, 3.0]
    assert not any(name.startswith("input.") for name in data)

    # a point at another projection is not a duplicate
    write(tmp_path, "3", [point(2.0)], projection=1)
    data = read_scattering(tmp_path)
    assert list(zip(data["magnetic_field"], data["input.basis_recipe.projection"])) == [(1, 0), (2, 0), (2, 1), (3, 0)]


def test_duplicates(tmp_path):
    write(tmp_path, "1", [point(0.3, [[1j]]), point(1.0, error="failed"), point(2.0)])
    write(tmp_path, "2", [point(0.1 + 0.2, [[1j]]), point(1.0), point(2.0, error="failed")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = read_scattering(tmp_path)
    assert len(data) == 3
    assert data["error"].isna().all()

    write(tmp_path, "3", [point(0.3, [[-1j]])])
    with pytest.warns(UserWarning, match="1 points were calculated several times"):
        data = read_scattering(tmp_path)
    assert data["s_matrix"][0].s[0, 0] == -1j


def test_failed_point(tmp_path):
    write(tmp_path, "1", [point(1.0), point(2.0, error="failed")])
    data = read_scattering(tmp_path)
    assert data["s_matrix"][1] is None
    assert data["error"][1] == "failed"


def test_interrupted_part(tmp_path):
    path = write(tmp_path, "1", [point(1.0), point(2.0)])
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.warns(UserWarning, match="not finished, 1 points"):
        data = read_scattering(tmp_path)
    assert list(data["magnetic_field"]) == [1.0]

    # cut in the header
    (tmp_path / "2.arrows").write_bytes(path.read_bytes()[:50])
    with pytest.warns(UserWarning, match="no complete header"):
        assert len(read_scattering(tmp_path)) == 1


def test_no_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_scattering(tmp_path)
