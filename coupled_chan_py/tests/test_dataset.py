import json
import warnings

import numpy as np
import pyarrow as pa
import pytest

from cc_analysis.dataset import read_dataset, read_scattering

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
NAMED_CHANNEL = pa.struct(
    [*CHANNEL, ("degeneracy", pa.uint32()), ("label", pa.list_(pa.float64())), ("levels", pa.list_(pa.uint32()))]
)
NAMED_SCHEMA = pa.schema(
    [
        *(SCHEMA.field(name) for name in ("magnetic_field", "total_energy", "reduced_mass")),
        ("channels", pa.list_(NAMED_CHANNEL)),
        ("channel_fields", pa.list_(pa.string())),
        ("entrance_channel", pa.uint32()),
        ("exchange_factor", pa.uint32()),
        *(SCHEMA.field(name) for name in ("s_matrix", "s_0_matrix", "flux_defect", "error")),
    ]
)
BOUND_SCHEMA = pa.schema(
    [
        ("magnetic_field", pa.float64()),
        ("nodes", pa.uint64()),
        ("parameter", pa.float64()),
        ("occupations", pa.list_(pa.float64())),
        ("distances", pa.list_(pa.float64())),
        ("wave_function", pa.list_(pa.float64())),
        ("error", pa.string()),
    ]
)
FIELD_GRID = {"type": "linear", "start": {"magnetic_field": [0, "Gauss"]}, "end": {"magnetic_field": [1, "Gauss"]}, "n": 2}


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


def named_point(field):
    """A point with channels of two particle states, each with `l` = 0 and 1 (`m_l = 0`)."""
    row = point(field, np.eye(4), states=(0, 1, 0, 1), entrance=1)
    labels = [(0, 0, 0.5, -0.5), (0, 0, 0.5, 0.5), (1, 0, 0.5, -0.5), (1, 0, 0.5, 0.5)]
    for i, (channel, label) in enumerate(zip(row["channels"], labels)):
        channel |= {"l": label[0], "label": label, "levels": [3, i % 2], "degeneracy": 2 * label[0] + 1}

    return row | {"channel_fields": ["l", "m_l", "m_a", "m_b"], "exchange_factor": 2}


def state(field, nodes=None, parameter=None, error=None):
    """A bound state, or the row of a point without one."""
    return {"magnetic_field": field, "nodes": nodes, "parameter": parameter, "error": error}


def write(directory, name, rows, projection=0, schema=SCHEMA, grid=FIELD_GRID):
    """Writes a finished part and returns its path."""
    problem_input = {
        "basis_recipe": {"projection": projection},
        "parameters": {"red_mass": [2, "u"]},
        "calculation_parameters": {"save_filepath": name, "grid": grid},
    }
    metadata = {"format_version": "1", "input": json.dumps(problem_input)}

    path = directory / f"{name}.arrows"
    with pa.ipc.new_stream(path, schema.with_metadata(metadata)) as writer:
        for x in rows:
            writer.write_batch(pa.RecordBatch.from_pylist([x], schema=schema))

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


def test_named_channels(tmp_path):
    write(tmp_path, "1", [named_point(1.0), point(2.0), point(3.0, error="failed")], schema=NAMED_SCHEMA)

    s_matrix, unnamed, failed = read_scattering(tmp_path)["s_matrix"]
    names = ["l", "m_l", "m_a", "m_b", "level_a", "level_b", "degeneracy"]
    assert list(s_matrix.channels) == [*names, "state", "threshold", "momentum"]
    np.testing.assert_array_equal(s_matrix.channels.loc[2, names], [1, 0, 0.5, -0.5, 3, 0, 3])
    assert s_matrix.exchange_factor == 2
    assert s_matrix.state_name() == "m_a = 0.5, m_b = 0.5"
    assert s_matrix.state_name(2) == "m_a = 0.5, m_b = -0.5"

    # without names in a new file
    assert failed is None
    assert list(unnamed.channels) == ["l", "state", "threshold", "momentum"]
    assert unnamed.exchange_factor is unnamed.state_name() is None
    with pytest.raises(ValueError, match="no names"):
        unnamed.find(l=0)


def test_find_channel(tmp_path):
    write(tmp_path, "1", [named_point(1.0)], schema=NAMED_SCHEMA)
    s_matrix = read_scattering(tmp_path)["s_matrix"][0]

    assert s_matrix.find(l=1, m_l=0, m_a=0.5, m_b=0.5) == 3
    assert s_matrix.find(m_a=0.5, m_b=0.5) == 1
    assert s_matrix.find(level_a=3, level_b=0, l=1) == 2
    with pytest.raises(KeyError, match="m_a = 0.5, m_b = -0.5"):
        s_matrix.find(m_a=1.5, m_b=0.5)
    with pytest.raises(ValueError, match="2 states"):
        s_matrix.find(l=0, m_a=0.5)
    with pytest.raises(ValueError, match="'n_a'"):
        s_matrix.find(n_a=1)


def test_different_columns(tmp_path):
    write(tmp_path, "1", [point(1.0)])
    write(tmp_path, "2", [named_point(2.0)], schema=NAMED_SCHEMA)
    with pytest.raises(ValueError, match=r"columns \['channel_fields', 'exchange_factor'\]"):
        read_scattering(tmp_path)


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
    with pytest.warns(UserWarning, match="not finished, 1 rows"):
        data = read_scattering(tmp_path)
    assert list(data["magnetic_field"]) == [1.0]

    # cut in the header
    (tmp_path / "2.arrows").write_bytes(path.read_bytes()[:50])
    with pytest.warns(UserWarning, match="no complete header"):
        assert len(read_scattering(tmp_path)) == 1


def test_no_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_scattering(tmp_path)


def test_bound_states_rows(tmp_path):
    # rows of the points are interleaved, as written by several threads
    rows = [state(2.0, 5, -3.0), state(1.0, 5, -4.0), state(2.0, 6, -1.0), state(3.0), state(1.0, 6, -2.0)]
    write(tmp_path, "1", rows, schema=BOUND_SCHEMA)
    write(tmp_path, "2", [state(1.0, 5, -5.0)], projection=1, schema=BOUND_SCHEMA)

    data = read_dataset(tmp_path)
    assert list(data.columns) == ["magnetic_field", "input.basis_recipe.projection", *BOUND_SCHEMA.names[1:]]
    assert list(data["magnetic_field"]) == [1, 1, 1, 2, 2, 3]
    assert list(data["input.basis_recipe.projection"]) == [0, 0, 1, 0, 0, 0]
    assert list(data["parameter"][:5]) == [-4, -2, -5, -3, -1]
    assert data["parameter"].isna()[5] and data["error"].isna().all()


def test_wave_function_layout(tmp_path):
    # ψ_c(r) = 10 r + c in the channels c = 0, 1, 2
    row = state(1.0, 0, -1.0) | {"occupations": [0.5, 0.3, 0.2], "distances": [1, 2], "wave_function": [10, 11, 12, 20, 21, 22]}
    write(tmp_path, "1", [row, state(2.0, 0, -1.0)], schema=BOUND_SCHEMA)

    data = read_dataset(tmp_path)
    np.testing.assert_array_equal(data["wave_function"][0], [[10, 11, 12], [20, 21, 22]])
    np.testing.assert_array_equal(data["occupations"][0], [0.5, 0.3, 0.2])
    assert data["wave_function"][1] is None


def test_bound_states_duplicates(tmp_path):
    first = [state(1.0, 5, -4.0), state(1.0, 6, -2.0), state(2.0, 5, -3.0), state(3.0, 5, -1.0), state(3.0, error="failed")]
    second = [state(1.0, 5, -4.0), state(1.0, 6, -2.0), state(2.0, error="failed"), state(3.0, 5, -1.0), state(3.0, 6, -0.5)]
    write(tmp_path, "1", first, schema=BOUND_SCHEMA)
    write(tmp_path, "2", second, schema=BOUND_SCHEMA)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = read_dataset(tmp_path)
    assert list(zip(data["magnetic_field"], data["parameter"])) == [(1, -4), (1, -2), (2, -3), (3, -1), (3, -0.5)]
    assert data["error"].isna().all()

    # another number of states is a different result
    write(tmp_path, "3", [state(1.0, 5, -4.0)], schema=BOUND_SCHEMA)
    with pytest.warns(UserWarning, match="1 points were calculated several times"):
        data = read_dataset(tmp_path)
    assert list(data["parameter"]) == [-4, -3, -1, -0.5]


def test_interrupted_point(tmp_path):
    states = [state(1.0, 5, -4.0), state(1.0, 6, -2.0)]
    write(tmp_path, "1", states, schema=BOUND_SCHEMA)
    path = write(tmp_path, "2", states, schema=BOUND_SCHEMA)
    path.write_bytes(path.read_bytes()[:-20])

    # the newer file lacks a state, so the finished one is used
    with pytest.warns(UserWarning) as warned:
        data = read_dataset(tmp_path)
    assert [str(x.message).partition(" is ")[2] for x in warned] == ["not finished, 1 rows read"]
    assert list(data["parameter"]) == [-4, -2]


def test_hamiltonian_terms(tmp_path):
    fields = [("names", pa.list_(pa.string())), ("couplings", pa.list_(pa.float64())), ("matrices", pa.list_(pa.float64()))]
    schema = pa.schema([*fields, ("error", pa.string())])
    row = {"names": ["a", "b", "c"], "couplings": [1, 2, 3], "matrices": list(range(12)), "error": None}
    write(tmp_path, "1", [row], schema=schema, grid=None)

    data = read_dataset(tmp_path)
    assert list(data["names"][0]) == ["a", "b", "c"]
    np.testing.assert_array_equal(data["matrices"][0][1], [[4, 5], [6, 7]])


def test_grid_names(tmp_path):
    # components of the sum set different parameters, energy is missing in the second one
    points = {"type": "points", "name": "l", "values": [0, 1]}
    log = {"type": "log", "start": {"energy": [1, "K"]}, "end": {"energy": [2, "K"]}, "n": 2}
    grid = {"type": "sum", "components": [{"type": "cartesian", "components": [log, points]}, points]}
    schema = pa.schema(
        [("energy", pa.float64()), ("l", pa.float64()), ("s_value", pa.list_(pa.float64())), ("error", pa.string())]
    )
    rows = [{"energy": e, "l": l, "s_value": [0.6, 0.8], "error": None} for e, l in [(None, 1), (2, 0), (1, 1), (1, 0)]]
    write(tmp_path, "1", rows, schema=schema, grid=grid)

    data = read_dataset(tmp_path)
    np.testing.assert_array_equal(data[["energy", "l"]], [[1, 0], [1, 1], [2, 0], [np.nan, 1]])
    assert data["s_value"][0] == 0.6 + 0.8j


def test_wrong_calculation(tmp_path):
    write(tmp_path, "1", [point(1.0)])
    with pytest.raises(ValueError, match="use read_scattering"):
        read_dataset(tmp_path)

    write(tmp_path, "2", [state(1.0)], schema=BOUND_SCHEMA)
    with pytest.raises(ValueError, match="different calculations"):
        read_scattering(tmp_path)

    (tmp_path / "1.arrows").unlink()
    with pytest.raises(ValueError, match="use read_dataset"):
        read_scattering(tmp_path)


def test_channels_of_levels(tmp_path):
    channel = pa.struct([("index", pa.uint32()), ("threshold", pa.float64()), ("label", pa.list_(pa.float64()))])
    results = [("energies", pa.list_(pa.float64())), ("channels", pa.list_(channel)), ("channel_fields", pa.list_(pa.string()))]
    schema = pa.schema([("magnetic_field", pa.float64()), *results, ("error", pa.string())])

    def levels(energy):
        channels = [{"index": 0, "threshold": energy, "label": [0.0, 0.5]}]
        return {"magnetic_field": 1.0, "energies": [energy], "channels": channels, "channel_fields": ["l", "f"], "error": None}

    # equal up to rounding, so without a warning
    write(tmp_path, "1", [levels(1.0)], schema=schema)
    write(tmp_path, "2", [levels(1.0 + 1e-12)], schema=schema)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = read_dataset(tmp_path)
    assert data["channels"][0] == [{"index": 0, "threshold": 1.0 + 1e-12, "label": [0.0, 0.5]}]
    assert list(data["channel_fields"][0]) == ["l", "f"]
