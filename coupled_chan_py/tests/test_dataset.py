import json
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from cc_analysis.dataset import partially_absorbing, read
from cc_analysis.rates import cross_sections
from units.atomic_units import Gauss, GHz, Hartree, Kelvin, Tesla, bohr, cm3_per_s, kV_per_cm

COMPLEX = pa.struct([("re", pa.float64()), ("im", pa.float64())])


def tensor_type(item, dimensions):
    return pa.struct([("data", pa.list_(item)), ("shape", pa.list_(pa.int32(), dimensions))])


CHANNEL = pa.struct(
    [
        *((name, pa.uint32()) for name in ("index", "state", "l")),
        *((name, pa.float64()) for name in ("threshold", "momentum")),
        ("degeneracy", pa.uint32()),
        ("label", pa.list_(pa.float64())),
        ("levels", pa.list_(pa.uint32())),
    ]
)
SCHEMA = pa.schema(
    [
        ("magnetic_field", pa.float64()),
        ("total_energy", pa.float64()),
        ("reduced_mass", pa.float64()),
        ("channels", pa.list_(CHANNEL)),
        ("channel_fields", pa.list_(pa.string())),
        ("entrance_channel", pa.uint32()),
        ("exchange_factor", pa.uint32()),
        ("s_matrix", tensor_type(COMPLEX, 2)),
        ("s_0_matrix", tensor_type(COMPLEX, 2)),
        ("flux_defect", pa.float64()),
        ("error", pa.string()),
    ]
)
BOUND_SCHEMA = pa.schema(
    [
        ("magnetic_field", pa.float64()),
        ("nodes", pa.uint64()),
        ("parameter", pa.float64()),
        ("occupations", pa.list_(pa.float64())),
        ("distances", pa.list_(pa.float64())),
        ("wave_function", tensor_type(pa.float64(), 2)),
        ("error", pa.string()),
    ]
)
FIELD_GRID = {"type": "linear", "start": {"magnetic_field": [0, "Gauss"]}, "end": {"magnetic_field": [1, "Gauss"]}, "n": 2}


def tensor(values):
    """The value of a tensor column."""
    values = np.asarray(values)
    data = [{"re": x.real, "im": x.imag} for x in values.flat] if values.dtype == complex else values.ravel().tolist()

    return {"data": data, "shape": values.shape}


def matrix(values):
    return tensor(np.asarray(values, dtype=complex))


def point(field, s=((1.0,),), s_0=None, states=(0,), entrance=0, error=None):
    """A point with the momentum `0.1 (i + 1)` of channel `i`."""
    row = dict.fromkeys(SCHEMA.names) | {"magnetic_field": field, "error": error}
    if error is None:
        channels = [
            {"index": i, "state": state, "l": i, "threshold": 0.0, "momentum": 0.1 * (i + 1)} for i, state in enumerate(states)
        ]
        row |= {"total_energy": 1.0, "reduced_mass": 2.0, "channels": channels, "entrance_channel": entrance, "flux_defect": 0.0}
        row |= {"s_matrix": matrix(s), "s_0_matrix": None if s_0 is None else matrix(s_0)}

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


def write(directory, name, rows, projection=0, schema=SCHEMA, grid=FIELD_GRID, **parameters):
    """Writes a finished part and returns its path."""
    problem_input = {
        "basis_recipe": {"projection": projection},
        "parameters": {"red_mass": [2, "u"]},
        "calculation_parameters": {"save_filepath": name, "grid": grid} | parameters,
    }
    metadata = {"format_version": "2", "input": json.dumps(problem_input)}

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

    s_matrix = read(tmp_path)["s_matrix"][0]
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

    s_matrix = read(tmp_path)["s_matrix"][0]
    np.testing.assert_array_equal(s_matrix.s, s)
    np.testing.assert_array_equal(s_matrix.s_0, s_0)
    np.testing.assert_array_equal(s_matrix.l, [0, 1, 2])
    assert s_matrix.inelastic() == pytest.approx(0.2**2 + 0.3**2)
    assert s_matrix.elastic() == pytest.approx(0.5**2 + 0.6**2 + 0.8**2 + 0.1**2)
    assert s_matrix.reactive() == pytest.approx(0.2**2 + 0.3**2)


def test_short_range_reflection(tmp_path):
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
    s_00 = np.array([[0.1, 0.2j], [0.3, 0.4]])
    row = point(1.0, s_0=[[0.5], [0.6]])
    write(tmp_path / "old", "1", [row])

    schema = SCHEMA.append(pa.field("s_00_matrix", tensor_type(COMPLEX, 2)))
    write(tmp_path / "new", "1", [row | {"s_00_matrix": matrix(s_00)}, row | {"magnetic_field": 2.0}], schema=schema)

    assert read(tmp_path / "old")["s_matrix"][0].s_00 is None
    data = read(tmp_path / "new")
    assert "s_00_matrix" not in data.data
    np.testing.assert_array_equal(data["s_matrix"][0].s_00, s_00)
    assert data["s_matrix"][1].s_00 is None


def write_absorbing(directory, points):
    """Writes a dataset with the blocks `(s, s_0, s_00)` of each point, `None` for a failed one."""
    schema = SCHEMA.append(pa.field("s_00_matrix", tensor_type(COMPLEX, 2)))
    rows = [
        point(float(i), error="failed")
        if blocks is None
        else point(float(i), *blocks[:2], states=range(len(blocks[0]))) | {"s_00_matrix": matrix(blocks[2])}
        for i, blocks in enumerate(points)
    ]
    write(directory, "1", rows, schema=schema)

    return read(directory)


@pytest.mark.parametrize("p", [0.0, 0.3, 1.0])
@pytest.mark.parametrize("phase", [-2.0, 0.0, 1.0])
def test_partially_absorbing(tmp_path, p, phase):
    # barrier 2kβ δ(r - r_min) in front of the absorption, with the transmission 1 / (1 + iβ)
    beta, k = 0.7, 0.1
    t, r = 1 / (1 + 1j * beta), -1j * beta / (1 + 1j * beta)
    full = write_absorbing(tmp_path, [([[r]], [[t]], [[r]]), None])
    partial = partially_absorbing(full, p, phase)

    # exp(-ikx) + ρ exp(ikx) behind the barrier, matched to a exp(-ikx) + b exp(ikx) before it
    rho = np.sqrt(1 - p) * np.exp(1j * phase)
    value = 1 + rho
    derivative = -1j * k * (1 - rho) + 2 * k * beta * value
    a, b = (value - derivative / (1j * k)) / 2, (value + derivative / (1j * k)) / 2

    s_matrix, failed = partial["s_matrix"]
    assert s_matrix.s[0, 0] == pytest.approx(b / a, rel=1e-13)
    assert s_matrix.reactive() == pytest.approx(p / abs(a) ** 2, rel=1e-13)
    assert partial["scattering_length"][0] == pytest.approx((1 - b / a) / (1 + b / a) / (1j * k), rel=1e-12)
    assert partial["flux_defect"][0] < 1e-14
    assert failed is None and np.isnan(partial["scattering_length"][1]) and np.isnan(partial["flux_defect"][1])

    assert partial.results == full.results and partial.data.dtypes.equals(full.data.dtypes)
    np.testing.assert_array_equal(full["s_matrix"][0].s, [[r]])


def test_partially_absorbing_channels(tmp_path):
    # u u^T is unitary and symmetric for a unitary u
    rng = np.random.default_rng(1)
    u, _ = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))
    full = u @ u.T
    dataset = write_absorbing(tmp_path, [(full[:2, :2], full[2:, :2], full[2:, 2:])])

    s_matrix = partially_absorbing(dataset, 0.4, 0.8)["s_matrix"][0]
    flux = s_matrix.s.conj().T @ s_matrix.s + s_matrix.s_0.conj().T @ s_matrix.s_0
    np.testing.assert_allclose(flux, np.eye(2), atol=1e-13)
    np.testing.assert_allclose(s_matrix.s, s_matrix.s.T, atol=1e-13)

    # every number of reflections at short range before the wave leaves or is absorbed
    rho = np.sqrt(0.6) * np.exp(0.8j)
    s, wave = full[:2, :2], full[2:, :2]
    absorbed = np.zeros_like(wave)
    for _ in range(400):
        absorbed = absorbed + np.sqrt(0.4) * wave
        s = s + full[:2, 2:] @ (rho * wave)
        wave = full[2:, 2:] @ (rho * wave)
    np.testing.assert_allclose(s_matrix.s, s, atol=1e-13)
    np.testing.assert_allclose(s_matrix.s_0, absorbed, atol=1e-13)


def test_partially_absorbing_errors(tmp_path):
    dataset = write_absorbing(tmp_path, [([[0.6]], [[0.8]], [[-0.6]])])
    with pytest.raises(ValueError, match="not between 0 and 1"):
        partially_absorbing(dataset, 1.1, 0.0)
    with pytest.raises(ValueError, match="full absorption"):
        partially_absorbing(dataset.cross_sections(g=1), 0.5, 0.0)
    with pytest.raises(ValueError, match="short_range_reflection"):
        partially_absorbing(partially_absorbing(dataset, 0.5, 0.0), 0.5, 0.0)

    (tmp_path / "bound").mkdir()
    write(tmp_path / "bound", "1", [state(1.0)], schema=BOUND_SCHEMA)
    with pytest.raises(ValueError, match="not a scattering dataset"):
        partially_absorbing(read(tmp_path / "bound"), 0.5, 0.0)


def test_named_channels(tmp_path):
    write(tmp_path, "1", [named_point(1.0), point(2.0), point(3.0, error="failed")])

    s_matrix, unnamed, failed = read(tmp_path)["s_matrix"]
    names = ["l", "m_l", "m_a", "m_b", "level_a", "level_b", "degeneracy"]
    assert list(s_matrix.channels) == [*names, "state", "threshold", "momentum"]
    np.testing.assert_array_equal(s_matrix.channels.loc[2, names], [1, 0, 0.5, -0.5, 3, 0, 3])
    assert s_matrix.exchange_factor == 2
    assert s_matrix.mixed is s_matrix.signs_given is None
    assert s_matrix.state_name() == "m_a = 0.5, m_b = 0.5"
    assert s_matrix.state_name(2) == "m_a = 0.5, m_b = -0.5"

    # without names
    assert failed is None
    assert list(unnamed.channels) == ["l", "state", "threshold", "momentum"]
    assert unnamed.exchange_factor is unnamed.state_name() is None
    with pytest.raises(ValueError, match="no names"):
        unnamed.find(l=0)


def test_prepared_entrance(tmp_path):
    write(tmp_path, "1", [point(1.0) | {"exchange_factor": 2}])

    data = read(tmp_path)
    assert data["s_matrix"][0].exchange_factor == 2
    assert data["s_matrix"][0].fields is None
    pd.testing.assert_frame_equal(data.cross_sections().data, data.cross_sections(g=2).data)


def test_find_channel(tmp_path):
    write(tmp_path, "1", [named_point(1.0)])
    s_matrix = read(tmp_path)["s_matrix"][0]

    assert s_matrix.find(l=1, m_l=0, m_a=0.5, m_b=0.5) == 3
    assert s_matrix.find(m_a=0.5, m_b=0.5) == 1
    assert s_matrix.find(level_a=3, level_b=0, l=1) == 2
    with pytest.raises(KeyError, match="m_a = 0.5, m_b = -0.5"):
        s_matrix.find(m_a=1.5, m_b=0.5)
    with pytest.raises(ValueError, match="2 states"):
        s_matrix.find(l=0, m_a=0.5)
    with pytest.raises(ValueError, match="'n_a'"):
        s_matrix.find(n_a=1)


def test_mixed_channels(tmp_path):
    channel = pa.struct([*CHANNEL, ("mixed", pa.bool_())])
    schema = SCHEMA.set(SCHEMA.get_field_index("channels"), pa.field("channels", pa.list_(channel)))
    schema = schema.append(pa.field("signs_given", pa.bool_()))
    row = named_point(1.0) | {"signs_given": False}
    for i, x in enumerate(row["channels"]):
        x["mixed"] = i == 3
    write(tmp_path, "1", [row], schema=schema)

    data = read(tmp_path)
    s_matrix = data["s_matrix"][0]
    assert "signs_given" not in data.results
    assert s_matrix.signs_given is False
    assert s_matrix.channels["mixed"].tolist() == [False, False, False, True]
    assert s_matrix.find(l=0, m_a=0.5, m_b=0.5) == 1
    with pytest.raises(ValueError, match="arbitrary mixture"):
        s_matrix.find(l=1, m_a=0.5, m_b=0.5)


def test_different_columns(tmp_path):
    write(tmp_path, "1", [point(1.0)])
    write(tmp_path, "2", [point(2.0)], schema=SCHEMA.remove(SCHEMA.get_field_index("exchange_factor")))
    with pytest.raises(ValueError, match=r"columns \['exchange_factor'\]"):
        read(tmp_path)


def test_join_parts(tmp_path):
    write(tmp_path, "1", [point(3.0), point(1.0)])
    write(tmp_path, "2", [point(2.0)])
    data = read(tmp_path).data
    assert list(data["magnetic_field"]) == [1.0, 2.0, 3.0]
    assert not any(name.startswith("input.") for name in data)

    # a point at another projection is not a duplicate
    write(tmp_path, "3", [point(2.0)], projection=1)
    data = read(tmp_path).data
    assert list(zip(data["magnetic_field"], data["input.basis_recipe.projection"])) == [(1, 0), (2, 0), (2, 1), (3, 0)]


def test_duplicates(tmp_path):
    write(tmp_path, "1", [point(0.3, [[1j]]), point(1.0, error="failed"), point(2.0)])
    write(tmp_path, "2", [point(0.1 + 0.2, [[1j]]), point(1.0), point(2.0, error="failed")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = read(tmp_path).data
    assert len(data) == 3
    assert data["error"].isna().all()

    write(tmp_path, "3", [point(0.3, [[-1j]])])
    with pytest.warns(UserWarning, match="1 points were calculated several times"):
        data = read(tmp_path).data
    assert data["s_matrix"][0].s[0, 0] == -1j


def test_failed_point(tmp_path):
    write(tmp_path, "1", [point(1.0), point(2.0, error="failed")])
    data = read(tmp_path).data
    assert data["s_matrix"][1] is None
    assert data["error"][1] == "failed"


def test_interrupted_part(tmp_path):
    path = write(tmp_path, "1", [point(1.0), point(2.0)])
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.warns(UserWarning, match="not finished, 1 rows"):
        data = read(tmp_path).data
    assert list(data["magnetic_field"]) == [1.0]

    # cut in the header
    (tmp_path / "2.arrows").write_bytes(path.read_bytes()[:50])
    with pytest.warns(UserWarning, match="no complete header"):
        assert len(read(tmp_path)) == 1


def test_no_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read(tmp_path)


def test_bound_states_rows(tmp_path):
    # rows of the points are interleaved, as written by several threads
    rows = [state(2.0, 5, -3.0), state(1.0, 5, -4.0), state(2.0, 6, -1.0), state(3.0), state(1.0, 6, -2.0)]
    write(tmp_path, "1", rows, schema=BOUND_SCHEMA)
    write(tmp_path, "2", [state(1.0, 5, -5.0)], projection=1, schema=BOUND_SCHEMA)

    data = read(tmp_path).data
    assert list(data.columns) == ["magnetic_field", "input.basis_recipe.projection", *BOUND_SCHEMA.names[1:]]
    assert list(data["magnetic_field"]) == [1, 1, 1, 2, 2, 3]
    assert list(data["input.basis_recipe.projection"]) == [0, 0, 1, 0, 0, 0]
    assert list(data["parameter"][:5]) == [-4, -2, -5, -3, -1]
    assert data["parameter"].isna()[5] and data["error"].isna().all()


def test_wave_function_layout(tmp_path):
    # ψ_c(r) = 10 r + c in the channels c = 0, 1, 2
    row = state(1.0, 0, -1.0) | {"occupations": [0.5, 0.3, 0.2], "distances": [1, 2]}
    row["wave_function"] = tensor([[10.0, 11, 12], [20, 21, 22]])
    write(tmp_path, "1", [row, state(2.0, 0, -1.0)], schema=BOUND_SCHEMA)

    data = read(tmp_path).data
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
        data = read(tmp_path).data
    assert list(zip(data["magnetic_field"], data["parameter"])) == [(1, -4), (1, -2), (2, -3), (3, -1), (3, -0.5)]
    assert data["error"].isna().all()

    # another number of states is a different result
    write(tmp_path, "3", [state(1.0, 5, -4.0)], schema=BOUND_SCHEMA)
    with pytest.warns(UserWarning, match="1 points were calculated several times"):
        data = read(tmp_path).data
    assert list(data["parameter"]) == [-4, -3, -1, -0.5]


def test_interrupted_point(tmp_path):
    states = [state(1.0, 5, -4.0), state(1.0, 6, -2.0)]
    write(tmp_path, "1", states, schema=BOUND_SCHEMA)
    path = write(tmp_path, "2", states, schema=BOUND_SCHEMA)
    path.write_bytes(path.read_bytes()[:-20])

    # the newer file lacks a state, so the finished one is used
    with pytest.warns(UserWarning) as warned:
        data = read(tmp_path).data
    assert [str(x.message).partition(" is ")[2] for x in warned] == ["not finished, 1 rows read"]
    assert list(data["parameter"]) == [-4, -2]


def test_hamiltonian_terms(tmp_path):
    fields = [("names", pa.list_(pa.string())), ("couplings", pa.list_(pa.float64()))]
    schema = pa.schema([*fields, ("matrices", tensor_type(pa.float64(), 3)), ("error", pa.string())])
    matrices = tensor(np.arange(12.0).reshape(3, 2, 2))
    row = {"names": ["a", "b", "c"], "couplings": [1, 2, 3], "matrices": matrices, "error": None}
    write(tmp_path, "1", [row], schema=schema, grid=None)

    data = read(tmp_path).data
    assert list(data["names"][0]) == ["a", "b", "c"]
    np.testing.assert_array_equal(data["matrices"][0][1], [[4, 5], [6, 7]])


def test_grid_names(tmp_path):
    # components of the sum set different parameters, energy is missing in the second one
    points = {"type": "points", "name": "l", "values": [0, 1]}
    log = {"type": "log", "start": {"energy": [1, "K"]}, "end": {"energy": [2, "K"]}, "n": 2}
    grid = {"type": "sum", "components": [{"type": "cartesian", "components": [log, points]}, points]}
    schema = pa.schema(
        [("energy", pa.float64()), ("l", pa.float64()), ("s_value", COMPLEX), ("error", pa.string())]
    )
    rows = [{"energy": e, "l": l, "s_value": {"re": 0.6, "im": 0.8}, "error": None} for e, l in [(None, 1), (2, 0), (1, 1), (1, 0)]]
    write(tmp_path, "1", rows, schema=schema, grid=grid)

    data = read(tmp_path).data
    np.testing.assert_array_equal(data[["energy", "l"]], [[1, 0], [1, 1], [2, 0], [np.nan, 1]])
    assert data["s_value"][0] == 0.6 + 0.8j


def test_parts_of_parameter(tmp_path):
    # the axes of the grid are parts of the same parameter
    def scaling(value, configuration):
        return {"pec_scaling": {"scaling": value, "configuration": configuration}}

    axes = [
        {"type": "linear", "start": scaling(1, x), "end": scaling(2, x), "n": 2} for x in ("singlet", "triplet")
    ]
    names = ["pec_scaling[singlet]", "pec_scaling[triplet]"]
    schema = pa.schema([(x, pa.float64()) for x in (*names, "size")] + [("error", pa.string())])
    points = [(1, 1), (1, 2), (2, 1), (2, 2)]
    rows = [dict(zip(names, point)) | {"size": i, "error": None} for i, point in enumerate(points)]
    write(tmp_path, "1", rows, schema=schema, grid={"type": "cartesian", "components": axes})

    dataset = read(tmp_path)
    assert dataset.parameters == names
    assert dataset.results == ["size", "error"]
    np.testing.assert_array_equal(dataset.data[names], points)


def test_different_calculations(tmp_path):
    write(tmp_path, "1", [point(1.0)])
    write(tmp_path, "2", [state(1.0)], schema=BOUND_SCHEMA)
    with pytest.raises(ValueError, match="different calculations"):
        read(tmp_path)


def test_arrays(tmp_path):
    # the second wave function has more distances, the third point has no state
    rows = [
        state(1.0, 5, -4.0) | {"distances": [1], "wave_function": tensor([[10.0, 11]])},
        state(2.0, 6, -3.0) | {"distances": [1, 2], "wave_function": tensor([[10.0, 11], [20, 21]])},
        state(3.0),
    ]
    write(tmp_path, "1", rows, schema=BOUND_SCHEMA)
    dataset = read(tmp_path)

    nan = np.nan
    assert len(dataset) == 3
    np.testing.assert_array_equal(dataset["magnetic_field"], [1, 2, 3])
    np.testing.assert_array_equal(dataset["distances"], [[1, nan], [1, 2], [nan, nan]])
    np.testing.assert_array_equal(
        dataset["wave_function"], [[[10, 11], [nan, nan]], [[10, 11], [20, 21]], [[nan, nan], [nan, nan]]]
    )

    # integers stay integers in the table and in an array without missing values
    assert list(dataset.data["nodes"][:2]) == [5, 6] and dataset.data["nodes"].dtype == "Int64"
    np.testing.assert_array_equal(dataset["nodes"], [5, 6, nan])
    write(tmp_path, "1", rows[:2], schema=BOUND_SCHEMA)
    assert read(tmp_path)["nodes"].dtype == np.int64


def test_integer_lists(tmp_path):
    schema = pa.schema([("magnetic_field", pa.float64()), ("levels", pa.list_(pa.uint32())), ("error", pa.string())])
    rows = [{"magnetic_field": i, "levels": x, "error": None} for i, x in enumerate([[1, 2], [3, 4], [5]])]

    write(tmp_path, "1", rows[:2], schema=schema)
    levels = read(tmp_path)["levels"]
    assert levels.dtype == np.uint32
    np.testing.assert_array_equal(levels, [[1, 2], [3, 4]])

    write(tmp_path, "1", rows, schema=schema)
    np.testing.assert_array_equal(read(tmp_path)["levels"], [[1, 2], [3, 4], [5, np.nan]])


def test_missing_result(tmp_path):
    # numbers missing at all points
    write(tmp_path, "1", [state(1.0), state(2.0)], schema=BOUND_SCHEMA)
    dataset = read(tmp_path)
    for name in ("nodes", "parameter"):
        assert dataset[name].dtype == float
        assert np.isnan(dataset[name]).all()


def test_failed_point_arrays(tmp_path):
    grid = {"type": "points", "name": "energy", "values": [1, 2]}
    schema = pa.schema([("energy", pa.float64()), ("s_value", COMPLEX), ("error", pa.string())])
    rows = [{"energy": 1, "s_value": {"re": 0.6, "im": 0.8}, "error": None}, {"energy": 2, "s_value": None, "error": "failed"}]
    write(tmp_path, "1", rows, schema=schema, grid=grid)

    dataset = read(tmp_path)
    assert list(dataset["error"]) == [None, "failed"]
    assert dataset["s_value"].dtype == complex
    assert dataset["s_value"][0] == 0.6 + 0.8j and np.isnan(dataset["s_value"][1])


def test_errors(tmp_path, capsys):
    # nothing was found at the third point, which is not an error
    write(tmp_path, "1", [state(1.0 / Gauss, 5, -4.0), state(2.0 / Gauss, error="no channel"), state(3.0 / Gauss)], schema=BOUND_SCHEMA)
    dataset = read(tmp_path)

    dataset.print_errors()
    assert capsys.readouterr().out == "1 of 3 rows with errors\nmagnetic_field = 2 G: no channel\n"

    successful = dataset.skip_failed()
    np.testing.assert_array_equal(successful["magnetic_field"] * Gauss, [1, 3])
    np.testing.assert_array_equal(successful["parameter"], [-4, np.nan])
    assert successful.parameters == dataset.parameters and len(dataset) == 3
    successful.print_errors()
    assert capsys.readouterr().out == "0 of 2 rows with errors\n"


def test_errors_without_grid(tmp_path, capsys):
    schema = pa.schema([("energies", pa.list_(pa.float64())), ("error", pa.string())])
    write(tmp_path, "1", [{"energies": None, "error": "failed"}], schema=schema, grid=None)
    dataset = read(tmp_path)

    dataset.print_errors()
    assert capsys.readouterr().out == "1 of 1 rows with errors\nfailed\n"
    assert len(dataset.skip_failed()) == 0 and len(dataset.skip_failed()["energies"]) == 0


def test_description(tmp_path):
    rows = [state(1.0, 5, -4.0) | {"occupations": [0.5, 0.5]}, state(2.0, error="failed")]
    write(tmp_path, "1", rows, schema=BOUND_SCHEMA)
    write(tmp_path, "2", [state(1.0, 5, -4.0)], projection=1, schema=BOUND_SCHEMA)
    dataset = read(tmp_path)

    assert dataset.parameters == ["magnetic_field", "input.basis_recipe.projection"]
    assert dataset.results == BOUND_SCHEMA.names[1:]
    assert dataset.input["basis_recipe"] == {"projection": 1}
    lines = [line.split(maxsplit=1) for line in repr(dataset).splitlines()[1:]]
    description = {x[0]: x[1] for x in lines if len(x) == 2}
    assert repr(dataset).startswith("Dataset with 3 rows, 1 with errors\n")
    assert description["magnetic_field"] == "float64 [3]"
    assert description["nodes"] == "int64 [3], 1 missing"
    assert description["occupations"] == "float64 [3, 2], 2 missing"
    assert description["wave_function"] == "missing"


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
        data = read(tmp_path).data
    assert data["channels"][0] == [{"index": 0, "threshold": 1.0 + 1e-12, "label": [0.0, 0.5]}]
    assert list(data["channel_fields"][0]) == ["l", "f"]


def searched(name, unit):
    """Limits of a search over the parameter `name`."""
    return {"min": {name: [-2, unit]}, "max": {name: [0, unit]}, "err": {name: [1, "Hz"]}}


def bound_states(directory):
    """States with 5 and 6 nodes at the fields 1, 2, 3 G, the second one is missing at 2 G."""
    states = [(1, 5, -4), (1, 6, -2), (2, 5, -3), (3, 5, -2), (3, 6, -1)]
    rows = [state(field / Gauss, nodes, energy / GHz) for field, nodes, energy in states]
    write(directory, "1", rows, schema=BOUND_SCHEMA, dependant=searched("energy", "GHz"))

    return read(directory)


def test_searched_parameter(tmp_path):
    dataset = bound_states(tmp_path)
    assert "energy" in dataset.results and "parameter" not in dataset.data
    assert dataset.units == {"magnetic_field": Gauss, "energy": GHz}
    assert dataset["energy"][0] == -4 / GHz

    # files of searches over different parameters
    write(tmp_path, "2", [state(9.0, 5, 1.0)], schema=BOUND_SCHEMA, dependant=searched("electric_field", "kV/cm"))
    dataset = read(tmp_path)
    assert "parameter" in dataset.results
    assert dataset.units == {"magnetic_field": Gauss}


def test_resonance_units(tmp_path):
    schema = pa.schema([(name, pa.float64()) for name in ("parameter_res", "a_bg", "width")] + [("error", pa.string())])
    row = {"parameter_res": 1.0, "a_bg": 2.0, "width": 3.0, "error": None}
    write(tmp_path, "1", [row], schema=schema, grid=None, bound_input={"dependant": searched("electric_field", "kV/cm")})

    dataset = read(tmp_path)
    assert dataset.results == ["electric_field_res", "a_bg", "width", "error"]
    assert dataset.units == {"electric_field_res": kV_per_cm, "width": kV_per_cm}


def test_plot_groups(tmp_path):
    ax = bound_states(tmp_path).plot("energy", by="nodes")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Magnetic field [G]", "Energy [GHz]")
    assert [x.get_label() for x in ax.get_lines()] == ["nodes = 5", "nodes = 6"]
    np.testing.assert_allclose(ax.get_lines()[0].get_xydata(), [[1, -4], [2, -3], [3, -2]], rtol=1e-12)
    np.testing.assert_allclose(ax.get_lines()[1].get_xydata(), [[1, -2], [3, -1]], rtol=1e-12)
    assert all(x.get_linestyle() == "-" for x in ax.get_lines())

    # two states at a field cannot be joined by a line
    (line,) = bound_states(tmp_path).plot("energy", unit=Kelvin, x_unit=Tesla).get_lines()
    assert line.get_linestyle() == "None"
    np.testing.assert_allclose(line.get_xydata()[0], [1e-4, -4 / GHz * Kelvin], rtol=1e-12)


def levels(directory, rows):
    """A dataset with the energies in `rows` at the fields 1, 2, ... G; `None` is a failed point."""
    schema = pa.schema([("magnetic_field", pa.float64()), ("energies", pa.list_(pa.float64())), ("error", pa.string())])
    points = [
        {"magnetic_field": (i + 1) / Gauss, "energies": x, "error": "failed" if x is None else None} for i, x in enumerate(rows)
    ]
    write(directory, "1", points, schema=schema)

    return read(directory)


def test_plot_lists(tmp_path):
    dataset = levels(tmp_path, [[1.0, 2.0], None, [3.0, 4.0]])
    ax = dataset.plot("energies", label="all", ls="--")
    lines = ax.get_lines()
    assert ax.get_ylabel() == "Energies [a.u.]"
    np.testing.assert_array_equal([x.get_ydata() for x in lines], [[1, np.nan, 3], [2, np.nan, 4]])
    assert lines[0].get_color() == lines[1].get_color() and lines[0].get_linestyle() == "--"
    assert ax.get_legend_handles_labels()[1] == ["all"]

    # the second dataset in the same axes has another color
    assert dataset.plot("energies", ax=ax) is ax
    assert ax.get_lines()[2].get_color() != lines[0].get_color()


def test_plot_many_groups(tmp_path):
    grid = {"type": "cartesian", "components": [FIELD_GRID, {"type": "points", "name": "l", "values": list(range(9))}]}
    schema = pa.schema([("magnetic_field", pa.float64()), ("l", pa.float64()), ("a", pa.float64()), ("error", pa.string())])
    rows = [{"magnetic_field": b, "l": l, "a": b + l, "error": None} for b in (0, 1) for l in range(9)]
    write(tmp_path, "1", rows, schema=schema, grid=grid)

    dataset = read(tmp_path)
    ax = dataset.plot("a", by="l")
    assert len({x.get_color() for x in ax.get_lines()}) == 9
    assert ax.get_legend() is None and ax.figure.axes[1].get_ylabel() == "L"

    with pytest.raises(ValueError, match=r"\['magnetic_field', 'l'\]"):
        dataset.plot("a")


def test_wrong_plot(tmp_path):
    dataset = levels(tmp_path, [[1.0], [2.0]])
    with pytest.raises(ValueError, match="cannot be in GHz, expected a unit like G"):
        dataset.plot("energies", x_unit=GHz)
    with pytest.raises(ValueError, match="not a column of real numbers"):
        dataset.plot("error")
    with pytest.raises(ValueError, match=r"cannot plot magnetic_field \[2\] against energies"):
        dataset.plot("magnetic_field", x="energies")


def scattering(directory):
    """Points at 1, 2, 3 G with S = i, a failed calculation and S = -1, an infinite scattering length."""
    points = [point(1 / Gauss, [[1j]]), point(2 / Gauss, error="failed"), point(3 / Gauss, [[-1]])]
    write(directory, "1", points)

    return read(directory)


def test_scattering_length(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = scattering(tmp_path)
    a = dataset["scattering_length"]
    assert dataset.units["scattering_length"] == bohr

    # (1 - i) / (1 + i) = -i, and k = 0.1
    assert a.dtype == complex
    assert a[0] == pytest.approx(-10, rel=1e-14)
    assert np.isnan(a[1]) and not np.isfinite(a[2])

    dataset = dataset.skip_failed()
    for part, label, sign in [("real", "Re scattering length", -1), ("imag", "Im scattering length", 0), ("abs", None, 1)]:
        ax = dataset.plot("scattering_length", part=part)
        assert ax.get_ylabel() == f"{label or '|scattering length|'} [bohr]"
        assert ax.get_lines()[0].get_ydata()[0] == pytest.approx(10 * sign, abs=1e-12)
    with pytest.raises(ValueError, match="unknown part"):
        dataset.plot("scattering_length", part="phase")
    with pytest.raises(ValueError, match="not a column of real numbers"):
        dataset.plot("flux_defect", x="scattering_length")


def test_cross_sections(tmp_path):
    dataset = scattering(tmp_path)
    rates = dataset.cross_sections(g=2)
    assert rates.results[: len(dataset.results)] == dataset.results

    table = cross_sections(dataset.data, g=2)
    np.testing.assert_array_equal(rates["rate_elastic"], table["rate_elastic"])
    # g π k / μ |1 - S|² / k², failed at the second point
    np.testing.assert_allclose(rates["rate_elastic"], 2 * np.pi / (0.1 * 2) * np.array([2, np.nan, 4]), rtol=1e-14)
    ax = rates.plot("rate_elastic", unit=cm3_per_s)
    np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), table["rate_elastic"].to_numpy() * cm3_per_s, rtol=1e-14)

    (tmp_path / "bound").mkdir()
    write(tmp_path / "bound", "1", [state(1.0)], schema=BOUND_SCHEMA)
    with pytest.raises(ValueError, match="not a scattering dataset"):
        read(tmp_path / "bound").cross_sections()


def test_quantities(tmp_path):
    # a complex list, a tensor with an empty dimension and quantities, of a calculation unknown to the reader
    energy = pa.field("energies", pa.list_(pa.float64()), metadata={"quantity": "Energy"})
    amplitudes, block = pa.field("amplitudes", pa.list_(COMPLEX)), pa.field("block", tensor_type(pa.float64(), 2))
    time = pa.field("lifetime", pa.float64(), metadata={"quantity": "Time"})
    schema = pa.schema([("magnetic_field", pa.float64()), energy, amplitudes, block, time, ("error", pa.string())])
    row = {"magnetic_field": 1.0, "energies": [1.0], "lifetime": 2.0, "error": None}
    row |= {"amplitudes": [{"re": 1.0, "im": np.inf}, {"re": 2.0, "im": 0.0}], "block": tensor(np.zeros((0, 4)))}
    write(tmp_path, "1", [row], schema=schema)

    dataset = read(tmp_path)
    np.testing.assert_array_equal(dataset["amplitudes"], [[complex(1, np.inf), 2]])
    assert dataset["block"].shape == (1, 0, 4)
    assert dataset.units == {"magnetic_field": Gauss, "energies": Hartree}
    assert dataset.plot("energies", x="magnetic_field").get_ylabel() == "Energies [Hartree]"


def test_old_version(tmp_path):
    path = write(tmp_path, "1", [point(1.0)])
    path.write_bytes(path.read_bytes().replace(b"format_version", b"format_versioN"))
    with pytest.raises(ValueError, match="format version None, expected 2$"):
        read(tmp_path)
