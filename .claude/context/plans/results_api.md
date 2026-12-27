# RM-13: saving and reading results with less code

Status: done (survey at `a468462`, code branch `simplifying`).

## Goal

Results of any calculation, also a new one, are seen with one line of Python, and a new kind of result is saved by
listing its fields once:

```python
read("outputs/li2/levels").plot("energies", unit=GHz)
read("outputs/li2/bounds").plot(by="nodes", unit=GHz)
read("outputs/li2/scattering").plot("scattering_length")
```

## Why

Reading speed is not the problem: every dataset of `example_analysis` is read in under 0.2 s (the largest is 39 MB). The
code around it is:

| ID | Now | Where |
|----|-----|-------|
| W1 | Two readers; the caller has to know which one, the wrong one raises an error | `read_dataset`, `read_scattering` |
| W2 | A list column is a `Series` of arrays: `np.array(list(data["energies"]))` before every plot | `li2.py`, `caf_2.py` |
| W3 | Units by hand for each column, and again in the axis label | every plot |
| W4 | A bound state search saves `parameter`: whether it is a field or an energy is only in the input | `bounds`, `fields` |
| W5 | A quantity of the S matrix needs a function: drop failed points, loop over the objects, make an array | `scattering_lengths` in `li2.py` |
| W6 | New shaped or complex results need a branch in Python | `_row`: `wave_function`, `matrices`, `s_value` |
| W7 | In Rust the columns are written twice, as names with types and as arrays, matched only by order | every `impl Record` |
| W8 | Integer columns become floats when a value is missing (`nodes`) | `_join` |

## Simplifications

### A. Python only, works with existing files

1. **One `read(path)`** (W1) for all datasets, returning a small `Dataset`:
   - `data` — the `DataFrame` of today; `parameters`, `results` — names of its columns; `input` — the full problem input (R4);
   - `ds["energies"]` — always a numpy array: scalars `[point]`, lists stacked to `[point, i, …]`, shorter ones and missing
     results filled with NaN (W2);
   - its representation lists the columns with shapes and units, to see what is in a new file.
2. **Units from the input** (W3). The header has the input, where grid limits are written as `[1200.0, "Gauss"]`. So the
   unit of a grid parameter is known without changes in Rust: plots use it for the axis by default. `unit=`
   for the others. Only plots and the points of `print_errors` convert: `ds[…]` and `data` are always in atomic units. Needs a table from the names in the inputs to `units.atomic_units`, where some
   differ (`kV/cm` is `kV_per_cm`, `D` is `Debye`).
3. **`parameter` gets its real name** (W4; `parameter_res` too, e.g. `magnetic_field_res`) from the keys of `dependant` in the input, e.g. `energy`, with its unit.
4. **`ds.plot(y, x=None, by=None, unit=None, ax=None, **kwargs)`** — a line per list element; `x` is the only scanned
   parameter by default, an error lists the candidates if there are several; labels with units; failed points are gaps.
   Returns `Axes`, so a figure for a paper starts from it. No other plot types.
   Not covered: wave functions (`[row, distance, channel]`), gaps at the poles of scattering lengths.
5. **Scattering quantities as columns** (W5): `ds["scattering_length"]`, and `sigma_*` and `rate_*` with
   `ds.cross_sections(g)`. Sums over a parameter still use the table: `rates.sum_over(rates.cross_sections(ds.data))`. `SMatrix` stays for the rest.
6. **Nullable integers** (W8): `Int64` for integer columns.

### B. Rust: columns that describe themselves

7. **Columns describe themselves** (W6, R1, R2) by their Arrow types: a complex number is a struct `re`, `im`, a matrix
   (`Tensor<T, N>`) a struct of `data` and `shape`. The shape is saved in every row instead of the metadata of the column,
   because the number of channels differs between rows and `[term, i, j]` cannot be given by the lengths of other
   columns. Only the `quantity` (e.g. `Energy`) is metadata. One generic decoder in Python. `FORMAT_VERSION` is 2, the
   reader does not support files of version 1 (D3).
   Cost: files of a few channels per point are up to 1.9 times larger (about 1 kB per point), others the same.
8. **A type per column value** (W7, C4): a trait `ColumnValue` (`field(name)`, `array(&self)`) for `f64`, integers, `c64`,
   strings, `Option<T>`, `Vec<T>` and matrices. Then a record is

   ```rust
   #[derive(Record)]
   pub struct ResonancesData {
       pub parameter_res: f64,
       #[record(quantity = Length)]
       pub a_bg: Option<f64>,
       …
   }
   ```

   The derive (in `cc_derive`) only lists fields; `#[record(flatten)]` adds the columns of a field that is a record, e.g.
   a wave function. Records whose rows are computed (`ScatteringData`, `ThresholdsData`, `TermsData`) keep the
   hand-written `impl`.
9. **Quantities of grid parameters** from the modifier: `GridValue` of `Scalar<Q>` knows `Q`. The quantity of a searched
   `parameter` (`parameter_res`, `width` of resonances) depends on the input, while `Record::columns()` is static, so it stays with A3.

### Not proposed

- Another file format: the Arrow parts are already readable by any Arrow library and safe for many writers.
- Units converted when saving: the files stay in atomic units.

## Subtasks

Each is useful without the next ones.

| # | Content | Size | Status |
|---|---------|------|--------|
| 1 | `read`, `Dataset`, stacked arrays, integers (A1, A6) | S | done |
| 2 | Units and names from the input, `plot` (A2–A4); port `li2.py` as the test of the API | M | done |
| 3 | Scattering quantities (A5) | S | done |
| 4 | `ColumnValue`, metadata, generic decoder (B7, B8 without the derive); port the existing files | M | done |
| 5 | `derive(Record)`, port the records; quantities of grid parameters (B9) | M | done |

## Decisions

- D1: `read` replaces `read_dataset` and `read_scattering`; scripts are ported.
- D2: everything is in atomic units, only plots convert. No `ds.to(…)`.
- D3: no support of old files in the reader. The outputs of `example_analysis` were ported once by a script that was not
  kept, because the shielding takes over 2 h to calculate; other datasets are calculated again.
