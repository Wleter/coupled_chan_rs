# RM-7: usable output of scattering and reactive scattering scans

Status: in progress (branches `save_format`, `save_format_context`); reviewed at code commit afc2ee8. Closely tied to RM-6
(named channels).

## Goal

After a scan over many points (field × energy × …, several projections `M`), get total elastic,
inelastic and reactive probabilities, cross sections and rate constants, thermal averages, and
later differential cross sections, without knowing the channel order or rerunning anything. More
points can be added to a finished scan, by several processes at once.

With `T = δ − S` and `j` running over the entrance channels, i.e. all channels of the entrance
monomer state (every `l`, `m_l`):

- `P_el = Σ_j Σ_{i ∈ entrance state} |T_ij|²` (includes `l`-changing collisions),
  `P_in = Σ_j Σ_{i ∉ entrance state} |S_ij|²`, `P_re = Σ_j Σ_{open at r_min} |S_0,ij|²`;
- `σ = g π/k² P`, summed over `M` and exchange symmetries; `K = (k/μ) σ` in atomic units;
- `K(T) = 2/√π (k_B T)^(−3/2) ∫ K(E) √E exp(−E/k_B T) dE`.

## Decisions (author)

- The full open-channel `S` is always written, so that e.g. differential cross sections need no
  rerun.
- `σ`, `K`, thermal averages and the identical-particle factor `g` are done in Python, in
  `cc_analysis`; `g` is an argument there.
- `parameter` gets names; the reader hides the change.
- Points must not be identified by `index`.
- `S_0` is saved in full. The S matrix on all open channels, asymptotic and short-range, is symmetric, so
  the relaxation amplitudes from short-range channel `i` to asymptotic channel `j` are the transpose of
  `S_0` (checked by solving the reverse problem: agreement 8e-11–5e-9). They are not written again. Only
  `S_0† S_0 = 1 - S† S` follows from `S`, so `S_0` itself cannot be recovered from it.
- The format must allow several writers, including separate processes, and store numbers
  efficiently.
- Writers are usually processes on different cluster nodes, writing at the same time. This rules out
  SQLite and anything else that relies on file locks.
- Format: Arrow IPC stream, one file per writer; `arrow-*` crates and `pyarrow` are accepted as
  dependencies. The prototype passed its checks, see "Prototype".
- Every point is written as soon as it is calculated, never collected into batches, so that a job
  stopped by a time limit keeps all finished points. `PartWriter::write` does this; the scans (3) must
  not put a buffer or a growing queue in front of it.
- Order (proposed): saving format first, then named channels, see "Order".

## Current state

One JSON line per point, `{index, parameter, data}`, `data` with `s_matrix_vec`, `momenta`,
`entrance_nr`, `s_length`; the reactive scan adds `reactive_s_matrix_norm_sqr` (per open
entrance), `cross_sects_to`, `inelastic_cross_sect`, `reactive_cross_sect`.

### Pros

- Full open-channel `S` (and `|S_0|²` per entrance): new totals need no new propagation, for any
  entrance channel; all partial waves of the entrance state are in one `S`.
- JSON lines are streamed while running and readable by anything; numbers in full precision.

### Cons

Wrong or misleading totals:

1. **"Inelastic" includes elastic `l`-changing** (fixed in the reactive scan by subtask 3a): all channels but `entrance_nr` are
   summed, also those of the same monomer state.
2. **Only one entrance channel is summed**: partial cross sections with names that suggest
   totals. The `entrance` modifier repeats the propagation, though the first `S` had them all.
3. **No identical-particle factor** (CALC-17); it depends on whether both molecules are in the
   same state.

Channels:

4. **No labels**: no `l`, threshold or state. The same state can be guessed only by comparing
   momenta, equal only to roundoff (KAg s+d: 1.8535855124780898e-4 and 1.8535855123231578e-4).
5. **Numbers are not stable**: closed channels are dropped, so `entrance_nr` and columns shift
   when a threshold opens (KAg s+d field scan: 5 open channels in 5000 points, 7 in one). The
   input `entrance` changes state at a level crossing.
6. **Phases and degenerate channels are arbitrary** (CC-5). Eigenvectors of the asymptotic
   Hamiltonian have an arbitrary sign, separately in each `l` block, and equal-energy channels
   (e.g. different `m_l`) are arbitrary mixtures. Totals over a state do not depend on this, but
   differential cross sections interfere different `l`, so **the saved full `S` is not enough
   for them today**.

Points and files:

7. **`index` is only a position in one grid.** Adding denser points gives new points the numbers
   of old ones, and renumbers the points that were already there. It also cannot tell a rerun from
   a new point.
8. **Several processes writing one file corrupt it** (QOL-9), although `worker`/`workers` with the
   same input do exactly this. Measured with 4 processes: readable lines 794 of 800 for 5
   channels, 503 of 800 for 20, 427 of 800 for 100 (1 process: all).
9. **No header**: nothing says which system, basis, entrance or energy was calculated. Without the
   reduced mass and energy there are no rates; `parameter` has no names or units.
10. **Size**: ~47 bytes per element of `S`, against 16 in binary; 9.8 MB per point for 455 open
    channels, against 3.3 MB.
11. **Appending by default** mixes results of different inputs in one file.
12. **Failed points are only printed** (CALC-9).
13. **Each `M` is a separate input and file**, with no record of which is which.
14. **No reader** (removed in f17a22d) and no common definition of observables: `SMatrix` has its
    own unused ones, where `inelastic_cross_sect = 1 − |S_jj|²` would include reactive loss.

## File format

### Layout: one file per writer

A dataset is a directory; every process creates its own file in it and never opens another's:

    shielding/
      20261223-101500-w0-7f3a.arrows
      20261223-101500-w1-c21e.arrows
      20261224-090000-w0-05bd.arrows     # denser points, added later

This makes the number of writers irrelevant for any format, needs no locks (so it works on
network file systems of clusters), and a crash damages at most the end of one file. Each file has
its own header, so there is no shared file to keep consistent. The reader joins them.

### Contents

- **Header**, once per file: format version, calculation name, the full resolved input (JSON), code
  version, units, reduced mass if not scanned.
- **Record**, one per point: one named column per scanned parameter, then `energy`, `red_mass`,
  channel table (`id`, `l`, `m_l`, state label, threshold, momentum), `S` as raw `f64` pairs,
  `S_0` as raw `f64` pairs (reactive), flux defect (CALC-16), or `error` for a failed point.

### Identity of a point

The values of its parameters, both the scanned ones and those in the header. `index` is dropped.

- The reader makes a column of every input value that differs between files. Runs at different `M`
  join without `projection` being scanned, and a denser scan is just another file.
- Values are compared with a small relative tolerance, as grids of different density round the
  same point differently. Duplicates: the newest is kept, with a warning if the data disagree.
- Later: a scan can read the existing files first and skip points already done (resume).

### Choice of format

| | several processes | numbers | header | interrupted run | notes |
|---|---|---|---|---|---|
| JSON lines + header line | one file each | text, ~3× larger | first line | good | no dependency, readable by eye |
| **Arrow IPC stream** | one file each | raw `f64` | schema metadata | complete batches should be readable | typed columns, variable-size lists; `pyarrow`, polars; `arrow-ipc` crate |
| Parquet | one file each | raw or compressed | footer metadata | unfinished file is lost | good as a final merged file |
| HDF5 / NetCDF4 | one writer per file | raw `f64` | attributes | file may be damaged | variable channel number is awkward; C library |
| Zarr | yes, separate chunks | raw or compressed | attributes | good | needs a fixed array shape, so the grid is fixed in advance |
| SQLite | yes, one shared file | binary blobs | a table | very good | key lookup and resume for free; unsafe on network file systems |
| Own binary format | one file each | raw `f64` | free | free | reader, versioning and tests are all ours; gains nothing over Arrow |

Recommended: **Arrow IPC stream, one file per writer.** It is what an own format would be (header,
then length-prefixed binary records), but with readers already written.

Fallback if the prototype fails: JSON lines with a header line, same layout; that fixes everything
but size. SQLite is ruled out, as the writers run on different nodes.

File names need a random part and must be created exclusively (`create_new`): process ids and
start times can coincide on different nodes.

Small results (levels, bound states, adiabats) can stay JSON lines, with the same layout and header.

### Prototype (`cc_dataset`)

Measured with one row per point (`S`, `l`, momenta, one parameter), read with `pyarrow` 23, on btrfs;
network file systems and writers on different nodes are untested.

- 4 processes × 200 points, `N` = 1, 5, 20, 100: all 800 points read, all values bitwise equal.
- Part cut at every byte of its last two points (`N` = 5): all complete points are read. The cut shows as
  `ArrowInvalid` or `OSError`, or as a normal end if it falls between two points; the missing end mark
  (last 8 bytes) then tells an interrupted part. 12 writers killed with `SIGKILL`: all rows read correctly.
- Points are readable while the writer is running.
- Bytes per element of `S`: 38.5 for `N` = 5 (963 per point), 17.8 for 20, 16.2 for 100, 16.0 for 455. A
  point costs ~450 bytes on top of the data, ~850 with the default 64-byte alignment.
- Time per write: 0.2 ms for `N` = 100, 1.6 ms for 455. The new crates take ~50 s to build once.

## Channels (with RM-6)

Totals need only `l` and the threshold. Differential cross sections need channels
`|monomer states⟩|l m_l⟩` with fixed phases:

- diagonalise the *monomer* Hamiltonian once and use the same eigenvectors for every `l m_l`,
  instead of each `l` block of the pair; this removes the mixing of `m_l` and makes signs agree
  between `l` blocks;
- fix the remaining sign as `FactorTransform` already does (largest component positive); a sign
  common to all `l m_l` of a state cancels in `|f|²`;
- the label is then that of the monomer state plus `l m_l`, which is the naming RM-6 needs, and
  `entrance` can be given by the same name.

## Subtasks

1. [x] `cc_dataset`: writer with one file per process and a header, on the Arrow stream. QOL-9 is fixed
   for users only when 3 switches the scans to it.
2. [x] `coupled_chan`: channel table in `SMatrix`; one definition of partial elastic / inelastic /
   reactive probabilities; shared asymptotic matching (`coupled_chan::asymptotic`).
   States are told apart by threshold only (`AsymptoticChannel::state`), so different states of equal
   energy, such as `±m` in an electric field, count as one until 5.
3. `cc_calculations`:
   - [x] 3a: the reactive calculation returns an `SMatrix` with `S_0` (`with_short_range`).
   - [ ] 3b: both scattering scans write the record above, with header and named parameters, no `index`,
     failed points recorded (CALC-9, CALC-16, QOL-9).
   - [ ] 3c: the other scans get the same layout and header, as JSON lines.
4. [ ] `cc_analysis`: reader (joins files, old JSON lines too), totals, `σ`, `K` with `g`, sum over
   `M`, thermal average. Test: constant `K(E)` gives `K(T) = K`.
5. [ ] Named channels with fixed phases (RM-6, CC-5); labels in the channel table.
6. [ ] `cc_analysis`: differential cross sections. Test: their integral gives `σ`.
7. [ ] Optional: skip points already done; merge a dataset into one Parquet file.

### Order

Format (1–3) before named channels (5):

- QOL-9 loses results of cluster runs now; the fix does not depend on channel names.
- 1–3 are well defined, while naming eigenstates of coupled monomer Hamiltonians is still open in
  RM-6.
- Names fit in later without breaking files: `m_l` and the state label are nullable columns, and the
  header has a format version and says whether channel phases are fixed.

1–4 give totals and rates. `S` written before 5 is not usable for differential cross sections, so
5 should be done before large production runs meant for them.

## Open questions

None blocking subtask 1.
