# RM-6: named channels with fixed phases, differential cross sections

Status: RM-6 done on branch `experimental` for `diatom in B field` and `molecule shielding`. Left as separate ideas:
rotor + atom (RM-10) and differential cross sections (RM-11, done), at the end of this file.

## Goal

- An asymptotic channel is named by `l m_l` and the state of each separated particle. The name can be given as
  `entrance` instead of the channel index, and is written with every channel to the datasets.
- The phases of the channels are fixed, so that differential cross sections can be calculated from saved S matrices.

## Why (limits of the present datasets)

- Channels have `l`, threshold and state number, but no `m_l` or name of the state.
- Channel numbers are not stable: they follow the order of the *pair* thresholds, so `entrance` changes state at a
  crossing. 2CaF: `(1,0)+(1,0)` is index 3 below about 21.55 kV/cm and 4 above, its name does not change.
- States are told apart by threshold only (`AsymptoticChannel::state`): different states of equal energy, such as `±m`
  in an electric field, count as one, and `cc_analysis.rates` sums them.
- Phases and degenerate channels are arbitrary (CC-5): eigenvectors have an arbitrary sign in each `l` block, and
  equal-energy channels (e.g. different `m_l`) are arbitrary mixtures.

## Names

A name is a list of `HalfI32` numbers with a field name each, in one of two forms (lists below in the order of the fields):

- *numbered* `[l, m_l, a, b]`: `a`, `b` are the energy levels of particle a and b, counted from 0 over all states of the
  single particle at the actual field; levels equal within 1e-12 (relative) are ordered by projection. Works for every problem.
- *labelled* `[l, m_l, <labels of a>, <labels of b>]`, labels per problem (table).

| Problem | Labelled | Numbered |
|---|---|---|
| diatom in B field | `[l, m_l, f_a, m_f_a, f_b, m_f_b]` | `[l, m_l, a, b]` |
| molecule shielding | `[l, m_l, ñ_a, m_a, ñ_b, m_b]` (+ projections of nonzero spectator spins after each `m`) | `[l, m_l, a, b]` |
| rotor + atom, complete basis | `[l, m_l, n, j, F1, F, m_F, f, m_f]` | `[l, m_l, rotor, atom]` |
| rotor + atom, truncated `N` | `[l, N, M_N, n, G, F, m_F, f, m_f]` | `[l, N, M_N, rotor, atom]` |
| single channel | none: one channel, no `entrance` | |

- `f` (dressed): rank within the `m_f` block, matched to the field-free order (ascending `A f(f+1)`, so reversed for
  `A < 0`; `A = 0` as `A > 0`). Rigorous: the block of `A s·i` + Zeeman is tridiagonal with nonzero couplings, so its
  levels never cross. `ñ` is the same rule and exists (`RotorRotation::dressing`).
- Rotor with spins: labels of the field-free state, see decision 2 below. Couplings with a zero spin are left out. With truncated `N` the
  rotor spins are not coupled to `n`: `G = s + i_a`, `F = G + i_b`.
- Rotor + atom: `|(n l) N M_N⟩` spans `|n m_n⟩|l m_l⟩` only with all projections and `N_max ≥ n_max + l` for every `l` of
  the basis. Otherwise `m_l`, `m_n` do not exist and the names have `N M_N`, with the rotor spins alone as particle a. This needs
  zero spin–rotation and anisotropic hyperfine constants; with them, a truncated basis has no names, only the index.
- Numbered names change at level crossings of the *single* particle (Li-6 at `B → 0`: level 0 is `m_f = -1/2` at zero field
  by the tie rule, `+1/2` above). Labelled names do not.
- Identical particles: both orders name the same channel. The canonical order is by labels, never by energy: a swap
  multiplies the state by `±(-1)^l`, so an order that changes with the field would change relative phases of partial waves.

## Input

`entrance` is a number (index) or a name with the identifier `type`, for scattering, reactive scattering, bound states, resonances (both inputs), adiabats.

- `3` (index), `{ type: "labels", l: 0, m_l: 0, n_a: 1, m_a: 0, n_b: 1, m_b: 0 }`, `{ type: "levels", l: 0, m_l: 0, level_a: 3, level_b: 3 }`:
  the numbers are given by field, not by position. There is no `type: "index"`.
- `HalfI32` panics on numbers such as 0.3 when deserialised, so the schema must reject them (`HalfI32Scheme`).
- An index means what it does now: blocks by `l`, ascending threshold within (ties by name). Existing inputs stay valid.
- `l` and `m_l` (`N`, `M_N`) can be left out, meaning any; the first matching channel is taken, i.e. the lowest `l`. The energy depends on the
  particle states only, so one input then works at every total projection, as `sum_over` in `cc_analysis` needs.
- A missing name is an `Err` with the reason if known (projection, exchange symmetry, `ñ_max`) and the available states.
- The grid modifier `entrance` stays index-only: grid columns are numbers.

## Output

- Scattering: struct `channels` gets nullable `label` (list of float, the labelled name; half-integers are exact) and `levels` (list of uint32, the
  levels of the particles); new column `channel_fields` (list of strings, e.g. `l, m_l, f_a, m_f_a, f_b, m_f_b`). It is per row, not in
  the header, because scanned basis recipes can change the form. Additive, `format_version` stays 1.
- `state` numbers distinct pairs of particle states (ordered by threshold, then name), not distinct thresholds.
- `channels` also gets `degeneracy` (uint32).
- `levels scan`: the same `channels` struct without `momentum`, next to `energies`.
- `cc_analysis`: `SMatrix.channels` (DataFrame with the fields as columns), `SMatrix.find(name)` → position; files without
  names still read.
- Bound-state wave functions stay in the propagation basis (occupations by channel: possible later, `Uᵀψ`).

## Implementation

The propagation bases do not change; only the asymptotic transformation `U` is built differently.

- `U` = (symmetrised) products of single-particle eigenvectors times `|l m_l⟩`, expanded in the propagation basis, instead of
  eigenvectors of each `l` block. The same eigenvectors are used for all `l m_l`: no `m_l` mixing, equal signs (closes CC-5).
- **cc_system**: `ChannelNames` (field names, names, canonical matching, lookup → `Result`), `ChannelStates { names, U }` (`U` by blocks);
  optional `SystemBuilder::channel_states(node)`; output node with levels, `U`, names. Thresholds are `diag(Uᵀ H U)` of the
  registered asymptotic terms, off-diagonals checked against rounding, so the particle Hamiltonian cannot silently differ
  from the terms. Without `channel_states`: diagonalised as now, no names (external problems keep working). Also RM-9.
- **coupled_chan**: `Asymptote` constructor from blocks, levels, `U` and state numbers; no labels in this crate.
- **atomic_systems** (public): eigenstates of one particle (labels, energies, level numbers, vectors) by `push_basis` + `lifted` +
  `FactorTransform::eigen`; overlaps with the pair bases: `CoupledSIDiatom` by Clebsch–Gordan coefficients (field-free part
  in its own node), `RotorAtom` by those of `(n l) N`. Shielding needs only names, `U = ±1` on the diagonal (the order of the labels differs
  from the order of the states in the space, and a swap gives `±(-1)^l`).
- **cc_calculations**: `Entrance` (untagged index/name) resolved in `collision_w_matrix`, which returns `Result`.

Checked with a separate numpy calculation (not the Rust code): Li-6 pair, `l = 0`, `M = 0`, at 0, 100, 543 G: the
antisymmetrised products are complete (5 of 5) and give the thresholds of the diagonalised pair to 3e-13 MHz.

## Decisions of the author (2026-12-25)

1. Levels are counted from 0.
2. Rotor with spins: labels of the field-free state, followed to the actual field by rank within the block of `m_F` and parity of `n`
   (conserved without an electric field), as `f` of an atom. Labels: `[n, j, F1, F, m_F]` with `j = n + s`, `F1 = j + i_a`,
   `F = F1 + i_b`; couplings with a zero spin are left out (`[n, j, F, m_F]` for CaF). That is a complete set (4 angular momenta:
   their magnitudes, 2 intermediate couplings, `F`, `m_F`). Without a field only `F`, `m_F` and parity are exact; `n`, `j`, `F1` are assigned one-to-one, by
   the order of the diagonal energies of the coupled states within `n`, `F`. Checked with numpy for CaF `n = 1`: the two `F = 1` states have
   43% and 57% of `j = 3/2`, so `j` is a name there and not a good quantum number; the smallest gap within a block of `m_F` is
   22 MHz up to 1000 G (`n = 1` only). To do in RM-10: degenerate field-free levels (couplings of zero), ties by label.
3. `state` numbers pairs of particle states. In addition each channel has a `degeneracy`: the number of equivalent channels it
   stands for, i.e. for which changing `m_l` or `M_N` would give the same results but only one is in the basis (`2l + 1`,
   `2N + 1`), otherwise 1. It weights elastic and inelastic sums and is the default of `cc_analysis`. The
   problem sets it, only where it holds: `l` (or `N`) conserved and results independent of the projection, so not with
   the spin–spin term, spin–rotation or anisotropic hyperfine coupling. The spin–spin term is an
   input (`spin_spin`, off by default) for this: diatoms have `2l + 1` if neither `spin_spin` nor `spin_orbit` is included and the
   basis has only `m_l = 0` (`single`, `l_max`), otherwise 1. `m_degeneracy` of `cc_analysis` overrides the saved weights.
4. Exchange factor `g` of identical particles: saved per entrance state, separately from `degeneracy`, since it multiplies the
   whole cross section and not single partial waves. It follows from the name: 2 if the particles are identical and in the same state, otherwise 1.
   `g` of `cross_sections` then defaults to the saved value.

## Subtasks

Each compiles and is reviewed on its own.

1a. [x] cc_system: `ChannelNames` (names, fields, lookup with errors).
1b. [x] cc_system + coupled_chan: `ChannelStates`, asymptote from `U`, `state` by particle states, fallback. Tested on a toy.
2. [x] cc_calculations: `Entrance`, `Result` of `collision_w_matrix`, output columns (also `exchange_factor`, per point) and levels.
3. [x] molecule shielding: names. Test: same `|S|²` as before; one name across the 21.55 kV/cm crossing. Simplify the
   CaF example (no `entrance` grid).
4. [x] cc_analysis: `SMatrix.channels`, `find` (exact order of identical particles: the files do not say whether they are identical),
   `state_name`; `cross_sections` weights by `degeneracy` and takes `g` from `exchange_factor`, without names `g` is required and
   `m_degeneracy` gives the weights by hand; `sum_over` compares the names of the entrance states.
   A change of `l`, `m_l` alone is elastic. Files with different columns in one directory stay rejected, the error names the columns.
5a. [x] cc_problems: optional spin–spin term (`spin_spin`), `common::spin_spin_term` returns whether the term is included;
   cc_analysis: `m_degeneracy` overrides the saved `degeneracy`.
5b. [x] atomic_systems: `atom::atom_eigenstates` (labels `f`, `m_f`, levels, energies, amplitudes in `|m_s⟩|m_i⟩`). Tested
   against Breit–Rabi, the uncoupled Hamiltonian and Clebsch–Gordan coefficients, `A` of both signs.
5c. [x] atomic_systems, cc_problems: `CoupledSIDiatom` overlaps; diatom names and `degeneracy`. Test: thresholds equal to the
   diagonalised ones, `UᵀU = 1`, homo- and heteronuclear, `m_l ≠ 0`.
   The propagation basis stays `|S M_S⟩|I M_I⟩|l m_l⟩` (author's decision, `|f_a m⟩|f_b m⟩` considered): in a field the channels are products of
   atomic eigenstates in either basis, so `f` saves only two CG coefficients, and the projectors on `S` would be dense.
   Checked with ⁶Li₂ (1 mK, `l ≤ 2`, 4 fields): sums of `|S|²` over degenerate channels as before to 2e-9; cross sections with
   `degeneracy` at one projection equal the sums over all projections to 1.2e-8.
   Identical atoms: the overlaps of the product with the allowed states, times `√2` if the atomic states differ.

## Rotor + atom (RM-10, on hold)

On hold by the author (2026-12-28): hard because of the coupled `(n l) N`. Proposal for later, not tried: without spin–rotation and
anisotropic hyperfine constants `n`, `l`, `N`, `M_N` are exact, so the channels are named `l, N, M_N | n, f, m_f | f, m_f` (one nuclear spin
in the rotor: `atom_eigenstates` for its spins), `T` is 0 or 1 by `n` and the spin projections, and `cc_system::named_channels` should work as
it is, also in a basis with only some `N`. With these constants nonzero a truncated `N` has no product channels, so no names.

RM-14, subtask 5 (`problem_api.md`) writes named channels as visible steps (atoms, products, transformation, channels); do it first and follow the same steps.
Nothing is implemented; the problem has no `channel_states`, so its channels are found by diagonalisation and have
only an index. Names: table above; labels of the rotor: decision 2. Intended order:

a. Rotor eigenstates: labels `n, j, F1, F, m_F`, levels, coefficients in the products of `|n m_n⟩` and the spins.
b. Complete basis (all projections, `N_max ≥ n_max + l`): overlaps with `|(n l) N M_N⟩`, names with `l`, `m_l`.
c. Truncated basis: `l`, `N`, `M_N` with the rotor spins alone, `degeneracy = 2N + 1` where it holds. No names with nonzero
   spin–rotation or anisotropic hyperfine constants.

Findings from a trial of (a), reverted:

- Match labels to the field-free states by the diagonal energies only among the coupled states that the Hamiltonian
  connects. Ranking all states of one `F` and parity gives a wrong `F1` when `i_b` is uncoupled.
- Degenerate states also occur in a field (`g_n = 0` by default) and need a rule there too: the limit of a weak coupling that is
  diagonal in the labels.
- With rank within `m_F` and parity, labels are exchanged at true crossings, e.g. of `n = 0` and `n = 2` without anisotropic
  hyperfine coupling.
- Not decided: name of the projection without nuclear spins (tried: `m_j` with `s` only, `m_n` without spins).
- Cost per field: 13 ms for CaF with `n_max = 10`, 0.4 s for `n_max = 20`.

## Differential cross sections (RM-11, done)

`cc_analysis.differential.differential_cross_sections(data, theta, names, g, incident)`: a table with a row per point and angle.

- `f = 2π/ik Σ i^(l-l') Y_l'm'(r) (S-1)_l'm',lm Y*_lm(k)`, `dσ = g Σ |f|²`, over the full sphere, so that the integral is `σ` of
  `cross_sections`, for identical particles too.
- Averaged over initial directions by default, exact quadrature; `incident` fixes the angle to the quantization axis.
- `names`: parameters that divide the partial waves (`l`, total projection), added coherently. Missing terms are NaN with a warning, but
  an `l` that no point has is not noticed.
- Channels with `degeneracy = 2l + 1` need no `m_l` (isotropic). Otherwise `m_l` is required, so `N, M_N` (CC-5, RM-10) is rejected, as
  are files without names or with `signs_given` not true.
- The sign of `i^(l-l')` for odd `l - l'` cancels in `|f|²` for a real potential in the Born approximation, so the Born test
  has an imaginary odd term. Keep it: without it a wrong sign is not noticed.
