# RM-18: microwave shielding

Goal: collisions of two identical polar molecules dressed by one or more microwave fields of different polarisations and frequencies,
blue-detuned from `n = 0 → 1` (σ+ and π together remove the long-range well), optionally also in a static field along `z`.
Status: subtasks 1 to 3, 5 and 6 done, 4 started; details marked (?) are proposals the author has not confirmed.

Papers: Karman, Hutson, PRL 121, 163401 (2018), arXiv:1806.03608 (method); arXiv:1908.01759 (elliptical polarisation);
Dutta, Mukherjee, Hutson, arXiv:2501.03170 (`Ω` convention, basis sizes, scaling). Karman et al., PRX Quantum 6, 020358 (2025), arXiv:2501.08095 (double shielding, σ+ and π). Read as arXiv HTML (the last one in part); rates are only in their figures.

## Where (decided)

A second problem, `"microwave shielding"`, in the crate `problems/molecule_shielding` (as `custom` and `custom single l` share a crate).
It reuses `RotorRotor`, `DressedRotorRotor` and the private helpers `monomer_hamiltonian`, `symmetrised_basis`.

Not a flag of `"molecule shielding"`: there the basis states are asymptotic eigenstates, on which the channel names and `pair_energies`
(Van Vleck) rely. With microwaves the asymptotic Hamiltonian is not diagonal, and both would become conditional.

## Hamiltonian

`H = h_a + h_b + H_mw + μ²/r³ · dipole_dipole + long_range + l(l + 1)/2μ_red r²`, `h = B n² − μ F cos θ`.

Every field `i` has a polarisation, here `σ_i = +1, −1, 0` (σ+, σ−, π; axis `z`), a frequency `ω_i` and a photon factor `|N_i⟩` of its own, relative to
the `N_0` of the field and shared by both molecules:

    H_mw = Σ_i { ω_i N_i − (√3/2) Ω_i Σ_X [C^(1)_σi(r̂_X) a_i + h.c.] },   ⟨N−1|a|N⟩ = 1,   (C_σ)† = (−1)^σ C_−σ

- In general the polarisation is a real combination, `C_σ → Σ_q c_q C_q`: elliptical `σ+ cos ξ − σ− sin ξ`, tilted `π` with some `σ±`.
- The fields have different frequencies, so their relative phase does not matter. Fields of equal frequency are one field of another
  polarisation (elliptical, tilted), not two: an input error.
- `Ω = F_mw μ / √3` (`ħ = 1`), field-free. With one field a single molecule has the coupling `Ω/2` and dressed states `E_± = [−Δ ± √(Ω² + Δ²)]/2`.
  arXiv:1806.03608 writes the coupling as `Ω`, so its `Ω = 10 MHz` is `20 MHz` here.
- `ω = E(1̃, m = σ) − E(0̃, 0) + Δ`, with the energies in the static field (`2B + Δ` without it); `Δ > 0` is blue.
- With σ+ and π the near-resonant states of a molecule `|0 0⟩, |1 1⟩, |1 0⟩` have the diagonal `0, −Δ_σ, −Δ_π` and the couplings `Ω_σ/2`, `Ω_π/2`. The
  first-order dipole–dipole interaction of the upper state (squared coefficients `v_σ²`, `v_π²`) vanishes at `v_σ² = 2 v_π²`.
- No rotating-wave approximation within the kept `N_i`; `dipole_dipole` conserves every `N_i`.
- Conserved: parity of `l`, exchange symmetry and `ℳ = m_a + m_b + m_l + Σ_i σ_i N_i`. `StateSelection::projection` is `ℳ`; 0 for
  s-wave collisions of the upper states. An elliptical field conserves only the parity of `ℳ`, a tilted `π` field not even that.

## Basis

`|ñ_a m_a⟩|ñ_b m_b⟩|l m_l⟩ Π_i|N_i⟩`, symmetrised, blocked by `l`. `N_i` are factors pushed with the pair: dressing replaces only the rotations and the
exchange leaves `N_i`, so `RotorRotor::dressed`, `symmetrised` and `dipole_dipole` should work unchanged. `H_mw` is diagonal in `l`, `m_l`:
an asymptotic term. Without a static field `ñ = n`.

Kept photons (?): `0 ≥ Σ_i N_i ≥ −photons_max` and `w ≥ N_i ≥ −photons_max − w`, `w = photon_exchange`. For one field use `w = 0`. With two, states
that differ by the exchange of a σ+ and a π photon are only `Δ_σ − Δ_π` apart, and arXiv:2501.08095 finds such channels among the dominant losses
(without them the loss is orders of magnitude lower). It keeps `N_i` from −4 to 2, here `w = 2`, and only asymptotic states near the initial one.

Channels for bosons, `ℳ = 0`, one field, `N = 0, −1, −2` (prototype):

| `ñ_max` | `l_max = 0` | 6 | 12 |
|---|---|---|---|
| 1 | 7 | 93 | 183 |
| 2 | 25 | 393 | 798 |
| 3 | 61 | 1104 | 2328 |

The same with σ+ and π, `n_max = 1`, `photons_max = 2`:

| `w` | `l_max = 0` | 6 | 12 |
|---|---|---|---|
| 0 | 17 | 192 | 372 |
| 1 | 26 | 366 | 726 |
| 2 | 30 | 518 | 1058 |

Elliptical and tilted fields, `n_max = 1`, `l_max = 6`; "truncated" keeps the asymptotic states near the initial one and `4B` above it, counted from the
field-free energies:

| fields | `ℳ = 0` | even `ℳ` | all `ℳ` | `ℳ = 0` truncated | even, truncated | all, truncated |
|---|---|---|---|---|---|---|
| one | 93 | 424 | 840 | 51 | 236 | 448 |
| σ + π, `w = 1` | 366 | 1672 | 3360 | 190 | 872 | 1764 |
| σ + π, `w = 2` | 518 | 2528 | 5040 | 273 | 1340 | 2660 |

Papers: `n_max = 1`, `l_max = 6` for 1% (2018), `l_max = 12` (2025); `n_max = 2` with a static field.

Truncation, `kept_energies` (subtask 5, done): the basis states whose field-free energy `ñ_a(ñ_a + 1) + ñ_b(ñ_b + 1) + 2 Σ N_i` in units of `B` is in
the list; absent: all. `[0, 4]` is the choice of arXiv:2501.08095 for `n_max = 1`. The states at ±2 are exactly decoupled without a static field (parity of
`n_a + n_b + Σ N_i`); those at −4 are open channels with a large kinetic energy, so they also cost steps.

## Input

    problem_name: "microwave shielding",
    basis_recipe: { name: "^23Na^133Cs", s: 0, i_a: 0, i_b: 0, n_max: 1,
                    photons_max: 2, photon_exchange: 2,
                    l: { l_max_projections: 6 }, l_parity: "even", projection: 0 },
    parameters: { rot_const: [1.74, "GHz"], dipole: [4.6, "D"], red_mass: [77.9, "u"],
                  microwaves: { sigma_plus: { rabi_frequency: [10, "MHz"], detuning: [6, "MHz"] },
                                pi: { rabi_frequency: [10, "MHz"], detuning: [10, "MHz"] } },
                  electric_field: [0, "kV/cm"], long_range: ... }

- An elliptical field has an angle `ξ` in degrees (`ellipticity`, default 0, up to ±45), which can be scanned; it needs `projection_parity: "even"` in place of
  `projection` (`validate`).
- `microwaves` is a map by polarisation, so each occurs at most once; the photon factors follow from its keys. `validate` rejects no field, `n_max = 0`
  and equal frequencies: equal detunings, unless a static field splits the transitions of σ and π.
- `n_tilde_max` (default `n_max`) truncates the static dressing. `rabi_frequency` and `detuning` are `Scalar<Energy>` meaning `h · value`,
  as `rot_const`.
- Bound states are not a goal of this problem (author); the calculations are kept as they cost nothing.
- Scans: `l`, `n_max`, `photons_max`, `photon_exchange`, `electric_field`, `red_mass`, and the three parameters of a field given by its polarisation. Levels: all
  parameters except `red_mass`. Bound-state searches: `electric_field` and `red_mass` only, as the detuning and ellipticity could make the input invalid
  there, and the phase integrals are not expected to be monotonic in `Ω`.
- Terms: asymptotic `rotor_energy`, `stark`, for every field `photons_{pol}` (factor `ω_i`) and `microwave_{pol}` (factor `Ω_i`; `√3/2` is in the operator); radial `dipole_dipole`, `long_range`.
- Loss: the existing `reactive scattering scan`. Flux absorbed at `r_min` is short-range loss, `S` to other channels microwave-induced loss.

## Entrance channel

Both molecules in the upper state `|+⟩`, threshold `2E_+`, with one field the highest of the near-resonant states for every sign of `Δ`. So its index
should not change in scans of `Ω` and `Δ` while both are far below `B`. Prototype, `ℳ = 0`, `l = 0`, `σ+`: position 2, counted from 0 in
ascending energy, for `n_max` 1 and 2. First version (decided): entrance by index, channels without names.

With σ+ and π the index depends on the kept photons (position 10, 13, 14 in `l = 0` for `w` = 0, 1, 2), so it must be looked up again after changing the
basis. It was constant over `Δ_σ = 2–12 MHz` at `Ω = 10`, `Δ_π = 10 MHz`; `Δ_σ = Δ_π` was not tried, and states may cross elsewhere.

### Shielded state by name (subtask 6, agreed 2027-01-01)

Only one state of the molecules matters: both in the upper dressed state, all `N_i = 0`, in every `l`, `m_l`. Other channels keep only their index and threshold.

- The state is the product `|+⟩|+⟩|l m_l⟩`, the same for every `l`, `m_l`. Checked with numpy (NaCs, `l = 0`, `kept_energies` `[0, 4]`, `|+⟩` from all states of a
  molecule): it overlaps with one channel by above 0.99999 at `Δ_σ` = 1, 6, 9.75, 14.75 MHz with two fields, and at 6 MHz with one. Other states, at `4B` with
  `Σ N = 0`, are not such products (down to 0.41), so naming all channels was dropped.
- `|+⟩` is the upper state for every sign of `Δ`.
- At a fixed `ℳ` with circular and π fields, `m_l = ℳ` only. In elliptical fields several `m_l` of one `l` have equal thresholds and the diagonalisation mixes them;
  the products fix the states of this level.
- `|+⟩|+⟩` with exchanged photons (`N_i ≠ 0`, other `m_l`) is another state, a few MHz away, and counts as loss.

Steps in the code (agreed). The input is `{ type: "prepared", … }` with the name of the state, any string of the problem, here `shielded`:

1. One molecule: the highest eigenstate of its Hamiltonian in `|0̃ 0⟩|N = 0⟩`, `|1̃ m⟩|N_i = −1⟩`. Far states are left out (weight of the order of `(Ω/4B)²`).
2. Pair: the product for every `|l m_l⟩` in the basis, as vectors in the blocks of `l`.
3. `cc_system`: a problem can give such vectors with the numbers of their relative motion, an alternative to `ChannelStates` and `ChannelEnergies`. After the
   diagonalisation, each vector is projected on the level it overlaps with most; this projection is the channel, and the rest of the level is made orthogonal to it.
   Clear if the weight is above 1/2, which at most one level can have. Kept in `AsymptoticStates` as index, `l`, `m_l`, weight.
4. `cc_calculations`: an `Entrance` variant with optional `l`, `m_l` (lowest `l` by default); an error if the problem gives no such state or it is not clear.
   `exchange_factor` is 2 for this entrance, so `cross_sections` needs no `g`. The elastic channels are already those with the `state` of the entrance.

## Prototype (numpy, not kept)

One field, `B = 10.267 GHz`:

- 30 and 135 pair states for `n_max` 1 and 2, as in arXiv:2501.03170.
- Threshold of `|++⟩` against `2E_+`: 9.99970 and 10 MHz (`Ω = 10`, `Δ = 0`, `n_max = 1`); 99.969 and 100 (`Ω = 100`); 99.888 with
  `n_max = 2`. The rest comes from off-resonant terms and the truncation of `N`; its convergence in `photons_max` is not checked.
- `⟨++, l = 0|dipole_dipole|++, l = 2⟩ = −0.07452`; magnitude `2/(12√5) = 0.07454` from `d_eff = μ/√12` at `Δ = 0`.
- CaF, `Ω = 10 MHz`, `Δ = 0`, `l ≤ 6`: lowest adiabat of `|++⟩` relative to its threshold −0.02 MHz at 2000 bohr, +0.7 at 1000, +117 at 300: shielding.

NaCs, `Ω_σ = Ω_π = 10`, `Δ_π = 10 MHz`, `n_max = 1`:

- Coupling of `|++⟩`, `l = 0` and 2: 0.0063 at `Δ_σ = 5`, 0.0025 at 5.5, −0.0013 at 6 MHz. It vanishes between 5.5 and 6, with `v_σ² = 2 v_π²`;
  arXiv:2501.08095 gives about 6 MHz.
- Threshold of `|++⟩` at `Δ_σ = 6 MHz`: 8.4160, 8.4146, 8.4146 MHz for `w` = 0, 1, 2; `2E_+ = 8.4169`.
- Lowest adiabat of `|++⟩` relative to its threshold, `l ≤ 6`, `w = 1`, `Δ_σ = 6 MHz`: with σ+ alone −0.053 MHz at 2000 bohr, +0.036 at 1500; with both fields
  +0.0036 at 3000, +0.040 at 2000, +0.21 at 1500, no well above 1e-4 MHz at the 13 distances from 1500 to 60000 bohr.

## Results, one field

RbCs, 1 μK, `ℳ = 0`, `r_min = 100` bohr; `Ω` of the papers (half of ours). No `C₆` is needed: the papers' universal rate and `ā` are those of `μ⁴/6B` alone.

- Rates of arXiv:1806.03608 have no factor `g = 2` (its color scales: probability 1 is `πħ/μk`), those of arXiv:1908.01759 have it.
- `Ω = 20`, `Δ = 1 MHz`, `g = 1`: induced loss 1.32e-14, short range 3.9e-16 cm³/s; read from Fig. 3c: 1.24e-14 and 3.6e-16.
- `Ω = 10`, `Δ = 1 MHz`, `g = 1`: elastic cross section 3.4e-10 cm² summed over `|ℳ| ≤ 3` (half of it from `ℳ ≠ 0`); text: 3.6e-10.
- Unshielded CaF (`Ω = 0.01 MHz`, `g = 2`): 4.3e-10 cm³/s at 1 μK; the universal rate at zero energy is 5e-10.
- Convergence at `Ω = 20`, `Δ = 1`, `g = 2`, induced and short-range loss in 1e-14 and 1e-16 cm³/s: `l_max` 2: 1.49, 139; 4: 2.07, 33; 6: 2.63, 8.0; 8: 2.62, 7.8;
  12: 2.63, 8.3. `photons_max = 3` changes them by below 1% (`l_max = 4`), `n_max = 2` by 6% and 11% (only `l_max = 2` tried). `r_max` 1e4 to 6e4: below 2%.
  `r_min` moves flux between the two, the sum is constant at 70 and 100 bohr.
- Elliptical, `Ω = 10`, `Δ = 0`, `4ξ/π = 0.2`: short-range probability 7.8e-3 for `l_max = 4` and 2.0e-4 for 6, so 6 is needed: 424 channels, 750 s of one
  thread (beside a parallel run) for a point.
- The Airy propagator from 300 bohr is accurate through the avoided crossing (`Ω = 0.2`, `Δ = 1 MHz`, near 800 bohr): loss probabilities within 2e-5 of Manolopoulos
  over the whole range, which takes 220 s in place of 15 s for a point.
- Map over `Ω` and `Δ` (575 points, 21 min with 9 threads): the structure of Fig. 2 of arXiv:1806.03608. `flux_defect` is above 1e-2 at 4 points (CALC-28), but that
  of the entrance channel at most 6e-4.
- Adiabats at a fixed orientation (Fig. 3 of arXiv:1908.01759) follow from the `l = 0` to 2 block of `dipole_dipole` from `hamiltonian terms`. The
  lower panels of the paper have the thresholds of `Ω = 0.5 MHz`, not of 0.2 as in its caption.

## Results, two fields

NaCs, `Ω_σ = Ω_π = Δ_π = 10 MHz`, 100 nK, `ℳ = 0`, `g = 2`, `r_min = 250`, `r_max = 3e4` bohr, Airy `tolerance` 1e-4. "Full" has all energies, "kept" has
`kept_energies: [0, 4]`. Induced loss in 1e-15 cm³/s at `Δ_σ` = 6 / 7 MHz; the short-range loss is at most 2e-16 for `l ≤ 4` and 6:

| `l_max` | `w` | full | kept |
|---|---|---|---|
| 2 | 2 | 0.35 / 3.8 | 0.39 / 3.6 |
| 4 | 1 | 0.44 / 0.71 | |
| 4 | 2 | 45 / 35 | 44 / 34 |
| 4 | 3 | 5.4 / 5.2 | 5.1 / 5.1 |
| 4 | 4 | | 10.4 / 3.7 |
| 6 | 1 | 0.64 / 0.34 | |
| 6 | 2 | 15.7 / 3.3 | 15.3 / 3.2 |
| 6 | 3 | | 18.2 / 6.1 |
| 6 | 5 | | 19.1 / 5.3 |

- `w = 2` is not converged, `w = 3` is to 15%. `l_max` above 6 was not tried. With `l ≤ 2` the loss looks converged in `w`, but most of it is missing.
- Scattering length: 2425 and 1318 bohr (kept), 2424 and 1303 (full), for `l ≤ 6`; it changes by below 0.1% from `w = 1` to 2. At 8 MHz −3.3e3 (`l ≤ 2`).
  The hard-wall radius of arXiv:2501.08095 at the compensation is 2400 bohr. At 8 MHz it depends on the energy (−2.3e3 at 100 nK, −1.4e4 at 10 nK; `w = 0`, `l ≤ 2`).
- Tolerance 1e-5 in place of 1e-4 (`l ≤ 4`, `w = 2`): below 0.1% of the induced loss, short-range loss 2.3e-17 in place of 3.5e-17.
- CPU time for two points, full and kept: 12.2 and 2.1 min (`l ≤ 4`, `w = 2`), 44 and 6 (`l ≤ 6`, `w = 2`); kept, `l ≤ 6`: 12 for `w = 3`, 17 for 5.
- `flux_defect` (CALC-28) reached 0.15 in the full basis (`l ≤ 4`, `w = 3`, 7 MHz), 4e-5 in the kept one.
- Entrance index, constant over `Δ_σ` = 0.25–14.75 MHz: full 10, 13, 14, 14 for `w` = 0 to 3; kept 6, 8, 9, 9; one field 2 in both.
- Elliptical, one field (RbCs, `Ω = 20`, `Δ = 1 MHz`, even `ℳ`, `l ≤ 2`, 1 μK; entrance 8 full, 6 kept): short-range loss within 1% at 3° and 9°, the 200 to 500
  times smaller induced loss lower by 6% and 37%.

## Subtasks

1. `atomic_systems::microwave`: `MicrowaveField` (photon factor; `photons()`, `coupling(rotation, polarization)` of one molecule), `Polarization` (any real
   combination of σ−, π, σ+) — done.
2. Problem `"microwave shielding"`, `molecule_shielding::microwave`:
   a. input, `validate`, `build` for circular and π fields; tests against the prototype, `"molecule shielding"` at `Ω = 0` and the analytic first-order
      coupling of two fields — done;
   b. scans of `rabi_frequency`, `detuning` and `ellipticity` of a field (`{ field: "sigma_plus", value: … }`), elliptical σ± with `projection_parity`,
      CLI and schema — done. First run: CaF, σ+, `Δ = 1 MHz`, 1 μK, `l ≤ 4`, `ℳ = 0`, `r_min = 100`, `r_max = 2e4` bohr, no `C₆`: loss (inelastic + short-range)
      4.5e-11, 4.5e-13, 1.9e-13 cm³/s at `Ω` = 1, 26, 51 MHz. Not converged or compared yet: the flux defect at 51 MHz is 1.5e-5, a tenth of
      the loss probability 1.6e-4. About 20 s of CPU time for each point (60 channels, dev build).
3. One field — done for RbCs, the spin-free molecule of the papers (author: the four adiabat panels and a heatmap): `example_inputs/2RbCs`,
   `example_analysis/rbcs_2.py`; see "Results, one field". A map over `Ω` and the ellipticity (Fig. 1 of arXiv:1908.01759) waits for subtask 5.
4. Two fields: example input for NaCs, convergence in `photon_exchange`, loss and scattering length over `Δ_σ`. arXiv:2501.08095 has
   `r_min = 250`, `r_max = 60000` bohr, and slightly elliptical fields (ξ = 3°, χ = 1°) in its loss figures, so only trends compare. Circular — started: inputs `example_inputs/2NaCs` and `example_analysis/nacs_2.py` are written, with the commands in the
   README, and run on a tiny basis. The author will run the scans over `Δ_σ`; then compare with the paper.
5. Truncation of the basis to the asymptotic states near the initial one and about `4B` above it, as in arXiv:2501.08095, for elliptical σ with π and
   tilted π fields (`ℳ` not conserved at all). Check against the full basis on a case where it is affordable — done as `kept_energies`, see "Basis"
   and "Results, two fields". The input has no tilted π field yet, and elliptical σ with π was not run.
6. Shielded state by name, see "Entrance channel":
   a. `cc_system`: states given by the problem, found among the channels; tested on a toy with a degenerate level — done (`PreparedStates`);
   b. `cc_calculations`: the entrance variant, `exchange_factor`, schemas — done: `{ type: "prepared", name: "shielded", l: 0 }`, in the schemas of all problems with any
      string as the name; `coupled_chan_py` reads `exchange_factor` also without names;
   c. `microwave shielding`: the vectors; tests against the known indices, and of elliptical fields with several `m_l`; example inputs — done: same channel and results as by index
      for all points of the RbCs map (`l = 0`) and the NaCs inputs (`l = 0`, one also with `l ≤ 2`).

Later: spins (RM-4), Van Vleck term
(degenerate groups of states instead of `van_vleck_in_eigenbases` with product energies).
