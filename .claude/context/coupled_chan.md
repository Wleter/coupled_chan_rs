<!-- synced: 1d41a96 -->
# coupled_chan

Multi-channel collision physics on top of `cc_propagator::multi_channel`: radial couplings
(`RCoupling`), channel asymptotes and centrifugal terms combined into `W(r)`
(`CollisionWMatrix`), and S-matrix extraction including closed channels. Re-exports
`cc_propagator`, `multi_channel`, `single_chan` and `single_chan::interaction` items; higher
crates use it as their propagation entry point.

**Depends on (internal):** `cc_propagator[multi_channel]`, `single_chan`,
`cc_matrix_utils[faer]` (`diagonalize`), `cc_math_utils` (Riccati–Bessel) ·
**Used by:** `cc_system`, `atomic_systems`, `cc_calculations`,
`problems/*` (through `coupled_chan_rs`), `coupled_chan_cli`.

External: `faer`, `num-complex`.

## Files

### `src/lib.rs`
- Modules `asymptotic`, `bound`, `coupling`, `s_matrix`; re-exports (see above).
- `transform(m, u)` / `transform_rev(m, u)` (fns) — `U M Uᵀ` / `Uᵀ M U`, allocating (CC-4).

### `src/asymptotic.rs`
- `AsymptoticChannel { index, state, l, threshold, momentum, is_open }` — `free_with_derivative(r)`,
  `free_at_two_points(r_prev, r)` → `FreeSolutions { regular, irregular }` (pairs of numbers; flux-normalised
  Riccati–Bessel if open, scaled modified ones if closed).
- `AsymptoticChannels` — `new(&Asymptote)`, derefs to the slice of all channels; `open()` (indices),
  `open_channels()`, `open_entrance()` (panics if closed), `open_block(mat)`. `state` is that of
  `Asymptote::states`. `level_numbers(thresholds)` numbers the distinct ones from the lowest (equal within 1e-12 of the largest absolute one). Also used by reactive
  scattering in `cc_calculations`.

### `src/bound.rs`
- Re-exports the shared `single_chan::bound` items (search, `BoundRegion`, `InvalidRegion`, `WaveFunction`); not the single-channel `BoundSetup`.
- `MultiChanMismatch` — ascending eigenvalues of `Y_out - Y_in` at `r_match`, `propagated_nodes`; `Mismatch` with `nodes = propagated + #negative`, root value = eigenvalue `target - propagated` (`None` out of range); private `eigen_index`.
- `BoundSetup<P> { region, outwards, inwards }` — `new`, `region`; for `P: multi_channel::LogDerivMethod`: `mismatch(w)`, `wave_function(w, target) -> Option<WaveFunction<Vec<f64>>>` (eigenvector of the target's eigenvalue at `r_match`, normalised), private `propagate`.

### `src/coupling.rs`
- `CollisionParams { mass, energy, entrance }` — reduced mass, energy above entrance threshold, entrance index.
- `RCoupling` (trait) — `value_inplace_add`, `size`, `asymptote_dep`; provided `value_inplace`, `value`, `adiabats`.
- `DynRCoupling` — `Arc<dyn RCoupling + Send + Sync>`.
- `Levels { l, asymptote }` — per-channel partial wave and threshold.
- `AngularBlocks { l, blocks }` — block-diagonal asymptotic Hamiltonian; `diagonalized()` → `(Levels, eigenvectors)`, `eigenstates()` → `Eigenstates`; `Add`/`Sum`.
- `Eigenstates { levels, transformation, states }` — asymptotic channels; `states` by `level_numbers` or given by the system (named channels).
- `Asymptote` — levels, optional basis transformation, collision params, total energy; `new_diagonal`, `new_angular_blocks`, `new_eigenstates(blocks, eigenstates, params)`, `new_general`; `states()`.
- `RedMultiCentrifugal` — `l(l+1)` mask added/subtracted as `mask / r²`.
- `CollisionWMatrix<P> { coupling, asymptote }` — `WMatrix` impl, `W = 2m(E − V − asymptote) − l(l+1)/r²`; size of the asymptote, a coupling of size 0 (empty `Composite`) means none.

### `src/coupling/{composite,diagonal,masked,pair}.rs`
- `RCoupling` for `Composite<P>` (sum) and `Pair<P, C>` (sum, slower asymptote).
- `Diagonal<P: Interaction>` — one interaction per diagonal channel.
- `Masked<P: Interaction> { interaction, masking }` — `V(r) · masking`.
- `asymptote_dep` is `todo!()` for `Composite` and `Diagonal` (CC-2).

### `src/s_matrix.rs`
- `SMatrix` — open-channel S-matrix (`S_ij` from `j` to `i`), `channels()`, entrance index among open
  channels, optional block `S_0` into the channels open at short range (`with_short_range`,
  `short_range`; its transpose is the reverse process) and `S_00` between these channels
  (`with_short_range_reflection`, `short_range_reflection`; gives the results of a partial absorption), `reactive_probability(j) = Σ_i |S_0,ij|²`.
- `PartialProbabilities { channel, elastic, inelastic, reactive }` — for a collision starting in one
  channel; elastic = all channels of the same state. `probabilities_from(j)`,
  `entrance_probabilities()` (every partial wave of the entrance state), `flux_defect()`.
- `from_log_deriv` / `from_ratio` — only the matched pair of numbers differs; both call the private
  `from_matching`, which matches to the free solutions in the asymptotic eigenbasis,
  `S = (1 − iK)⁻¹(1 + iK)`. Tested with waves of a known `K` (open `l = 0, 1`, one closed channel, rotated basis).
- Single pairs of channels: `scattering_length*`, `cross_sect*`.

## Conventions and invariants

- A channel is open when its `Levels::asymptote` threshold is below `Asymptote::energy`;
  momenta are `sqrt(2m |E − threshold|)`.
- The propagation basis may differ from the asymptotic eigenbasis; `Asymptote::transformation`
  (columns = eigenvectors) connects them and is applied only at S-matrix extraction.
- Same unit and Riccati–Bessel conventions as `single_chan` (`ħ = 1`, `n̂_l = −x y_l`).
