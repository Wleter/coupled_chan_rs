<!-- synced: ee97779 -->
# coupled_chan

Multi-channel collision physics on top of `cc_propagator::multi_channel`: radial couplings
(`RCoupling`), channel asymptotes and centrifugal terms combined into the propagators' `W(r)`
(`CollisionWMatrix`), and S-matrix extraction including closed channels. Re-exports
`cc_propagator`, `multi_channel`, `single_chan` and all `single_chan::interaction` items, so
higher crates use it as their propagation entry point.

**Depends on (internal):** `cc_propagator[multi_channel]`, `single_chan`,
`cc_matrix_utils[faer]` (`diagonalize`), `cc_math_utils` (Riccati–Bessel), `cc_qol_utils`
(`Pair`, `Composite`) · **Used by:** `cc_system`, `atomic_systems`, `cc_calculations`,
`cc_problems`, `coupled_chan_cli`.

External: `faer`, `num-complex`.

## Files

### `src/lib.rs`
- Re-exports (see above).
- `transform(m, u)` / `transform_rev(m, u)` (fns) — `U M Uᵀ` / `Uᵀ M U` on `Matrix`
  (allocating).

### `src/coupling.rs`
Channel couplings, asymptotes and the collision `W` matrix.
- `CollisionParams { mass, energy, entrance }` — reduced mass, collision energy above the
  entrance threshold, entrance channel index.
- `RCoupling` (trait) — `value_inplace_add(r, &mut Matrix)`, `size()`, `asymptote_dep()`;
  provided `value_inplace` (zero then add), `value(r)` (allocating), `adiabats(r)` (sorted
  eigenvalues, allocating).
- `DynRCoupling` — `Arc<dyn RCoupling + Send + Sync>`.
- `Levels { l, asymptote }` — per-channel partial wave and threshold energy; `as_matrix()`
  (diagonal thresholds).
- `AngularBlocks { l, blocks }` — block-diagonal asymptotic Hamiltonian, one block per `l`:
  `size`, `scale`, `transform` (block-wise `T B Tᵀ`, asserts equal `l`), `diagonalized()` →
  `(Levels, eigenvector matrix)` (block-wise `diagonalize`), `as_matrix()`; `Add`, `AddAssign`,
  `Sum` (asserting matching `l`).
- `Asymptote` — levels, optional basis transformation, collision params, total `energy` (entrance
  threshold + collision energy), asymptotic channel matrix and centrifugal term. Constructors:
  `new_diagonal(levels, params)` (no transformation), `new_angular_blocks(blocks, params)`
  (diagonalises the blocks; channel matrix stays in the original basis),
  `new_general(levels, transformation, params)` (channel matrix `U diag Uᵀ`). Setters for
  energy/entrance/mass keep `energy` consistent; `transformation()` maps the propagation basis
  to the asymptotic eigenbasis via `transform_rev`.
- `RedMultiCentrifugal` — mask with `l(l+1)` on the diagonal (transformed for `new_general`);
  `value_inplace_add/sub(r, …)` add/subtract `mask / r²`.
- `CollisionWMatrix<P: RCoupling> { coupling, asymptote }` — `WMatrix` impl:
  `W(r) = 2m (E·1 - (V(r) + asymptote channels)) - l(l+1)/r²`. `new` asserts matching sizes
  unless the coupling has size 0; `size()` is the coupling's size.

### `src/coupling/composite.rs`, `diagonal.rs`, `masked.rs`, `pair.rs`
- `impl RCoupling for Composite<P>` — sum of components; `size` asserts equal sizes (0 if empty).
  `asymptote_dep` is `todo!()`.
- `Diagonal<P: Interaction>` — one interaction per channel on the diagonal; asserts the target
  matrix size. `asymptote_dep` is `todo!()`.
- `Masked<P: Interaction> { interaction, masking }` — `V(r) · masking`; asymptote of the
  interaction.
- `impl RCoupling for Pair<P, C>` — sum; `size` asserts equal sizes; slower asymptote.

### `src/s_matrix.rs`
- `SMatrix` — open-channel S-matrix (`Mat<c64>`), open-channel momenta and the entrance index
  among open channels.
  - `from_log_deriv(sol, w_matrix)` / `from_ratio(sol, w_matrix)` — transform the solution to
    the asymptotic eigenbasis, match open channels to `ĵ_l/√k`, `n̂_l/√k` and closed channels to
    modified Riccati–Bessel `I`/`K` (log-derivatives or ratios), solve for the full `K` matrix,
    take its open–open block and form `S = (1 - iK)⁻¹ (1 + iK)`. Panic if the entrance channel
    is closed. The two functions duplicate the open/closed bookkeeping.
  - Accessors: `s_matrix`, `entrance_number`, `entrance_momentum`, `momenta`.
  - Observables (single partial wave, `π/k²` prefactor): `scattering_length[_in]`,
    `scattering_lengths`, `elastic_cross_sect`, `inelastic_cross_sect[_to]`,
    `cross_sect(in, out)` (uses element `(in, out)`), `cross_sects_entrance`, `cross_sects`.

## Conventions and invariants

- Channel energies: thresholds come from `Levels::asymptote`; a channel is open when its
  threshold is below `Asymptote::energy`. Momenta are `sqrt(2m |E - threshold|)`.
- The propagation basis may differ from the asymptotic eigenbasis; `Asymptote::transformation`
  (columns = eigenvectors) connects them and is applied only at S-matrix extraction.
- Same unit and Riccati–Bessel conventions as `single_chan` (`ħ = 1`, `n̂_l = -x y_l`).
