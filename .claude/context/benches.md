<!-- synced: 1cdeb89 -->
# benches

Workspace member holding `diol` benchmarks; `src/lib.rs` is empty. Run with `cargo bench -p benches`.

**Depends on (internal):** `hilbert_space`, `spin_algebra`, `cc_propagator[multi_channel]` · **Used by:** —

External: `diol` (harness; `eyre::Result` comes through its prelude), `faer`.

## Files

### `benches/operator_creation.rs` (`harness = false`)
- `dynamic_operator(size)` — `s2·s4` as `factor_mel!` + `assemble` on a 4-spin `select_unblocked`
  basis with `ΣM = 0` (operator construction is inside the timed `build`).
- `manual_operator(size)` — the same matrix built by hand with `Mat::from_fn`.

### `benches/nested_factor.rs` (`harness = false`)
`DressedRotor` (rotor in field eigenstates, `l`, spin 1/2): `FactorSpace::replaced` (`*_nested`) against
`FactorTransform` (`*_transformed`), for `n · l` as one part and `n_z l_z` as a product; `main` checks that
both matrices agree. Goes away or loses the comparison with the old transforms (RM-12, subtask 5).

### `benches/single_channel_propagators.rs` (`harness = false`)
Numerov, log-derivative and Airy in a Lennard-Jones `W`; construction and `propagate_to`.
- `*_fixed(steps)` — fixed number of steps: cost per step.
- `*_adaptive(wave_ratio | tolerance)` — whole propagation with `LocalWavelength` /
  `ErrorEstimated` steps: depends also on the number of steps chosen.

### `benches/multi_channel_propagators.rs` (`harness = false`)
All five multi-channel propagators against the number of channels, in `CoupledLennardJones`
(thresholds, `r^-6` coupling); one group with fixed, one with adaptive steps. Sets faer's global
parallelism to `Seq`, as `coupled_chan_cli` does.

### `benches/common/mod.rs`
Shared by the propagator benches: `bench_propagation` (construction and `propagate_to`, generic over
`Propagator<R>`), `LennardJones`, `boundary`, `R_START`, adaptive step strategies.
