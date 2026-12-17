<!-- synced: 1b535d9 -->
# benches

Workspace member holding `diol` benchmarks; `src/lib.rs` is empty. Run with `cargo bench -p benches`.

**Depends on (internal):** `hilbert_space[faer]`, `spin_algebra`, `cc_propagator[multi_channel]` · **Used by:** —

External: `diol` (harness; `eyre::Result` comes through its prelude), `faer`.

## Files

### `benches/operator_creation.rs` (`harness = false`)
- `dynamic_operator(size)` — `s2·s4` via `operator_mel!` on a 4-spin basis filtered to `ΣM = 0`.
- `manual_operator(size)` — the same matrix built by hand with `Mat::from_fn`.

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
