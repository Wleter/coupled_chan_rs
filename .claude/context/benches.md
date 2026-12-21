<!-- synced: 96a6f05 -->
# benches

Workspace member holding `diol` benchmarks; `src/lib.rs` is empty. Run with `cargo bench -p benches`.

**Depends on (internal):** `hilbert_space`, `spin_algebra`, `cc_propagator[multi_channel]` · **Used by:** —

External: `diol` (harness; `eyre::Result` comes through its prelude), `faer`.

## Files

### `benches/operator_creation.rs` (`harness = false`)
- `dynamic_operator(size)` — `s2·s4` as `factor_mel!` + `assemble` on a 4-spin `select_unblocked`
  basis with `ΣM = 0` (operator construction is inside the timed `build`).
- Old `operator_mel!` vs ported (RM-1 6f-iv), median, doubled spin 2/4/8/16: 0.81 µs / 7.35 µs /
  147 µs / 33.7 ms → 1.91 µs / 11.1 µs / 111 µs / 34.5 ms; `manual` 0.21 µs / 2.9 µs / 80 µs /
  32–33 ms.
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
