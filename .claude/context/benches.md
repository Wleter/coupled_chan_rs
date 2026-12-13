<!-- synced: ee97779 -->
# benches

Workspace member holding `diol` benchmarks; `src/lib.rs` is empty.

**Depends on (internal):** `hilbert_space[faer]`, `spin_algebra` · **Used by:** —

External: `diol` (harness; `eyre::Result` comes through its prelude).

## Files

### `benches/operator_creation.rs` (`[[bench]] operator_creation`, `harness = false`)
- `dynamic_operator(size)` — builds `s2·s4` with `operator_mel!` on a 4-spin basis filtered to
  `ΣM = 0`.
- `manual_operator(size)` — the same matrix by hand with `Mat::from_fn` over explicit `m`
  tuples.
- Sizes are doubled spins `2, 4, 8, 16`. Run with `cargo bench -p benches`.
