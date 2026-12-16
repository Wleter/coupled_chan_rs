<!-- synced: ee97779 -->
# benches

Workspace member holding `diol` benchmarks; `src/lib.rs` is empty. Run with `cargo bench -p benches`.

**Depends on (internal):** `hilbert_space[faer]`, `spin_algebra` · **Used by:** —

External: `diol` (harness; `eyre::Result` comes through its prelude).

## Files

### `benches/operator_creation.rs` (`harness = false`)
- `dynamic_operator(size)` — `s2·s4` via `operator_mel!` on a 4-spin basis filtered to `ΣM = 0`.
- `manual_operator(size)` — the same matrix built by hand with `Mat::from_fn`.
