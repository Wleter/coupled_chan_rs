# Context directory format

```
.claude/context/
├── workspace.md          # overview of all crates and how they depend on each other
├── todo_list.md          # index of known issues by ID (format defined in the file)
├── todo_details.md       # one line per ID with the full description; look up by ID only
├── cc_propagator.md      # one file per crate, named exactly like the crate directory
├── hilbert_space.md
└── ...
```

Every file starts with a sync marker so staleness can be detected with
`git log --oneline <hash>..HEAD -- <crate path>`:

```
<!-- synced: <short commit hash> -->
```

The hash is a commit of the code repo (`coupled_chan_rs`), not of the `claude_config` branch
these files are tracked on. Update it whenever you bring the file up to date with the code.

## workspace.md template

```markdown
<!-- synced: abc1234 -->
# Workspace overview

<2–4 sentences: what the project computes and the main flow from problem definition to result.>

## Crates

| Crate | Path | Purpose |
|-------|------|---------|
| cc_propagator | crates/cc_propagator | <one line> |
| ... | | |

## Dependency layers

<Crates grouped bottom-up (utilities → algebra/spaces → propagation → problems → applications),
with internal dependencies listed per crate.>

## Cross-cutting conventions

<Units, error-handling approach, generic patterns, feature flags, things that apply everywhere.>
```

## <crate>.md template

```markdown
<!-- synced: abc1234 -->
# <crate name>

<What the crate is for, in 2–3 sentences. Main entry points.>

**Depends on (internal):** <crates> · **Used by:** <crates>

## Files

### `src/lib.rs`
<One line on the role of the file.>
- `Propagator<R>` (trait) — <one-line purpose>
- `Direction` (enum) — <one-line purpose>

### `src/step_strategy.rs`
...

## Conventions and invariants

<Non-obvious things a contributor must know: units, sign conventions, ordering assumptions,
which representation is used where, known limitations or TODOs.>
```

Guidelines:
- List public items and important private ones; skip trivial helpers and std-trait impls.
- One line per item. If it needs more, the explanation belongs in rustdoc, not here.
- Describe what the code does now, verified by reading it — not what names suggest.
- Refer to code by item name, not line number.
- Crate files describe structure; bugs and issues go to the todo list, not here. A
  structural fact (e.g. "module gated behind an unused feature") may appear in both.
