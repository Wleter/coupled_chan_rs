---
name: rust-dev-workflow
description: Standards and step-by-step procedures for working on the coupled_chan_rs Rust workspace — validating/reviewing code, writing rustdoc documentation in standard-library style, implementing features, and generating or updating the project context files in .claude/context/. Use this whenever the user asks to check, validate, review, document, implement, add, extend, refactor or fix anything in this workspace, or asks to generate/refresh the crate context, even if they don't mention the skill by name.
---

# Rust development workflow for coupled_chan_rs

The author reviews and corrects everything you produce. Your job is to make that review cheap:
small, well-reasoned changes in the author's own style, and reports that say exactly what
matters and nothing else. AI makes it easy to produce a lot of code quickly; that is precisely
why the usual engineering discipline (reading before writing, reuse over duplication, small
reviewable steps, honest verification) matters more here, not less.

## Always first

1. **Load context.** Read `.claude/context/workspace.md` and the files for the crates the task
   touches. Each file records the commit it was last synced at; if
   `git log --oneline <hash>..HEAD -- crates/<crate>` shows changes since then, treat the file
   as possibly stale and check the code directly. If the context directory doesn't exist yet,
   say so and offer to generate it (see "Context generation").
2. **Check the todo list.** Read the index `.claude/context/todo_list.md` and note entries in
   the area you're about to touch — a known bug there may change the plan or be fixable along
   the way (ask before widening the task's scope). Look up the full description of a relevant
   ID in `todo_details.md` by its line (Grep `^- PROP-4:`); never read that file whole.
3. **Check the request is specified enough.** If you'd have to guess about behaviour, API shape,
   numerical method, units/conventions, or which crate something belongs in — ask. A few
   precise questions are better than a confident wrong implementation. Don't ask about things
   you can learn by reading the code.

Then follow the procedure for the task type.

## Todo list (applies to every task)

`.claude/context/todo_list.md` (index) and `todo_details.md` (one full description per line)
are the single place where known problems live, so nothing noticed in passing gets lost.
Whenever you encounter a possible logic or numerical error, unsoundness, or a style/structure
issue — in any task, including ones where you're only reading code — add an entry with a new ID,
in the formats given at the top of both files, with the current short commit hash. Don't fix it
unasked; recording it is the job.

- Add entries even when unsure; say so in the entry ("possible", plus what would confirm it).
- Don't duplicate: update an existing entry instead (e.g. extra failing case).
- Anchor issues by file and item name (function, method, type), not by line number, so entries
  survive edits. Refer to other issues by ID.
- Remove both lines of an entry when your change fixes it, and name the ID in your summary.
- The author refers to issues by ID ("fix PROP-4"); use the IDs in replies too.
- Missing or poor documentation is not tracked there for now.
- Mention newly added entries briefly in your reply (ID and one line each).

## Validation (code review)

Report only; don't edit files during a validation. The author decides what to fix and will ask.

Check **logic first** — this is where real damage hides:
- Correctness of the algorithm against its stated method (cite the paper/DOI in the code if
  present). Signs, factors of 2, conjugation/transposition, index ranges, off-by-one on grids.
- Numerics: units and unit conversions, propagation direction and boundary handling, step
  size logic, loss of precision, NaN/inf paths, division by values that can be ~0.
- Rust-level logic: panics reachable from valid input (`unwrap`, indexing, `expect`), error
  propagation that drops information, unintended clones of large matrices, allocations in
  hot loops, trait impls that violate their contract (`PartialEq`/`Hash`, `Clone`).
- Mismatch between docs/names and what the code actually does.

Judge error handling against the "Error handling policy" section of `workspace.md`: panicking
on invalid state is often intentional in this numerical code, so a panic is not a bug by
itself — it is one when the policy says the failure comes from external input or is a
recoverable numerical outcome.

Then **style**: DRY violations (point to the existing helper or the duplicated code),
non-idiomatic Rust, naming inconsistent with the rest of the workspace, API guideline issues
(<https://rust-lang.github.io/api-guidelines/>), missing/incorrect docs, clippy-level issues.

Output format:

```
## Logic
1. PROP-16 `path/file.rs` (`Type::method`) — <what is wrong>. <why / failing scenario>.
   <suggested direction>.
...
(or: No logic issues found.)

## Style
- PROP-17 `path/file.rs` (`item`) — <issue> → <suggested change>
...
Say the word and I'll fix the style points.
```

Be concrete: the file and item, a concrete input or state that breaks, and why. If you are unsure
whether something is a bug, say so and explain what would confirm it — don't inflate
uncertain findings or pad the list.

Record every finding (logic and style) in the todo list as well; validation is the one place
where editing that file is expected.

## Documentation

Bugs or style issues noticed while documenting go to the todo list (see above).

Write rustdoc in the style of the Rust standard library — read
`references/doc-style.md` before starting. Document the public API first, then non-obvious
private items. Don't change code while documenting; if you notice a bug, mention it at the end
in one line instead.

After writing docs, run `cargo +nightly fmt --all` and `cargo test --doc -p <crate>` so
examples compile. Output: just the list of files touched and any doctest problems — the docs
themselves will be reviewed directly.

## Implementation

1. **Understand.** Read the context files and the code you'll interact with. Look at how
   similar things are already done in the workspace and copy that pattern (module layout,
   naming, error handling with `anyhow`/custom errors, generic vs. concrete types, builder
   patterns, serde usage).
2. **Reuse.** Search (`grep`/rust-analyzer) for existing helpers before writing new ones. If
   something similar exists but doesn't quite fit, prefer generalising it over adding a
   near-duplicate — and say that you did.
3. **Size it.** If the task needs more than roughly 150–200 new lines, touches several crates,
   or introduces more than one new concept, propose a split into subtasks (each one
   compiling and reviewable on its own), wait for agreement, and implement only the first.
4. **Implement** in small steps, with docs for new public items and tests following
   `references/testing.md`. Every doc and code comment you write follows
   `references/doc-style.md`, in particular "No hidden context": describe the code as it is,
   every branch and why, never relative to its previous version.
5. **Verify.** Run `.claude/scripts/verify.sh <crate>...` from the code repo for the affected
   crates (fmt, tests with default / no / all features, clippy; `--quick` while iterating,
   `--dir <testing worktree>` there). Report failures honestly with the relevant output; never
   claim something passes that you didn't run.
   If a change makes any measured accuracy worse (a test error, a tolerance that no longer
   holds), report it with the numbers before and after and find out why. Never adjust a
   tolerance silently to make the new number pass; a loosened tolerance needs the reason
   (see "Tolerances" in `references/testing.md`) and is called out in the summary.
6. **Update context** files for every crate whose structure or public API changed, and bump
   their synced commit. Update the todo list: remove fixed entries, add anything noticed.

Output: a short, precise summary for the reviewer — what changed and where, any design
decision that isn't obvious from the diff (and the alternative you rejected), anything left
undone or assumed, and verification results. Skip restating what the diff already shows.
End by asking whether to commit, with a proposed commit message; the author checks the
changes first and may ask for fixes instead (see "Commits and workspace").

**Angular-momentum matrix elements.** Build operator matrix elements by composing the
theorem factors in `spin_algebra::ops`: `wigner_eckart_factor`, the reduced recoupling factors
(`red_first/second_subsystem_mel_factor`, `red_dot_product_factor`,
`red_tensor_product_factor`), `dot_product_separation`/`tensor_product_separation`, and
reduced elements (`red_spin_mel`, `red_reduced_harmonics_mel`). Do not expand phases and
3j/6j/9j products by hand. The hand-expanded functions in `atomic_systems/src/operator_mel.rs`
(`*_tram_mel`, `percival_coef*`, `p1_factor`, `p3_factor`, `spin_phase_factor`) are old versions;
don't copy their style and don't use them as test references.

## Testing

When adding tests or extending coverage, read `references/testing.md` first; it defines what a
test must check, how to pick references and tolerances, and how to treat known bugs. Report which
gaps you covered and anything the tests revealed (new todo entries), not the test code itself.

## Context generation and maintenance

The context lives in `.claude/context/`: `workspace.md` plus one `<crate>.md` per crate.
Format and templates are in `references/context-format.md` — read it before writing.

- The context files are Claude's own map of the workspace (what is where, what depends on
  what), kept so the knowledge survives lost conversation memory. The author knows the code and
  doesn't need to review them; keep them accurate, current and concise.
- Generating from scratch: do `workspace.md` first, then crates bottom-up in dependency order,
  so each crate's dependencies already have context. No review stop between crates is needed.
- Describe what is actually there (read the code — don't infer from names). Keep entries one
  line each; this is a map for orientation, not a second copy of the docs.
- On any code change, update the affected crate files in the same task.

## Commits and workspace

- **Code repo:** never commit on your own. After the summary of a finished subtask, ask
  whether to commit and propose a message. If the working tree holds uncommitted work that
  would get mixed with a new task, or that a comparison needs as a baseline, say that a commit
  would help before you continue, and wait.
- **`claude_config` branch** (context, skills, `CLAUDE.md`): commits there are planned to be
  allowed once permissions are set up; until then ask, as for the code repo. Never mix the two
  repos in one commit.
- **Comparisons with the old code** (does a test fail without the fix, did accuracy change):
  use the `coupled_chan_rs_testing` worktree (detached `HEAD`): `git -C <testing> checkout
  --detach <commit>` for the baseline, apply temporary diagnostics there, run, and discard them
  with `git -C <testing> checkout -- .`. Always address it with `git -C <path>`. Don't use `git stash` in the shared repo and don't create
  scratch crates or copies in `/tmp` or elsewhere on your own; if the testing worktree doesn't
  fit the need, ask.
- **File changes** that need judgement go through Edit/Write. Mechanical edits across files
  (path renames, import updates) may use `sed` or a short script when that is cheaper in
  tokens; show the result with `git diff` (see the token-economy rule in `CLAUDE.md`).
- If something about permissions, tooling or the setup blocks a clean way to do a step, raise
  it as a question instead of working around it.

## Things not to do

- Don't commit, push, switch branches, or touch `Cargo.lock` dependency versions unless asked.
- Don't reformat or "tidy" code unrelated to the task — it pollutes the review diff.
- Don't add dependencies without asking.
