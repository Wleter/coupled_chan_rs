# coupled_chan_rs

Rust workspace for numerical coupled-channel calculations. Crate overview and per-crate
descriptions live in `.claude/context/` — read `workspace.md` there before touching code.

## Repository layout

- Code lives in `coupled_chan_rs`. `CLAUDE.md` and `.claude/` are not part of that repo: they
  are symlinks to the worktree `../coupled_chan_rs_claude`, which has the orphan branch
  `claude_config` checked out, and are gitignored in the code repo.
- Keep the two histories separate: commit code changes in `coupled_chan_rs`, and changes to
  context, skills or this file in `coupled_chan_rs_claude`. Never mix them in one commit.
- Commit hashes recorded in `.claude/context/` (sync markers, todo entries) always refer to the
  code repo (`git -C <path to coupled_chan_rs> rev-parse --short HEAD`), never to
  `claude_config`.

## Ground rules

- Good engineering practice comes before speed or volume. Every change is reviewed by the
  author, so produce code a careful human would be happy to maintain.
- Match the existing style of the surrounding code; follow standard Rust API guidelines and
  idioms. Keep things DRY — search for an existing helper before writing a new one.
- If a request is underspecified, ask focused questions before doing anything.
- Do not generate large amounts of code in one go. Split big tasks into subtasks, agree on the
  split, and do them one at a time.
- After changing Rust code: `cargo +nightly fmt --all` (rustfmt.toml uses nightly options),
  then `cargo check`/`cargo test` for the affected crates, then update `.claude/context/`.
- Known problems are tracked in `.claude/context/todo_list.md`. Check it before working on an
  area; record any possible logic/numerical error, unsoundness or style issue you encounter
  there (not missing docs, for now); remove entries your changes fix.
- Do not commit, push, or switch branches unless asked.

Detailed procedures for validation, documentation, implementation and context maintenance are
in the `rust-dev-workflow` skill (`.claude/skills/rust-dev-workflow/`).
