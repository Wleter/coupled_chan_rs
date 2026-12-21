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
- `../coupled_chan_rs_testing` (a worktree of the code repo with a detached `HEAD`) is the
  place for experiments and comparisons with older code: check out the baseline commit there,
  run, then discard local changes. Don't create scratch crates or copies elsewhere (e.g. `/tmp`); ask if it
  doesn't fit the need.

## Ground rules

- Good engineering practice comes before speed or volume. Every change is reviewed by the
  author, so produce code a careful human would be happy to maintain.
- Match the existing style of the surrounding code; follow standard Rust API guidelines and
  idioms. Keep things DRY — search for an existing helper before writing a new one.
- If a request is underspecified, ask focused questions before doing anything.
- Do not generate large amounts of code in one go. Split big tasks into subtasks, agree on the
  split, and do them one at a time.
- After changing Rust code: `.claude/scripts/verify.sh <crate>...` (nightly fmt, tests for all
  feature sets, clippy; compact output), then update `.claude/context/`.
- Known problems are tracked by ID: index in `.claude/context/todo_list.md`, one full
  description per line in `todo_details.md` (look up by ID, don't read it whole). Check the
  index before working on an area; record any possible logic/numerical error, unsoundness or
  style issue you encounter (not missing docs, for now); remove entries your changes fix.
- Planned work is indexed in `.claude/context/roadmap.md`, with one file per designed plan in
  `.claude/context/plans/`. Before working on a plan, read its file and keep its subtask status
  up to date.
- Refer to code by file and item name, not line numbers, in anything that persists (context,
  todo entries).
- Report any loss of accuracy a change causes, with numbers; never loosen a test tolerance
  silently.
- Be economical with tokens. Where Read/Edit/Write would cost more, use cheaper tools:
  targeted `grep`, partial reads, `git` (`git mv`, `git diff --stat`, `git show <rev>:<path>`),
  and for mechanical edits across files (path renames, import updates) `sed` or a short
  script, then show the result with `git diff`. Use Edit/Write for edits that need judgement.
  Noisier tool output is acceptable if it saves tokens overall.
- Do not commit, push, or switch branches unless asked. After the summary of finished work,
  ask whether to commit (with a proposed message); the author reviews first. If uncommitted
  work gets in the way of the next step, say that a commit would help instead of working
  around it (no `git stash`).
- If permissions or tooling block a clean way to do something, raise it as a question.

Detailed procedures for validation, documentation, implementation and context maintenance are
in the `rust-dev-workflow` skill (`.claude/skills/rust-dev-workflow/`).
