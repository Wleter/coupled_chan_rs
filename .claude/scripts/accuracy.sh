#!/usr/bin/env bash
# Prints the accuracy tables of the propagators against analytic solutions.
#
# Usage: .claude/scripts/accuracy.sh [--dir <workspace>] [--baseline <workspace>]
#
# Runs the ignored `accuracy_table` tests of `cc_propagator` in release mode (~15 s after the
# build): typical and worst errors for a grid of step settings, for every single- and multi-channel
# propagator. The output is deterministic and has no timings, so two runs can be compared.
#
# `--dir` selects the workspace (default: the current directory). With `--baseline`, e.g. the
# testing worktree at an older commit, prints only the rows that differ, `-` for the baseline and
# `+` for `--dir`. Exits with 1 if a run fails or has no tables, 2 on wrong usage.
#
# Without `cargo` on PATH the script re-runs itself in a nix shell (see `ensure_cargo.sh`).

set -uo pipefail

usage() {
    echo "usage: $0 [--dir <workspace>] [--baseline <workspace>]" >&2
    exit 2
}

source "$(dirname "${BASH_SOURCE[0]}")/ensure_cargo.sh"

dir=$PWD
baseline=
while (($#)); do
    (($# >= 2)) || usage
    case $1 in
        --dir) dir=$2 ;;
        --baseline) baseline=$2 ;;
        *) usage ;;
    esac
    shift 2
done

# Prints the tables of the workspace `$1`, without the test harness output.
tables() {
    local out
    if ! out=$(cd "$1" && cargo test -q -p cc_propagator --release --all-features --lib accuracy_table -- \
        --ignored --nocapture --test-threads=1); then
        echo "accuracy_table failed in $1" >&2
        echo "$out" >&2
        return 1
    fi
    if ! grep -vE '^(running [0-9]+ tests?|test result:.*|\.+)$' <<<"$out" | grep .; then
        echo "no accuracy tables in $1 (commit without accuracy_table?)" >&2
        return 1
    fi
}

current=$(tables "$dir") || exit 1
if [[ -z $baseline ]]; then
    echo "$current"
    exit 0
fi

old=$(tables "$baseline") || exit 1
if [[ $old == "$current" ]]; then
    echo "no differences"
else
    # the context is the whole table, of which only the titles and the changed rows are kept
    diff -U 100000 <(echo "$old") <(echo "$current") | tail -n +4 | grep -E '^[-+]|channel, '
fi
exit 0
