#!/usr/bin/env bash
# Verifies crates of the coupled_chan_rs workspace with compact output.
#
# Usage: .claude/scripts/verify.sh [--dir <workspace>] [--quick] [--no-clippy] <crate>... | --workspace
#
# Runs `cargo +nightly fmt --all` once, then for each crate `cargo test` with the default
# features, `--no-default-features` and `--all-features` (only the default with `--quick`), and
# `cargo clippy --all-targets --all-features` (skipped with `--no-clippy`). Prints one line per
# passing step, and the output without build progress for failing steps and clippy warnings.
# At the end deletes the builds in `target/debug` that no cargo command has used for 2 days.
# Exits with 1 if any step fails, 2 on wrong usage.
#
# `--dir` selects the workspace (default: the current directory), e.g. the testing worktree.
# Without `cargo` on PATH the script re-runs itself in a nix shell (see `ensure_cargo.sh`).

set -uo pipefail

usage() {
    echo "usage: $0 [--dir <workspace>] [--quick] [--no-clippy] <crate>... | --workspace" >&2
    exit 2
}

source "$(dirname "${BASH_SOURCE[0]}")/ensure_cargo.sh"

dir=$PWD
quick=false
clippy=true
targets=()
while (($#)); do
    case $1 in
        --dir)
            (($# >= 2)) || usage
            dir=$2
            shift 2
            ;;
        --quick) quick=true; shift ;;
        --no-clippy) clippy=false; shift ;;
        --workspace) targets+=(--workspace); shift ;;
        -*) usage ;;
        *) targets+=("$1"); shift ;;
    esac
done
((${#targets[@]})) || usage
cd "$dir" || exit 2

failed=false

# Lines of cargo output that only report build progress.
progress='^\s*(Compiling|Checking|Finished|Running|Doc-tests|Blocking|Locking|Updating|Downloading|Downloaded|Fresh)\b'

# Runs a command and prints `ok`, `warn` (clippy warnings) or `FAIL` with the relevant output.
run() {
    local label=$1
    shift
    local out status
    out=$("$@" 2>&1)
    status=$?
    local relevant
    relevant=$(grep -vE "$progress" <<<"$out" | grep -vE '^test .* \.\.\. ok$')

    if ((status != 0)); then
        failed=true
        echo "FAIL $label"
        echo "$relevant"
    elif [[ $1 == cargo && $* == *clippy* ]] && grep -qE '^(warning|error)' <<<"$relevant"; then
        echo "warn $label"
        echo "$relevant"
    else
        local summary
        summary=$(grep -E '^test result:' <<<"$out" |
            awk '{ passed += $4; ignored += $8 } END { if (NR) printf "%d passed, %d ignored", passed, ignored }')
        echo "ok   $label${summary:+ ($summary)}"
    fi
}

# Prints (NUL-separated) the builds and the incremental data in target/debug without a file read or
# written in the last 2 days. Cargo never deletes them, and reads those that it reuses without
# changing them, so the access times count (`relatime` mounts update them once a day).
unused_builds() {
    local minutes=$((2 * 24 * 60)) kind
    local -A depth=([build]=2 [incremental]=1)
    for kind in build incremental; do
        [[ -d target/debug/$kind ]] || continue
        comm -z -23 \
            <(find "target/debug/$kind" -mindepth "${depth[$kind]}" -maxdepth "${depth[$kind]}" -type d \
                -mmin +"$minutes" -print0 | sort -z) \
            <(find "target/debug/$kind" -type f \( -amin -"$minutes" -o -mmin -"$minutes" \) -print0 |
                cut -z -d / -f "1-$((3 + depth[$kind]))" | sort -zu)
    done
}

# Deletes the unused builds and prints their number and size.
clean() {
    local builds size errors
    mapfile -d '' builds < <(unused_builds)
    if ((${#builds[@]} == 0)); then
        echo "ok   clean (no old builds)"
        return
    fi

    size=$(printf '%s\0' "${builds[@]}" | du -ch --files0-from=- | tail -n 1 | cut -f 1)
    if errors=$(printf '%s\0' "${builds[@]}" | xargs -0 rm -r -- 2>&1); then
        echo "ok   clean (deleted ${#builds[@]} old builds, $size)"
    else
        failed=true
        echo "FAIL clean"
        head -n 20 <<<"$errors"
    fi
}

run "fmt" cargo +nightly fmt --all

for target in "${targets[@]}"; do
    if [[ $target == --workspace ]]; then
        select=(--workspace)
    else
        select=(-p "$target")
    fi

    run "test $target" cargo test "${select[@]}"
    if ! $quick; then
        run "test $target --no-default-features" cargo test "${select[@]}" --no-default-features
        run "test $target --all-features" cargo test "${select[@]}" --all-features
    fi
    if $clippy; then
        run "clippy $target" cargo clippy "${select[@]}" --all-targets --all-features
    fi
done

clean

$failed && exit 1
exit 0
