# Sourced by the other scripts, before they parse their arguments. Without `cargo` on PATH,
# re-runs the calling script with its arguments in the nix shell `$VERIFY_FLAKE` (default
# `~/Documents/nixos#rust`, as in the code repo's `.envrc`).

if ! command -v cargo >/dev/null; then
    exec nix develop "${VERIFY_FLAKE:-$HOME/Documents/nixos#rust}" -c "$0" "$@"
fi
