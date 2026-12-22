#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Ensure matplotlib has a writable config/cache directory (safe for multi-user /tmp).
if [[ -z "${MPLCONFIGDIR:-}" ]]; then
    if mkdir -p "${HOME}/.config/matplotlib" 2>/dev/null && [[ -w "${HOME}/.config/matplotlib" ]]; then
        export MPLCONFIGDIR="${HOME}/.config/matplotlib"
    else
        export MPLCONFIGDIR="${TMPDIR:-/tmp}/room-sweep-mpl-${UID:-$(id -u)}"
        mkdir -p "${MPLCONFIGDIR}"
    fi
fi

cd "${SCRIPT_DIR}"
exec python3 -m room_sweep "$@"
