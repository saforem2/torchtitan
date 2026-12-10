#!/usr/bin/env bash
# Load one immutable ezpz utils revision after verifying its content hash.

# A caller may pin a different revision by setting BOTH overrides; unset, the
# default pin below applies, so existing launchers are unaffected.
EZPZ_UTILS_COMMIT="${EZPZ_UTILS_PIN_COMMIT:-96780300095045e05fdc101fe88e242931b83d7b}"
EZPZ_UTILS_SHA256="${EZPZ_UTILS_PIN_SHA256:-0702c990d8c635f49af08a4c8dcba69c641f85ce0dd53ec2b3e645e612569007}"
if [[ -n "${EZPZ_UTILS_PIN_COMMIT:-}" && -z "${EZPZ_UTILS_PIN_SHA256:-}" ]] \
    || [[ -z "${EZPZ_UTILS_PIN_COMMIT:-}" && -n "${EZPZ_UTILS_PIN_SHA256:-}" ]]; then
    echo "load_pinned_ezpz_utils: set both EZPZ_UTILS_PIN_COMMIT and EZPZ_UTILS_PIN_SHA256" >&2
    return 95 2>/dev/null || exit 95
fi
EZPZ_UTILS_URL="https://raw.githubusercontent.com/saforem2/ezpz/${EZPZ_UTILS_COMMIT}/src/ezpz/bin/utils.sh"

load_pinned_ezpz_utils() {
    local cache_root cache_file building actual
    cache_root="${EZPZ_UTILS_CACHE_ROOT:-${PBS_O_WORKDIR:-$PWD}/.cache/ezpz-utils}"
    cache_file="${cache_root}/utils-${EZPZ_UTILS_COMMIT}.sh"
    mkdir -p "$cache_root"

    if [[ ! -s "$cache_file" ]]; then
        # Node-local temp file: BASHPID alone collides when two jobs on different
        # nodes share PBS_O_WORKDIR (shared filesystem). mktemp -p on the cache dir
        # keeps the download on the same filesystem so the final mv is atomic.
        building=$(mktemp "${cache_file}.building-XXXXXXXX") || return 90
        if ! curl -fsSL --max-time 30 "$EZPZ_UTILS_URL" -o "$building"; then
            # keep the partial download for diagnosis; it is not committed anywhere
            printf 'ezpz utils download failed; leaving partial file at %s\n' "$building" >&2
            return 90
        fi
        actual=$(sha256sum "$building" | cut -d' ' -f1)
        if [[ "$actual" != "$EZPZ_UTILS_SHA256" ]]; then
            printf 'ezpz utils checksum mismatch: expected=%s actual=%s path=%s\n' \
                "$EZPZ_UTILS_SHA256" "$actual" "$building" >&2
            return 91
        fi
        mv "$building" "$cache_file"
    fi

    actual=$(sha256sum "$cache_file" | cut -d' ' -f1)
    [[ "$actual" == "$EZPZ_UTILS_SHA256" ]] || {
        printf 'cached ezpz utils checksum mismatch: expected=%s actual=%s path=%s\n' \
            "$EZPZ_UTILS_SHA256" "$actual" "$cache_file" >&2
        return 92
    }
    # shellcheck source=/dev/null
    source "$cache_file"
    declare -F ezpz_setup_job >/dev/null || return 93
    declare -F ezpz_load_modules >/dev/null || return 94
}
