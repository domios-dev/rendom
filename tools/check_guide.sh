#!/bin/bash
# Run the slow guide and help example tests when the diff against main (or
# working tree) touches docs/guide, help text, CLI commands, or guide tests.
# For all other changes this exits 0 immediately without touching the card.
#
# Usage: bash tools/check_guide.sh [base-ref] [--force]
set -uo pipefail

BASE="main"
FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        *) BASE="$arg" ;;
    esac
done

PATTERN='^(docs/guide/|crates/rendom-cli/src/|crates/rendom-cli/tests/(guide\.rs|shell/)|tests/fixtures/first/)'

changed_files() {
    if git rev-parse --verify -q "$BASE" >/dev/null 2>&1; then
        git diff --name-only "$BASE" 2>/dev/null || true
    elif git rev-parse --verify -q HEAD~1 >/dev/null 2>&1; then
        git diff --name-only HEAD~1 HEAD 2>/dev/null || true
    fi
    git ls-files --others --exclude-standard 2>/dev/null || true
}

if [ "$FORCE" -ne 1 ]; then
    HITS=$(changed_files | grep -E "$PATTERN" | head -5)
    if [ -z "$HITS" ]; then
        echo "guide-gate: skipped (no changes in docs/guide, help, or commands)"
        exit 0
    fi
    echo "guide-gate: running guide examples (matched: $(echo "$HITS" | tr '\n' ' '))"
else
    echo "guide-gate: running guide examples (--force)"
fi

START=$SECONDS
cargo test -p rendom-cli --test guide --no-fail-fast -- every_non_gpu_ every_sh_ every_gpu_ 2>&1 \
    | grep -E "^test .* (ok|FAILED)|^running |^test result:|panicked|^error|failed:" -A6
R=${PIPESTATUS[0]}
ELAPSED=$((SECONDS - START))
if [ "$R" -ne 0 ]; then
    echo "guide-gate: FAILED (${ELAPSED}s)"
else
    echo "guide-gate: ok (${ELAPSED}s)"
fi
exit "$R"
