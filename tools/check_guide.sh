#!/bin/bash
# Guide and help example gate.
#
# Modes:
#   bash tools/check_guide.sh [base-ref]   Scoped gate against base-ref (default: main):
#     - Unrelated diff: exits 0 immediately (< 1s, no card).
#     - Guide page(s) only: runs only those pages (CPU + PowerShell/sh + GPU).
#     - Command/help changes: runs all pages without the card (6-8 parallel workers),
#       then GPU examples only for pages/help naming the changed command(s).
#     - Shared CLI / guide-test changes: runs all guide examples.
#   bash tools/check_guide.sh --all        Full release check: runs the entire
#                                          `cargo test -p rendom-cli --test guide` suite.
set -uo pipefail

BASE="main"
FULL_RELEASE=0
for arg in "$@"; do
    case "$arg" in
        --all|--release) FULL_RELEASE=1 ;;
        *) BASE="$arg" ;;
    esac
done

# Prefer fast local temp when >= 35 GB is free so hundreds of short-lived test folders
# do not stall on HDD fsyncs; always clean up on exit.
CLEAN_TMP=""
if [ -n "${LOCALAPPDATA:-}" ]; then
    LOCAL_TMP="$(cygpath -u "$LOCALAPPDATA" 2>/dev/null || echo "$LOCALAPPDATA")/Temp"
    if [ -d "$LOCAL_TMP" ]; then
        FREE_GB=$(df -BG "$LOCAL_TMP" 2>/dev/null | awk 'NR==2 { gsub(/G/,"",$4); print $4 }')
        if [ -n "$FREE_GB" ] && [ "$FREE_GB" -ge 35 ] 2>/dev/null; then
            CLEAN_TMP="$LOCAL_TMP/rendom-guide-gate-$$"
            mkdir -p "$CLEAN_TMP"
            WIN_TMP="$(cygpath -w "$CLEAN_TMP" 2>/dev/null || echo "$CLEAN_TMP")"
            export TEMP="$WIN_TMP" TMP="$WIN_TMP"
            trap '[ -n "$CLEAN_TMP" ] && rm -rf "$CLEAN_TMP"' EXIT
        fi
    fi
fi

START=$SECONDS

if [ "$FULL_RELEASE" -eq 1 ]; then
    echo "guide-gate: running full release suite (all guide tests, no filters)"
    (
        unset GUIDE_TOPICS GUIDE_HELP_COMMANDS
        cargo test -p rendom-cli --test guide --no-fail-fast 2>&1
    ) | grep -E "^test .* (ok|FAILED)|^running |^test result:|panicked|^error|failed:" -A6
    R=${PIPESTATUS[0]}
    ELAPSED=$((SECONDS - START))
    if [ "$R" -ne 0 ]; then
        echo "guide-gate: FAILED (${ELAPSED}s)"
    else
        echo "guide-gate: ok (${ELAPSED}s)"
    fi
    exit "$R"
fi

PLAN=$(py tools/guide_scope.py "$BASE" 2>/dev/null)
P_RC=$?
if [ "$P_RC" -ne 0 ] || [ -z "$PLAN" ]; then
    MODE="full"
    CPU_TOPICS="all"
    CPU_HELP="all"
    GPU_TOPICS="all"
    GPU_HELP="all"
    MATCHED="(scope fallback)"
else
    MODE="" CPU_TOPICS="" CPU_HELP="" GPU_TOPICS="" GPU_HELP="" MATCHED=""
    while IFS='=' read -r k v; do
        v="${v%$'\r'}"
        case "$k" in
            MODE) MODE="$v" ;;
            CPU_TOPICS) CPU_TOPICS="$v" ;;
            CPU_HELP) CPU_HELP="$v" ;;
            GPU_TOPICS) GPU_TOPICS="$v" ;;
            GPU_HELP) GPU_HELP="$v" ;;
            MATCHED) MATCHED="$v" ;;
        esac
    done <<< "$PLAN"
fi

if [ "$MODE" = "skip" ]; then
    echo "guide-gate: skipped (no changes in docs/guide, help, or commands)"
    exit 0
fi

echo "guide-gate: mode=$MODE cpu_topics=$CPU_TOPICS gpu_topics=$GPU_TOPICS gpu_help=$GPU_HELP (matched: $MATCHED)"

run_filtered() {
    local topics="$1"
    local helps="$2"
    shift 2
    (
        if [ "$topics" != "all" ]; then export GUIDE_TOPICS="$topics"; else unset GUIDE_TOPICS; fi
        if [ "$helps" != "all" ]; then export GUIDE_HELP_COMMANDS="$helps"; else unset GUIDE_HELP_COMMANDS; fi
        cargo test -p rendom-cli --test guide --no-fail-fast -- "$@" 2>&1
    ) | grep -E "^test .* (ok|FAILED)|^running |^test result:|panicked|^error|failed:" -A6
    return "${PIPESTATUS[0]}"
}

R=0

if [ "$CPU_TOPICS" = "$GPU_TOPICS" ] && [ "$CPU_HELP" = "$GPU_HELP" ]; then
    run_filtered "$CPU_TOPICS" "$CPU_HELP" every_non_gpu_ every_sh_ every_gpu_ || R=$?
else
    # Phase 1: CPU guide examples + cross-shell PowerShell/sh checks (no card).
    if [ "$CPU_TOPICS" != "none" ] || [ "$CPU_HELP" != "none" ]; then
        run_filtered "$CPU_TOPICS" "$CPU_HELP" every_non_gpu_ every_sh_ || R=$?
    fi
    # Phase 2: GPU card examples only for affected pages and help commands.
    if [ "$R" -eq 0 ] && { [ "$GPU_TOPICS" != "none" ] || [ "$GPU_HELP" != "none" ]; }; then
        run_filtered "$GPU_TOPICS" "$GPU_HELP" every_gpu_ || R=$?
    fi
fi

ELAPSED=$((SECONDS - START))
if [ "$R" -ne 0 ]; then
    echo "guide-gate: FAILED (${ELAPSED}s)"
else
    echo "guide-gate: ok (${ELAPSED}s)"
fi
exit "$R"
