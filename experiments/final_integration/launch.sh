#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="${1:?usage: bash launch.sh preflight|formal 12|15 [data path overrides]}"
K="${2:?choose 12 or 15}"
shift 2
case "$K" in 12|15) ;; *) echo "invalid class count"; exit 2;; esac
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT="${OUTPUT:-$HOME/dl-workspace/experiment-results/CClinguist/final-integration}"
LOG="$OUTPUT/${K}ccs/logs"
mkdir -p "$LOG"
STAMP="$(date +%Y%m%d-%H%M%S)"
STEP=0
run() {
    echo "[COMMAND]" "$@"
    STEP=$((STEP+1))
    "$@" 2>&1 | tee "$LOG/$STAMP-$STEP.log"
}
COMMON=(--classes "$K" --output "$OUTPUT")
"$PYTHON_BIN" -m py_compile "$HERE"/{run,diagnostics,policy_validation,archive,dtw_original,dtw_cband}.py
case "$STAGE" in
    preflight)
        run "$PYTHON_BIN" -u "$HERE/run.py" prepare "${COMMON[@]}" "$@"
        run "$PYTHON_BIN" -u "$HERE/run.py" cache "${COMMON[@]}" "$@"
        run "$PYTHON_BIN" -u "$HERE/run.py" smoke "${COMMON[@]}" "$@"
        run "$PYTHON_BIN" -u "$HERE/diagnostics.py" validation "${COMMON[@]}"
        run "$PYTHON_BIN" -u "$HERE/policy_validation.py" "${COMMON[@]}" "$@"
        ;;
    formal)
        run "$PYTHON_BIN" -u "$HERE/run.py" run "${COMMON[@]}" --reuse-full "$@"
        run "$PYTHON_BIN" -u "$HERE/diagnostics.py" analysis "${COMMON[@]}"
        ;;
    *) echo "unknown stage $STAGE"; exit 2;;
esac
echo "[STAGE COMPLETE] $STAGE ${K}CCs"
