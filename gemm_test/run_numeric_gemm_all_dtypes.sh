#!/usr/bin/env bash
# Run all CUTE-supported GEMM numeric cases and preserve an independent log per dtype.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUTE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CONFIG="${CONFIG:-CUTE2TopsSCP64NumericDebugConfig}"
DTYPES="${DTYPES:-0 1 2 3 4 5 6 7 8 9 10 11 12}"
RUN_NAME="${RUN_NAME:-numeric_gemm_sv_fpe_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-$CUTE_ROOT/logs/$RUN_NAME}"
CASE_DIR="$SCRIPT_DIR/numeric_cases"
SUMMARY="$LOG_DIR/summary.txt"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1

echo "run=$RUN_NAME"
echo "config=$CONFIG"
echo "dtypes=$DTYPES"
echo "started=$(date -Is)"

set +u
source "$CUTE_ROOT/chipyard/env.sh"
set -u

if ! grep -q 'CuteFpeSv' \
  "$CUTE_ROOT/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CONFIG/gen-collateral/MatrixTE.sv"; then
    echo "ERROR: generated MatrixTE does not instantiate CuteFpeSv" >&2
    exit 2
fi

make -C "$SCRIPT_DIR" numeric-gemm NUMERIC_DTYPES="$DTYPES"

printf 'dtype\tname\trun\ttrace_check\n' > "$SUMMARY"
overall_status=0
for dtype in $DTYPES; do
    binary="$SCRIPT_DIR/gemm_numeric_dtype_${dtype}.riscv"
    test_name="gemm_numeric_dtype_${dtype}"
    case_log="$LOG_DIR/dtype_${dtype}.log"
    trace="$CUTE_ROOT/build/chipyard/debug-logs/chipyard.harness.TestHarness.$CONFIG/${test_name}.out"
    golden="$CASE_DIR/dtype_${dtype}.golden.bin"
    name="$(sed -n 's/^name=//p' "$CASE_DIR/dtype_${dtype}.metadata")"

    echo "== dtype $dtype ($name) started $(date -Is) =="
    run_status=0
    "$CUTE_ROOT/scripts/run-simulator-test.sh" "$CONFIG" "$binary" > "$case_log" 2>&1 || run_status=$?
    check_status=0
    if [[ "$run_status" -eq 0 ]]; then
        python3 "$SCRIPT_DIR/check_gemm_trace_bits.py" \
            --trace "$trace" --golden "$golden" --m 64 --n 64 >> "$case_log" 2>&1 || check_status=$?
    else
        check_status=99
    fi

    if [[ "$run_status" -eq 0 && "$check_status" -eq 0 ]]; then
        printf '%s\t%s\tPASS\tPASS\n' "$dtype" "$name" | tee -a "$SUMMARY"
        echo "== dtype $dtype passed $(date -Is) =="
    else
        printf '%s\t%s\tFAIL(%s)\tFAIL(%s)\n' "$dtype" "$name" "$run_status" "$check_status" | tee -a "$SUMMARY"
        echo "== dtype $dtype failed: simulator=$run_status trace=$check_status ==" >&2
        overall_status=1
    fi
done

echo "finished=$(date -Is) status=$overall_status" | tee -a "$SUMMARY"
exit "$overall_status"
