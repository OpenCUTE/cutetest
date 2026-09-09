#!/usr/bin/env bash
# Run one batch of independent CUTE GEMM macro tasks per dtype in parallel.

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CUTE_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [ -z "$CONFIG" ]; then CONFIG=CUTE4TopsSCP64CMLDebugConfig; fi
if [ -z "$CMODE_BITSIZE" ]; then CMODE_BITSIZE=512; fi
if [ -z "$DTYPES" ]; then DTYPES="0 1 2 3 4 5 6 7 8 9 10 11 12"; fi
if [ -z "$CASE_COUNT" ]; then CASE_COUNT=1000; fi
if [ -z "$SIM_MAX_CYCLES" ]; then SIM_MAX_CYCLES=20000000; fi
if [ -z "$RUN_NAME" ]; then RUN_NAME="numeric_gemm_batch_$CASE_COUNT"_"$(date +%Y%m%d_%H%M%S)"; fi
if [ -z "$LOG_DIR" ]; then LOG_DIR="$CUTE_ROOT/logs/$RUN_NAME"; fi

CASE_DIR="$SCRIPT_DIR/numeric_cases"
SUMMARY="$LOG_DIR/summary.txt"
GEN_DIR="$CUTE_ROOT/chipyard/sims/verilator/generated-src/chipyard.harness.TestHarness.$CONFIG/gen-collateral"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1

echo "run=$RUN_NAME"
echo "config=$CONFIG"
echo "dtypes=$DTYPES"
echo "cases_per_dtype=$CASE_COUNT"
echo "parallel_workers=13"
echo "fpe_reduce_width=$CMODE_BITSIZE"
echo "sim_max_cycles=$SIM_MAX_CYCLES"
echo "started=$(date -Is)"

set +u
source "$CUTE_ROOT/chipyard/env.sh"
set -u
if [ -z "${EXTRA_SIM_FLAGS-}" ]; then EXTRA_SIM_FLAGS=""; fi
export EXTRA_SIM_FLAGS="$EXTRA_SIM_FLAGS +max-cycles=$SIM_MAX_CYCLES"

if ! grep -q 'CuteFpeSv' "$GEN_DIR/MatrixTE.sv"; then
    echo "ERROR: generated MatrixTE does not instantiate CuteFpeSv" >&2
    exit 2
fi

python3 "$SCRIPT_DIR/generate_numeric_gemm_batch_cases.py" \
    --dtypes "$DTYPES" --cases "$CASE_COUNT" --bitsize "$CMODE_BITSIZE"
make -C "$SCRIPT_DIR" numeric-gemm-batch NUMERIC_DTYPES="$DTYPES" -j13

printf 'dtype\tname\tcases\tsimulator\ttrace_check\n' > "$SUMMARY"

run_worker() {
    dtype="$1"
    binary="$SCRIPT_DIR/gemm_numeric_batch_dtype_$dtype.riscv"
    test_name="gemm_numeric_batch_dtype_$dtype"
    case_log="$LOG_DIR/dtype_$dtype.log"
    trace="$CUTE_ROOT/build/chipyard/debug-logs/chipyard.harness.TestHarness.$CONFIG/$test_name.out"
    golden="$CASE_DIR/batch_dtype_$dtype.golden.bin"
    metadata="$CASE_DIR/batch_dtype_$dtype.metadata"
    name="$(sed -n 's/^name=//p' "$metadata")"

    echo "== dtype $dtype ($name) started $(date -Is) =="
    run_status=0
    "$CUTE_ROOT/scripts/run-simulator-test.sh" "$CONFIG" "$binary" > "$case_log" 2>&1 || run_status=$?
    check_status=0
    if [ "$run_status" -eq 0 ]; then
        python3 "$SCRIPT_DIR/check_gemm_trace_batch.py" \
            --trace "$trace" --golden-words "$golden" --cases "$CASE_COUNT" \
            --m 64 --n 64 >> "$case_log" 2>&1 || check_status=$?
    else
        check_status=99
    fi

    if [ "$run_status" -eq 0 ] && [ "$check_status" -eq 0 ]; then
        printf '%s\t%s\t%s\tPASS\tPASS\n' "$dtype" "$name" "$CASE_COUNT" >> "$SUMMARY"
        echo "== dtype $dtype passed $(date -Is) =="
        return 0
    fi

    printf '%s\t%s\t%s\tFAIL(%s)\tFAIL(%s)\n' \
        "$dtype" "$name" "$CASE_COUNT" "$run_status" "$check_status" >> "$SUMMARY"
    echo "== dtype $dtype failed: simulator=$run_status trace=$check_status ==" >&2
    return 1
}

pids=""
overall_status=0
for dtype in $DTYPES; do
    run_worker "$dtype" &
    pids="$pids $!"
done

for pid in $pids; do
    wait "$pid" || overall_status=1
done

echo "finished=$(date -Is) status=$overall_status" | tee -a "$SUMMARY"
exit "$overall_status"
