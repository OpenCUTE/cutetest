#!/usr/bin/env bash
# Extended end-to-end regression for the SV FPE GEMM path.
set -euo pipefail

TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${TEST_DIR}/generated/regression_logs"
LOG="${LOG_DIR}/extended_all_dtype_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "${LOG_DIR}"

run_gemm() {
  local config="$1" bytes="$2" dtype="$3" bias="$4"
  local m="$5" n="$6" k="$7" transpose="$8" label="$9"

  printf "START label=%s config=%s fpe_bytes=%s dtype=%s bias=%s M=%s N=%s K=%s transpose=%s\n" \
    "${label}" "${config}" "${bytes}" "${dtype}" "${bias}" "${m}" "${n}" "${k}" "${transpose}"

  if make -s gemm-run \
    CONFIG="${config}" FPE_BYTES="${bytes}" DTYPE="${dtype}" \
    BIAS="${bias}" M="${m}" N="${n}" K="${k}" \
    TRANSPOSE="${transpose}" SEED=1; then
    printf "PASS  label=%s config=%s fpe_bytes=%s dtype=%s\n" \
      "${label}" "${config}" "${bytes}" "${dtype}"
  else
    printf "FAIL  label=%s config=%s fpe_bytes=%s dtype=%s\n" \
      "${label}" "${config}" "${bytes}" "${dtype}" >&2
    exit 1
  fi
}

run_batch() {
  local config="$1" bytes="$2"
  printf "START label=batch config=%s fpe_bytes=%s\n" "${config}" "${bytes}"

  if make -s batch-gemm-run \
    CONFIG="${config}" FPE_BYTES="${bytes}" BATCH_MODE=0 SEED=1; then
    printf "PASS  label=batch config=%s fpe_bytes=%s\n" "${config}" "${bytes}"
  else
    printf "FAIL  label=batch config=%s fpe_bytes=%s\n" "${config}" "${bytes}" >&2
    exit 1
  fi
}

cd "${TEST_DIR}"

for pair in "CUTE4TopsSCP64CMLDebugConfig 64" "CUTE2TopsSCP64CMLDebugConfig 32"; do
  set -- ${pair}
  config="$1"
  bytes="$2"

  for bias in random repeat; do
    for dtype in $(seq 0 19); do
      run_gemm "${config}" "${bytes}" "${dtype}" "${bias}" 64 64 "" 0 "bias_${bias}"
    done
  done

  for dtype in $(seq 0 19); do
    run_gemm "${config}" "${bytes}" "${dtype}" random 128 128 "" 0 multitile_128
  done

  for dtype in $(seq 0 19); do
    run_gemm "${config}" "${bytes}" "${dtype}" random 256 256 "" 0 multitile_256
  done

  for dtype in $(seq 0 19); do
    run_gemm "${config}" "${bytes}" "${dtype}" random 64 64 512 0 large_k_512
  done

  for dtype in $(seq 0 19); do
    run_gemm "${config}" "${bytes}" "${dtype}" repeat 128 64 256 1 transpose_repeat
  done

  run_batch "${config}" "${bytes}"
done |& tee "${LOG}"

printf "ALL_PASS total_cases=242 log=%s\n" "${LOG}"
