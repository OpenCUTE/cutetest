#include <stdint.h>
#include <stdio.h>

#include "marchid.h"
#include "cuteMarcoinstHelper.h"

#ifndef CASE_HEADER
#error "CASE_HEADER must name a generated numeric GEMM batch header"
#endif
#include CASE_HEADER

#ifndef CASE_FIRST
#define CASE_FIRST 0
#endif

#ifndef CASES_TO_RUN
#define CASES_TO_RUN (CASE_COUNT - CASE_FIRST)
#endif

static uint64_t read_cycles(void) {
    uint64_t cycles = 0;
    asm volatile ("rdcycle %0" : "=r" (cycles));
    return cycles;
}

int main(void) {
    const uint64_t start = read_cycles();
    const unsigned int case_first = CASE_FIRST;
    const unsigned int cases_to_run = CASES_TO_RUN;
    const unsigned int case_end = case_first + cases_to_run;

    if (case_first >= CASE_COUNT || cases_to_run == 0 || case_end > CASE_COUNT) {
        printf("numeric GEMM invalid case range [%u, %u) for %u cases\n",
               case_first, case_end, CASE_COUNT);
        return -1;
    }

    for (unsigned int case_index = case_first; case_index < case_end; ++case_index) {
        const unsigned char *a_input = case_a[case_index];
        const unsigned char *b_input = case_b[case_index];
#if USES_C_INPUT
        const unsigned char *c_input = case_c[case_index];
        const uint64_t task_type = TaskTypeTensorLoad;
#else
        const unsigned char *c_input = unused_bias;
        const uint64_t task_type = TaskTypeTensorZeroLoad;
#endif

#if USES_SCALE
        const unsigned char *a_scale_input = case_a_scale[case_index];
        const unsigned char *b_scale_input = case_b_scale[case_index];
        uint64_t issue_value = issue_cute_blockscale_matmul_macro_inst(
            (uint64_t)a_input, INPUT_REPLICATED_ROWS ? A_ROW_STRIDE_BYTES : 0,
            (uint64_t)b_input, INPUT_REPLICATED_ROWS ? B_ROW_STRIDE_BYTES : 0,
            (uint64_t)a_scale_input, (uint64_t)b_scale_input,
            (uint64_t)c_input, D_STRIDE_BYTES,
            (uint64_t)output, D_STRIDE_BYTES,
            APPLICATION_M, APPLICATION_N, APPLICATION_K,
            CUTE_DTYPE, task_type, 1, 0);
#else
        uint64_t issue_value = issue_cute_matmul_marco_inst(
            (uint64_t)a_input, INPUT_REPLICATED_ROWS ? A_ROW_STRIDE_BYTES : 0,
            (uint64_t)b_input, INPUT_REPLICATED_ROWS ? B_ROW_STRIDE_BYTES : 0,
            (uint64_t)c_input, D_STRIDE_BYTES,
            (uint64_t)output, D_STRIDE_BYTES,
            APPLICATION_M, APPLICATION_N, APPLICATION_K,
            CUTE_DTYPE, task_type, 1, 0);
#endif

        uint64_t fifo_valid = cute_marco_inst_fifo_valid_search();
        if (!fifo_valid) {
            printf("numeric GEMM dtype %d: issue=%lu fifo_valid=%lu at case %u\n",
                   CUTE_DTYPE, issue_value, fifo_valid, case_index);
            return -1;
        }
        while (!cute_marco_inst_fifo_finish_search()) {
        }
        cute_marco_inst_fifo_dequeue();
        while (cute_marco_inst_fifo_valid_search()) {
        }

        const unsigned int completed = case_index - case_first + 1;
        if ((completed % 100) == 0 || completed == cases_to_run) {
            printf("numeric GEMM dtype %d (%s): completed %u/%u (case %u)\n",
                   CUTE_DTYPE, CUTE_DTYPE_NAME, completed, cases_to_run, case_index);
        }
    }

    printf("numeric GEMM dtype %d (%s) %u cases [%u, %u) cycles: %lu\n",
           CUTE_DTYPE, CUTE_DTYPE_NAME, cases_to_run, case_first, case_end,
           read_cycles() - start);
    return 0;
}
