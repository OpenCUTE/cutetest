#include <stdint.h>
#include <stdio.h>

#include "marchid.h"
#include "cuteMarcoinstHelper.h"

#ifndef CASE_HEADER
#error "CASE_HEADER must name a generated numeric GEMM case header"
#endif
#include CASE_HEADER

static uint64_t read_cycles(void) {
    uint64_t cycles = 0;
    asm volatile ("rdcycle %0" : "=r" (cycles));
    return cycles;
}

int main(void) {
    const uint64_t start = read_cycles();

#if USES_SCALE
    issue_cute_blockscale_matmul_macro_inst(
        (uint64_t)a, A_STRIDE_BYTES,
        (uint64_t)b, B_STRIDE_BYTES,
        (uint64_t)a_scale, (uint64_t)b_scale,
        (uint64_t)c, C_STRIDE_BYTES,
        (uint64_t)d, D_STRIDE_BYTES,
        APPLICATION_M, APPLICATION_N, APPLICATION_K,
        CUTE_DTYPE, TaskTypeTensorLoad, 1, 0);
#else
    issue_cute_matmul_marco_inst(
        (uint64_t)a, A_STRIDE_BYTES,
        (uint64_t)b, B_STRIDE_BYTES,
        (uint64_t)c, C_STRIDE_BYTES,
        (uint64_t)d, D_STRIDE_BYTES,
        APPLICATION_M, APPLICATION_N, APPLICATION_K,
        CUTE_DTYPE, TaskTypeTensorLoad, 1, 0);
#endif

    if (!cute_marco_inst_fifo_valid_search()) {
        return -1;
    }
    while (!cute_marco_inst_fifo_finish_search()) {
    }

    printf("numeric GEMM dtype %d (%s) cycles: %lu\n",
           CUTE_DTYPE, CUTE_DTYPE_NAME, read_cycles() - start);
    return 0;
}
