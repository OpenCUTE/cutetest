#include <stdint.h>
#include <stdio.h>

#include "cuteMarcoinstHelper.h"
#include "marchid.h"
#include "matmul_value_mnk_256_256_64_zeroinit_transpose.h"

static uint64_t read_cycles(void) {
    uint64_t cycles = 0;
    asm volatile ("rdcycle %0" : "=r" (cycles));
    return cycles;
}

int main(void) {
    const uint64_t a_stride = APPLICATION_K * sizeof(a[0][0]);
    const uint64_t b_stride = APPLICATION_K * sizeof(b[0][0]);
    const uint64_t c_stride = APPLICATION_N * sizeof(c[0][0]);
    const uint64_t d_stride = APPLICATION_N * sizeof(d[0][0]);
    const uint64_t start = read_cycles();

    issue_cute_matmul_marco_inst(
        a, a_stride, b, b_stride, d, d_stride, c, c_stride,
        APPLICATION_M, APPLICATION_N, APPLICATION_K,
        CUTEDataTypeI8I8I32, TaskTypeTensorZeroLoad, TRANSPOSE_RESULT, 0);

    if (!cute_marco_inst_fifo_valid_search()) {
        printf("GEMM_GOLDEN_CHECK: macro instruction FIFO was not accepted\n");
        return 1;
    }

    while (!cute_marco_inst_fifo_finish_search()) {
    }

    // The accelerator writes D outside the compiler's ordinary C memory
    // model. Order that DMA/coherent writeback before the CPU loads below.
    asm volatile ("fence rw, rw" ::: "memory");

    // issue_cute_matmul_marco_inst configures its seventh tensor argument as
    // hardware D. This call therefore writes c, whose backing array is larger
    // than the logical APPLICATION_N stride. A/B use APPLICATION_K likewise.
    const volatile int *result_flat = &c[0][0];
    const int8_t *a_flat = (const int8_t *)&a[0][0];
    const int8_t *b_flat = (const int8_t *)&b[0][0];
    for (int row = 0; row < APPLICATION_N; ++row) {
        for (int column = 0; column < APPLICATION_M; ++column) {
            const int a_row = TRANSPOSE_RESULT ? column : row;
            const int b_row = TRANSPOSE_RESULT ? row : column;
            int expected = 0;
            for (int k = 0; k < APPLICATION_K; ++k) {
                expected += a_flat[a_row * APPLICATION_K + k] *
                            b_flat[b_row * APPLICATION_K + k];
            }
            const int got = result_flat[row * APPLICATION_N + column];
            if (got != expected) {
                printf("GEMM_GOLDEN_CHECK: FAIL row=%d column=%d got=%d expected=%d\n",
                       row, column, got, expected);
                return 1;
            }
        }
    }

    printf("GEMM_GOLDEN_CHECK: PASS elements=%d cycles=%lu\n",
           APPLICATION_M * APPLICATION_N, read_cycles() - start);
    return 0;
}
