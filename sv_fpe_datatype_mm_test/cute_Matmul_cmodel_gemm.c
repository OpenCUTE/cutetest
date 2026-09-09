// 这是实际运行在 Chipyard 中 RISC-V CPU 上的裸机测试程序。
// 它不在 CPU 上计算 golden；golden 已由宿主机 generate_gemm_golden.cpp 写入
// generated/cmodel_gemm_case.h。该程序只负责将 A/B/C/D/scale 的地址和 GEMM
// 参数通过 RoCC 提交给 CUTE，然后等待 CUTE 完成。

#include <stdint.h>
#include <stdio.h>

// 封装 CUTE RoCC 宏指令和完成状态查询函数。
#include "../base_test/cuteMarcoinstHelper.h"

// 由 generate_gemm_golden.cpp 自动生成，包含：
// - APPLICATION_M/N/K、stride、ELEMENT_TYPE 等配置宏；
// - a、b、可选 a_scale/b_scale、初始 c/d；
// - gloden_c（仅由仿真结束后的 Python 脚本读取，不由本程序读取）。
#include "generated/cmodel_gemm_case.h"

static uint64_t read_cycles(void) {
    // RISC-V rdcycle CSR 读取当前 hart 的周期计数，用于报告端到端仿真周期。
    // 它不参与 golden 比较，也不影响 CUTE 的功能行为。
    uint64_t cycles = 0;
    asm volatile ("rdcycle %0" : "=r" (cycles));
    return cycles;
}

int main(void) {
    // 记录从提交宏指令到 CUTE 报告完成所经过的 CPU cycle 数。
    const uint64_t start = read_cycles();

#if HAS_SCALE
    // 带 block scale 的 dtype（当前如 MXFP8、NVFP4、MXFP4）必须走该接口，
    // 以便宏指令同时携带 AScale/BScale 在 RISC-V 内存中的基地址。
    // (uint64_t)a 等表达式传递的是静态数组的首地址，而非数组内容本身。
    issue_cute_blockscale_matmul_macro_inst(
        (uint64_t)a, STRIDE_A,
        (uint64_t)b, STRIDE_B,
        (uint64_t)a_scale, (uint64_t)b_scale,
        // Helper 的参数顺序是 Bias(C 输入) 在前、D 输出在后。不能因为
        // 历史函数名里的 CTensor 而交换 c/d，否则 full-bias 会被零 d 替代。
        (uint64_t)c, STRIDE_C,
        (uint64_t)d, STRIDE_D,
        APPLICATION_M, APPLICATION_N, APPLICATION_K,
        ELEMENT_TYPE, BIAS_TYPE, TRANSPOSE_RESULT, 0);
#else
    // 无 scale 的整型、FP16、BF16、TF32、FP8 等类型走普通 GEMM 宏指令。
    // A、B、D、C 地址和 byte stride 告诉 CUTE 的 DMA 从哪里读、向哪里写；
    // M/N/K、ELEMENT_TYPE 等字段则由 TaskController 解码成微任务。
    issue_cute_matmul_marco_inst(
        (uint64_t)a, STRIDE_A,
        (uint64_t)b, STRIDE_B,
        // 第五、六个参数是 Bias(C 输入)，第七、八个参数才是 D 输出。
        (uint64_t)c, STRIDE_C,
        (uint64_t)d, STRIDE_D,
        APPLICATION_M, APPLICATION_N, APPLICATION_K,
        ELEMENT_TYPE, BIAS_TYPE, TRANSPOSE_RESULT, 0);
#endif

    // 宏指令先进入 CUTE 的内部 FIFO。若没有观察到有效条目，说明 RoCC 提交或
    // CUTE 接收链路异常，不能继续把“未执行”误认为计算结果正确。
    if (!cute_marco_inst_fifo_valid_search()) {
        printf("CUTE macro instruction was not queued\n");
        return 1;
    }
    // 轮询 TaskController 完成状态。完成前 CPU 不读取 d；数值检查由仿真外部
    // 的 compare_store_trace.py 解析 CMemoryLoader 写回请求完成，避免 CPU cache
    // 可见性问题影响验证结论。
    while (!cute_marco_inst_fifo_finish_search()) {
    }

    // 此行主要用于仿真日志定位：确认实际跑的是哪一种 opcode、随机种子和
    // 是否带 scale。程序正常返回使 TestDriver 进入成功结束路径。
    printf("SV FPE C-model GEMM: CUTE opcode=%d C-model dtype=%d scale=%d seed=%d cycles=%lu\n",
           ELEMENT_TYPE, CMODEL_DTYPE, HAS_SCALE, GOLDEN_SEED,
           read_cycles() - start);
    return 0;
}
