# SV FPE C-model GEMM Test

本目录只保留一条端到端 GEMM 数值验证路径：

```bash
make gemm-run CONFIG=CUTE4TopsSCP64CMLDebugConfig DTYPE=0 SEED=1
```

`gemm-run` 依次完成：

1. 编译并运行 `generate_gemm_golden.cpp`，用 `cute-fpe/cmodel` 生成随机 A、B、可选 scale 及 64x64 D golden。
2. 将 [cute_Matmul_cmodel_gemm.c](cute_Matmul_cmodel_gemm.c) 与生成的头文件交叉编译为 RISC-V 程序。
3. 在 Chipyard/CUTE 仿真中运行该程序，由 CUTE 经 DMA、Scratchpad、MatrixTE 和 SV FPE 完成 GEMM。
4. 保存本次 golden 和 `CMemoryLoader` 写回 trace。
5. 用 `compare_store_trace.py` 将 4096 个 D 元素与 C-model golden 按 32-bit 原始编码逐一比较。

每次运行的证据保存于：

```text
generated/results/dtype_<DTYPE>_seed_<SEED>/
```

当前 generator 支持 CUTE opcode `0~12`。扩展新的数据类型时，只需扩展
`generate_gemm_golden.cpp` 的 `TypeSpec`；不再维护独立的 FP8 或 NVFP4 测试路径。
