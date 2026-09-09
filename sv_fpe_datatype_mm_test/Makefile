# 通用 SV FPE GEMM 数值验证：唯一公开入口为 `make gemm-run`。
CUTE_ROOT := $(abspath ../..)

RISCV ?= $(CUTE_ROOT)/tool/riscv
PREFIX ?= $(RISCV)/bin/riscv64-unknown-elf-
HOST_CXX ?= c++
GCC := $(PREFIX)gcc
OBJDUMP := $(PREFIX)objdump
PYTHON ?= python3

ARCH := rv64imafdcv
ABI := lp64d
CFLAGS := -std=gnu99 -g -fno-common -fno-builtin-printf -fpermissive -Wall -O3 -march=$(ARCH) -mabi=$(ABI)
CFLAGS += -specs=htif_nano.specs
LDFLAGS := -static -specs=htif_nano.specs

# 必须使用会输出 CMemoryLoader 写回记录的配置，供 compare_store_trace.py 比较。
# 256-bit 对应 CUTE2TopsSCP64CMLDebugConfig；512-bit 对应
# CUTE4TopsSCP64CMLDebugConfig。切换宽度前必须重建相应 Verilator 二进制。
CONFIG ?= CUTE4TopsSCP64CMLDebugConfig
SEED ?= 1
DTYPE ?= 0
# FPE_BYTES 是单次 PE transaction 的 payload 字节数，32/64 对应 256/512 bit。
# BIAS 映射到 CUTE bias_type：zero=1、repeat=2、random=3。
# M/N/K 是软件 GEMM 的逻辑形状；空 K 使用每个 dtype 的默认 K。
# TRANSPOSE=1 时，D 在 DRAM 中按 [N][M] 物理布局写回。
# TENSOR_K_BYTES、SCALE_TILE_M/N 必须与当前 CUTE 硬件配置一致；它们决定
# block-scale 数据在 DRAM 中按 tile/K-segment 排列的顺序。
FPE_BYTES ?= 64
BIAS ?= zero
M ?= 64
N ?= 64
K ?=
TRANSPOSE ?= 0
TENSOR_K_BYTES ?= 64
SCALE_TILE_M ?= 64
SCALE_TILE_N ?= 64

GEMM_CASE := cute_Matmul_cmodel_gemm
GEMM_HEADER := generated/cmodel_gemm_case.h
GEMM_GENERATOR := generated/generate_gemm_golden
GEMM_PROGRAM := $(GEMM_CASE).riscv
GEMM_TRACE := $(CUTE_ROOT)/build/chipyard/debug-logs/chipyard.harness.TestHarness.$(CONFIG)/$(GEMM_CASE).out
# 256-bit 与 512-bit 使用相同的 dtype/seed 时，输入和 golden 仍不同；将
# FPE 宽度、CAdd 模式、矩阵形状、K 与 D 写回布局均纳入证据目录。
GEMM_K_DIR := $(if $(K),$(K),native)
GEMM_RESULT_DIR := generated/results/fpe_$(FPE_BYTES)B/bias_$(BIAS)/m$(M)_n$(N)_k$(GEMM_K_DIR)_t$(TRANSPOSE)/dtype_$(DTYPE)_seed_$(SEED)

# batch-gemm-run 使用同一个 RISC-V 程序连续发出多个宏任务。每个任务各有
# 独立 header、输入数组、D 地址范围与 golden，避免任务之间共享测试内存。
BATCH_CASE := cute_Matmul_cmodel_gemm_batch
BATCH_HEADERS := $(addprefix generated/batch_case_,$(addsuffix .h,0 1 2 3 4 5 6 7))
BATCH_PROGRAM := $(BATCH_CASE).riscv
BATCH_TRACE := $(CUTE_ROOT)/build/chipyard/debug-logs/chipyard.harness.TestHarness.$(CONFIG)/$(BATCH_CASE).out
BATCH_UART := $(CUTE_ROOT)/build/chipyard/debug-logs/chipyard.harness.TestHarness.$(CONFIG)/$(BATCH_CASE).log
BATCH_RESULT_DIR := generated/results/fpe_$(FPE_BYTES)B/batch_mixed_seed_$(SEED)
CASE1_PE_DIR := generated/case1_pe_vectors
# BATCH_MODE 用于“改变前序任务”的顺序实验。0 是八任务混合压力序列；
# 1 是 NVFP4 单独运行；2~5 分别让 INT8/FP16/I4U4/MXFP4 位于 NVFP4 前。
BATCH_MODE ?= 0
BATCH_HEADERS_MODE_0 := $(BATCH_HEADERS)
BATCH_HEADERS_MODE_1 := generated/batch_case_1.h
BATCH_HEADERS_MODE_2 := generated/batch_case_0.h generated/batch_case_1.h
BATCH_HEADERS_MODE_3 := generated/batch_case_5.h generated/batch_case_1.h
BATCH_HEADERS_MODE_4 := generated/batch_case_3.h generated/batch_case_1.h
BATCH_HEADERS_MODE_5 := generated/batch_case_2.h generated/batch_case_1.h
BATCH_SELECTED_HEADERS := $(BATCH_HEADERS_MODE_$(BATCH_MODE))

# batch headers 必须是 phony：它们的 golden 依赖 FPE_BYTES、seed 和 scale
# 布局等 Make 变量，若复用旧 header 会把 512-bit 分段 golden 错用于 256-bit。
.PHONY: gemm-run batch-gemm-run case1-pe-vectors clean FORCE $(BATCH_HEADERS)

generated:
	mkdir -p $@

# 宿主机程序：用 SV FPE 对应的 C-model 生成输入矩阵和逐元素 golden。
$(GEMM_GENERATOR): generate_gemm_golden.cpp | generated
	$(HOST_CXX) -x c++ -std=c++11 -O2 -DNVIDIA_ON=0 -DFMAC_DUMP_OUTPUT=0 \
		-I$(CUTE_ROOT)/cute-fpe/cmodel/necessary_source $< -o $@

# 此程序通过 include GEMM_HEADER 获得随机输入、GEMM 参数和 golden 缓冲区。
$(GEMM_CASE).o: $(GEMM_CASE).c $(GEMM_HEADER)
	$(GCC) $(CFLAGS) -c $< -o $@

$(GEMM_PROGRAM): $(GEMM_CASE).o
	$(GCC) $(LDFLAGS) $< -o $@
	$(OBJDUMP) -D -S $@ > $(GEMM_CASE).dump

# 八个任务故意交替 scale/non-scale、bias、opcode 与转置写回。所有任务都
# 保持在一个 64x64 tile 内，batch 测试聚焦宏任务 FIFO 与状态隔离。
generated/batch_case_0.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 0 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias zero --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_1.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 9 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias random --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_2.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 10 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias repeat --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_3.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 16 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias zero --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_4.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 13 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias random --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_5.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 1 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias repeat --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_6.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 19 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias random --m 64 --n 64 --transpose 0 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
generated/batch_case_7.h: $(GEMM_GENERATOR) | generated
	$(GEMM_GENERATOR) --output $@ --cute-dtype 0 --seed $(SEED) --fpe-bytes $(FPE_BYTES) --bias random --m 128 --n 64 --transpose 1 --tensor-k-bytes $(TENSOR_K_BYTES) --scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)

# BATCH_MODE 是编译期 C 宏。强制重建 object，避免只改 Make 变量却复用上次
# BATCH_MODE 编译得到的 batch 程序。
FORCE:

$(BATCH_CASE).o: $(BATCH_CASE).c $(BATCH_HEADERS) FORCE
	$(GCC) $(CFLAGS) -DBATCH_MODE=$(BATCH_MODE) -c $< -o $@

$(BATCH_PROGRAM): $(BATCH_CASE).o
	$(GCC) $(LDFLAGS) $< -o $@
	$(OBJDUMP) -D -S $@ > $(BATCH_CASE).dump

# 唯一 GEMM 验证闭环：生成 -> 编译 -> 仿真 -> 保存证据 -> trace/golden 逐位比较。
gemm-run: $(GEMM_GENERATOR)
	$(GEMM_GENERATOR) --output $(GEMM_HEADER) --cute-dtype $(DTYPE) --seed $(SEED) \
		--fpe-bytes $(FPE_BYTES) --bias $(BIAS) --m $(M) --n $(N) \
		$(if $(K),--k $(K),) --transpose $(TRANSPOSE) \
		--tensor-k-bytes $(TENSOR_K_BYTES) \
		--scale-tile-m $(SCALE_TILE_M) --scale-tile-n $(SCALE_TILE_N)
	$(MAKE) $(GEMM_PROGRAM)
	$(CUTE_ROOT)/scripts/run-simulator-test.sh $(CONFIG) $(abspath $(GEMM_PROGRAM))
	mkdir -p $(GEMM_RESULT_DIR)
	cp $(GEMM_HEADER) $(GEMM_RESULT_DIR)/golden.h
	cp $(GEMM_TRACE) $(GEMM_RESULT_DIR)/simulator.out
	$(PYTHON) compare_store_trace.py --trace $(GEMM_RESULT_DIR)/simulator.out --header $(GEMM_RESULT_DIR)/golden.h

batch-gemm-run: $(GEMM_GENERATOR) $(BATCH_PROGRAM)
	$(CUTE_ROOT)/scripts/run-simulator-test.sh $(CONFIG) $(abspath $(BATCH_PROGRAM))
	mkdir -p $(BATCH_RESULT_DIR)
	cp $(BATCH_SELECTED_HEADERS) $(BATCH_RESULT_DIR)/
	cp $(BATCH_TRACE) $(BATCH_RESULT_DIR)/simulator.out
	cp $(BATCH_UART) $(BATCH_RESULT_DIR)/uart.log
	# batch 比较器从 UART 读取每个 D 数组的真实地址范围，再从完整 trace 中
	# 归类对应 write requests；一个宏任务被拆成多个 D-store 子任务也能正确比较。
	$(PYTHON) compare_batch_store_trace.py --trace $(BATCH_RESULT_DIR)/simulator.out --uart $(BATCH_RESULT_DIR)/uart.log --headers $(addprefix $(BATCH_RESULT_DIR)/,$(notdir $(BATCH_SELECTED_HEADERS)))

case1-pe-vectors: $(GEMM_GENERATOR) generated/batch_case_1.h extract_batch_case1_pe.cpp
	# case 1 是 batch 中的 NVFP4 任务。该目标提取同一 PE 的两次 256-bit
	# transaction，供外部 rtl_cmodel_compare 单 PE testbench 做隔离对照。
	mkdir -p $(CASE1_PE_DIR)
	$(HOST_CXX) -x c++ -std=c++11 -O2 -DNVIDIA_ON=0 -DFMAC_DUMP_OUTPUT=0 \
		-I$(CUTE_ROOT)/cute-fpe/cmodel/necessary_source extract_batch_case1_pe.cpp -o generated/extract_batch_case1_pe
	generated/extract_batch_case1_pe $(CASE1_PE_DIR)

# 删除可再生的当前构建产物；已保存的 generated/results/ 验证证据不删除。
clean:
	rm -f $(GEMM_CASE).o $(GEMM_PROGRAM) $(GEMM_CASE).dump $(GEMM_HEADER) $(GEMM_GENERATOR)
