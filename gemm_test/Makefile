#################################
# RISCV Toolchain
#################################

# Change PREFIX to your toolchain prefix
CUTEROOT = $(CURDIR)/../..
RVVTOOLCHAIN = ${CUTEROOT}/tool/riscv
PREFIX = ${RVVTOOLCHAIN}/bin/riscv64-unknown-elf-

GCC = $(PREFIX)gcc
CXX = $(PREFIX)g++
CP = $(PREFIX)objcopy
OBJDUMP = $(PREFIX)objdump
DG = $(PREFIX)gdb
SIZE = $(PREFIX)size

sysroot = $(shell $(GCC) -print-sysroot)
# GCC = clang
# sysroot = /opt/rv64gcv_lp64d_enable_llvm/riscv64-unknown-elf
#################################
# Flags
#################################

# SoC Settings
ARCH = rv64imafdcv
ABI = lp64d
ARCHFLAGS = -march=$(ARCH) -mabi=$(ABI)

CFLAGS  = -std=gnu99 -g -fno-common -fno-builtin-printf -fpermissive -Wall -O3
CFLAGS += $(ARCHFLAGS)
LDFLAGS = -static

# include libgloss.mk

libgloss_specs := htif_nano.specs
CFLAGS += -specs=$(libgloss_specs)
LDFLAGS += -specs=$(libgloss_specs)

 
PROGRAMS = cute_Matmul_mnk_256_256_64_zeroinit_transpose \
	cute_Matmul_mnk_256_256_64_zeroinit_transpose_golden_check
NUMBERS := $(shell seq 1 64)

NEWPROGRAMS :=
$(foreach i, $(NUMBERS), \
    $(eval X = $(shell echo $$(($i * 256)))) \
    $(eval NEWPROGRAMS += cute_Matmul_mnk_512_512_$(X)_zeroinit_transpose) \
)

PROGRAMS += $(NEWPROGRAMS)

NUMERIC_DTYPES ?= 0 1 2 3 4 5 6 7 8 9 10 11 12
NUMERIC_PROGRAMS := $(foreach dtype,$(NUMERIC_DTYPES),gemm_numeric_dtype_$(dtype))
NUMERIC_BATCH_PROGRAMS := $(foreach dtype,$(NUMERIC_DTYPES),gemm_numeric_batch_dtype_$(dtype))
CAPTURE_CASE ?= 0
CAPTURE_CASES ?= 1

.DEFAULT_GOAL := default


#################################
# Build
#################################


%.o: %.S
	$(GCC) $(CFLAGS) -D__ASSEMBLY__=1 -c $< -o $@

%.o: %.c
	$(GCC) $(CFLAGS) -c $< -o $@

%.riscv: %.o $(libgloss)
	$(GCC) $(LDFLAGS) $< -o $@

%.dump: %.riscv
	$(OBJDUMP) -D -S $< > $@

gemm_numeric_dtype_%.o: cute_gemm_numeric_case.c numeric_cases/dtype_%.h
	$(GCC) $(CFLAGS) -DCASE_HEADER='"numeric_cases/dtype_$*.h"' -c $< -o $@

gemm_numeric_dtype_%.riscv: gemm_numeric_dtype_%.o $(libgloss)
	$(GCC) $(LDFLAGS) $< -o $@

gemm_numeric_batch_dtype_%.o: cute_gemm_numeric_batch.c numeric_cases/batch_dtype_%.h
	$(GCC) $(CFLAGS) -DCASE_HEADER='"numeric_cases/batch_dtype_$*.h"' -c $< -o $@

gemm_numeric_batch_dtype_%.riscv: gemm_numeric_batch_dtype_%.o $(libgloss)
	$(GCC) $(LDFLAGS) $< -o $@

gemm_numeric_capture_dtype_%.o: cute_gemm_numeric_batch.c numeric_cases/batch_dtype_%.h
	$(GCC) $(CFLAGS) -DCASE_HEADER='"numeric_cases/batch_dtype_$*.h"' \
		-DCASE_FIRST=$(CAPTURE_CASE) -DCASES_TO_RUN=$(CAPTURE_CASES) -c $< -o $@

gemm_numeric_capture_dtype_%.riscv: gemm_numeric_capture_dtype_%.o $(libgloss)
	$(GCC) $(LDFLAGS) $< -o $@

.PHONY: numeric-gemm numeric-gemm-batch generate-numeric-gemm-cases
generate-numeric-gemm-cases:
	python3 generate_numeric_gemm_cases.py --dtypes "$(NUMERIC_DTYPES)"

numeric-gemm: generate-numeric-gemm-cases $(addsuffix .riscv,$(NUMERIC_PROGRAMS))

numeric-gemm-batch: $(addsuffix .riscv,$(NUMERIC_BATCH_PROGRAMS))

# gcc get_test.c -o get_value
get_matrix_value: get_matrix_test.c
	$(CC) -o $@ $^

get_conv_value: get_conv_test.c
	$(CC) -o $@ $^

#################################
# Recipes
#################################

.PHONY: clean
clean:
	rm -f *.riscv *.o *.dump *.S
	$(if $(libgloss),rm -rf $(libgloss_builddir)/)

.PHONY: default
default: $(addsuffix .riscv, $(PROGRAMS))

.PHONY: dumps
dumps: $(addsuffix .dump, $(PROGRAMS))
