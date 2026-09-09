#!/usr/bin/env python3
"""Generate 64x64 CUTE GEMM inputs and C-model bit-exact golden outputs.

Each row of A and B repeats the same generated 64-element input row. This
keeps the case compact while exercising every one of the 16 MatrixTE PEs, the
scratchpads, optional scale loaders, and CMemoryLoader writeback path.
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


MATRIX_DIM = 64
APPLICATION_K = 64


@dataclass(frozen=True)
class DType:
    opcode: int
    name: str
    cmodel_dtype: int
    prefix: str
    element_bits: int
    uses_scale: bool = False


DTYPES = {
    0: DType(0, "I8I8I32", 0, "m16n8k32_s8_s8_to_fp32", 8),
    1: DType(1, "F16F16F32", 1, "m16n8k16_fp16_fp16_to_fp32", 16),
    2: DType(2, "BF16BF16F32", 2, "m16n8k16_bf16_bf16_to_fp32", 16),
    3: DType(3, "TF32TF32F32", 3, "m16n8k8_tf32_tf32_to_fp32", 32),
    4: DType(4, "I8U8I32", 4, "m16n8k32_s8_u8_to_fp32", 8),
    5: DType(5, "U8I8I32", 5, "m16n8k32_u8_s8_to_fp32", 8),
    6: DType(6, "U8U8I32", 6, "m16n8k32_u8_u8_to_fp32", 8),
    7: DType(7, "MXFP8E4M3F32", 57, "m16n8k32_mxe4m3_mxe4m3_to_fp32", 8, True),
    8: DType(8, "MXFP8E5M2F32", 63, "m16n8k32_mxe5m2_mxe5m2_to_fp32", 8, True),
    9: DType(9, "NVFP4F32", 9, "m16n8k64_nvfp4_nvfp4_to_fp32_b32", 4, True),
    10: DType(10, "MXFP4F32", 10, "m16n8k64_mxfp4_mxfp4_to_fp32_b32", 4, True),
    11: DType(11, "FP8E4M3F32", 32, "m16n8k32_e4m3_e4m3_to_fp32", 8),
    12: DType(12, "FP8E5M2F32", 38, "m16n8k32_e5m2_e5m2_to_fp32", 8),
}


def workspace_from_cute_root(cute_root: Path) -> Path:
    # <workspace>/third_party/CUTE
    return cute_root.parent.parent


def byte_initializer(data: bytes, width: int = 16) -> str:
    rows = []
    for start in range(0, len(data), width):
        rows.append(",".join(f"0x{value:02x}" for value in data[start : start + width]))
    return ",\n  ".join(rows)


def array_initializer(row: bytes, count: int) -> str:
    contents = byte_initializer(row)
    return ",\n".join(f"  {{{contents}}}" for _ in range(count))


def read_record(path: Path, record_index: int, record_bytes: int) -> bytes:
    data = path.read_bytes()
    start = record_index * record_bytes
    end = start + record_bytes
    if end > len(data):
        raise ValueError(f"{path} does not contain record {record_index}")
    return data[start:end]


def build_oracle(source_dir: Path, output: Path) -> None:
    command = [
        "c++", "-x", "c++", "-std=c++11", "-O2", "-DNVIDIA_ON=0",
        f"-I{source_dir}",
        str(Path(__file__).with_name("cmodel_fmac_oracle.cpp")),
        "-o", str(output),
    ]
    subprocess.run(command, check=True)


def run_oracle(oracle: Path, dtype: DType, c_bits: int, a: bytes, b: bytes,
               a_scale: bytes, b_scale: bytes) -> int:
    command = [
        str(oracle), str(dtype.cmodel_dtype), "256", f"{c_bits:08x}",
        a.hex(), b.hex(), a_scale.hex(), b_scale.hex(),
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return int(completed.stdout.strip(), 16)


def write_case(case_dir: Path, dtype: DType, output_dir: Path, scale_dir: Path,
               oracle: Path) -> None:
    vector_bytes = 32
    segments = APPLICATION_K * dtype.element_bits // (vector_bytes * 8)
    if segments <= 0:
        raise ValueError(f"invalid segment count for {dtype.name}")

    a_path = output_dir / f"{dtype.prefix}_a_double.bin.log"
    b_path = output_dir / f"{dtype.prefix}_b_double.bin.log"
    c_path = output_dir / f"{dtype.prefix}_c_double.bin.log"
    a_chunks = [read_record(a_path, index, vector_bytes) for index in range(segments)]
    b_chunks = [read_record(b_path, index, vector_bytes) for index in range(segments)]
    c_initial = int.from_bytes(read_record(c_path, 0, 4), "little")

    if dtype.uses_scale:
        a_scale_path = scale_dir / f"{dtype.prefix}_a_double.bin.log"
        b_scale_path = scale_dir / f"{dtype.prefix}_b_double.bin.log"
        scale_bytes = a_scale_path.stat().st_size // 1000
        if scale_bytes <= 0 or b_scale_path.stat().st_size // 1000 != scale_bytes:
            raise ValueError(f"invalid scale dump for {dtype.name}")
        a_scale_chunks = [read_record(a_scale_path, index, scale_bytes) for index in range(segments)]
        b_scale_chunks = [read_record(b_scale_path, index, scale_bytes) for index in range(segments)]
    else:
        scale_bytes = 0
        a_scale_chunks = [b"" for _ in range(segments)]
        b_scale_chunks = [b"" for _ in range(segments)]

    result = c_initial
    for index in range(segments):
        result = run_oracle(oracle, dtype, result, a_chunks[index], b_chunks[index],
                            a_scale_chunks[index], b_scale_chunks[index])

    a_row = b"".join(a_chunks)
    b_row = b"".join(b_chunks)
    a_scale_row = b"".join(a_scale_chunks)
    b_scale_row = b"".join(b_scale_chunks)
    c_row = c_initial.to_bytes(4, "little") * MATRIX_DIM
    d_row = bytes(MATRIX_DIM * 4)
    golden = result.to_bytes(4, "little") * (MATRIX_DIM * MATRIX_DIM)

    header = case_dir / f"dtype_{dtype.opcode}.h"
    header.write_text(
        "// Generated by generate_numeric_gemm_cases.py. Do not edit.\n"
        f"#define APPLICATION_M {MATRIX_DIM}\n"
        f"#define APPLICATION_N {MATRIX_DIM}\n"
        f"#define APPLICATION_K {APPLICATION_K}\n"
        f"#define CUTE_DTYPE {dtype.opcode}\n"
        f"#define CUTE_DTYPE_NAME \"{dtype.name}\"\n"
        f"#define A_STRIDE_BYTES {len(a_row)}\n"
        f"#define B_STRIDE_BYTES {len(b_row)}\n"
        f"#define C_STRIDE_BYTES {len(c_row)}\n"
        f"#define D_STRIDE_BYTES {len(d_row)}\n"
        f"#define USES_SCALE {1 if dtype.uses_scale else 0}\n"
        f"#define ASCALE_STRIDE_BYTES {len(a_scale_row)}\n"
        f"#define BSCALE_STRIDE_BYTES {len(b_scale_row)}\n"
        "static unsigned char a[APPLICATION_M][A_STRIDE_BYTES] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(a_row, MATRIX_DIM)}\n}};\n"
        "static unsigned char b[APPLICATION_N][B_STRIDE_BYTES] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(b_row, MATRIX_DIM)}\n}};\n"
        "static unsigned char c[APPLICATION_M][C_STRIDE_BYTES] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(c_row, MATRIX_DIM)}\n}};\n"
        "static unsigned char d[APPLICATION_N][D_STRIDE_BYTES] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(d_row, MATRIX_DIM)}\n}};\n"
        "static unsigned char a_scale[APPLICATION_M][ASCALE_STRIDE_BYTES ? ASCALE_STRIDE_BYTES : 1] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(a_scale_row or bytes([0]), MATRIX_DIM)}\n}};\n"
        "static unsigned char b_scale[APPLICATION_N][BSCALE_STRIDE_BYTES ? BSCALE_STRIDE_BYTES : 1] __attribute__((aligned(256))) = {\n"
        f"{array_initializer(b_scale_row or bytes([0]), MATRIX_DIM)}\n}};\n"
    )
    (case_dir / f"dtype_{dtype.opcode}.golden.bin").write_bytes(golden)
    (case_dir / f"dtype_{dtype.opcode}.metadata").write_text(
        f"opcode={dtype.opcode}\nname={dtype.name}\nsegments={segments}\n"
        f"c_initial=0x{c_initial:08x}\nexpected=0x{result:08x}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtypes", default=" ".join(str(key) for key in DTYPES))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    selected = [int(value) for value in args.dtypes.split()]
    unknown = [value for value in selected if value not in DTYPES]
    if unknown:
        raise SystemExit(f"CUTE system GEMM only supports dtype 0-12; got {unknown}")

    test_dir = Path(__file__).resolve().parent
    cute_root = test_dir.parent.parent
    workspace = workspace_from_cute_root(cute_root)
    cmodel_dir = workspace / "fpe" / "cmodel" / "necessary_source"
    compare_runs = workspace / "fpe" / "rtl_cmodel_compare" / "runs"
    case_dir = test_dir / "numeric_cases"
    case_dir.mkdir(exist_ok=True)
    oracle = case_dir / "cmodel_fmac_oracle"

    if args.force or not oracle.exists() or oracle.stat().st_mtime < Path(__file__).with_name("cmodel_fmac_oracle.cpp").stat().st_mtime:
        build_oracle(cmodel_dir, oracle)

    for opcode in selected:
        dtype = DTYPES[opcode]
        run_dir = compare_runs / f"dtype_{opcode}_seed_1_count_1000"
        output_dir = run_dir / "cmode_output"
        scale_dir = run_dir / "cmode_scale"
        if not output_dir.is_dir() or not scale_dir.is_dir():
            raise SystemExit(f"missing verified C-model vectors for dtype {opcode}: {run_dir}")
        write_case(case_dir, dtype, output_dir, scale_dir, oracle)
        print(f"generated dtype {opcode} ({dtype.name})")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
