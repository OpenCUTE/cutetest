#!/usr/bin/env python3
"""Compare CMemoryLoader writeback trace data with a software GEMM reference."""

import argparse
import ast
import re
import sys
from pathlib import Path


def parse_define(header: str, name: str) -> int:
    match = re.search(rf"^#define\s+{name}\s+(\d+)\s*$", header, re.MULTILINE)
    if not match:
        raise ValueError(f"missing #define {name}")
    return int(match.group(1))


def parse_c_matrix(header: str, name: str):
    match = re.search(
        rf"static\s+char\s+{name}\[\d+\]\[\d+\][^=]*=\s*(\{{.*?\}});",
        header,
        re.DOTALL,
    )
    if not match:
        raise ValueError(f"could not find {name} initializer")
    return ast.literal_eval(match.group(1).replace("{", "[").replace("}", "]"))


def as_signed_32(hex_word: str) -> int:
    value = int(hex_word, 16)
    return value - (1 << 32) if value & (1 << 31) else value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    args = parser.parse_args()

    header = args.header.read_text()
    app_m = parse_define(header, "APPLICATION_M")
    app_n = parse_define(header, "APPLICATION_N")
    app_k = parse_define(header, "APPLICATION_K")
    transpose_result = parse_define(header, "TRANSPOSE_RESULT")
    a_data = [value for row in parse_c_matrix(header, "a") for value in row]
    b_data = [value for row in parse_c_matrix(header, "b") for value in row]

    if len(a_data) < app_m * app_k or len(b_data) < app_n * app_k:
        raise ValueError("input arrays are smaller than the configured GEMM")

    def expected_value(output_row: int, output_column: int) -> int:
        # The accelerator receives raw pointers plus APPLICATION_K byte strides.
        # Do not use C's declared 2-D array stride here: it is larger than the
        # application stride in this generated test header.
        a_row, b_row = (
            (output_column, output_row)
            if transpose_result
            else (output_row, output_column)
        )
        return sum(
            a_data[a_row * app_k + k] * b_data[b_row * app_k + k]
            for k in range(app_k)
        )

    trace = args.trace.read_text()
    start = re.search(
        r"Store D Tensor Start, Tensor_Block_BaseAddr:\s*([0-9a-fA-F]+),"
        r"\s*ApplicationTensor_D_Stride_M:\s*([0-9a-fA-F]+)",
        trace,
    )
    if not start:
        raise ValueError("could not find CMemoryLoader store base address and stride")
    base_addr = int(start.group(1), 16)
    d_stride = int(start.group(2), 16)

    if d_stride != app_n * 4:
        raise ValueError(
            f"trace D stride is {d_stride} bytes, expected {app_n * 4} bytes"
        )

    stores = re.findall(
        r"CMemoryLoader_Store<[^\n]*?WriteRequest: RequestVirtualAddr=\s*"
        r"([0-9a-fA-F]+),.*?RequestData:([0-9a-fA-F]+)",
        trace,
    )
    if not stores:
        raise ValueError("no CMemoryLoader store requests found")

    seen = set()
    compared = 0
    for request_index, (addr_text, data_text) in enumerate(stores):
        addr = int(addr_text, 16)
        offset = addr - base_addr
        if offset < 0 or offset % 4:
            raise ValueError(f"invalid store address 0x{addr:x} at request {request_index}")

        row, row_offset = divmod(offset, d_stride)
        column = row_offset // 4
        words = [data_text[i : i + 8] for i in range(0, len(data_text), 8)]
        if len(words) != 16:
            raise ValueError(
                f"request {request_index} has {len(words)} words, expected 16"
            )

        # RequestData is printed most-significant word first; element zero is LSB.
        for lane, word in enumerate(reversed(words)):
            current_row = row
            current_column = column + lane
            if current_row >= app_n or current_column >= app_m:
                raise ValueError(
                    f"out-of-range write at request {request_index}: "
                    f"row={current_row} column={current_column}"
                )
            coordinate = (current_row, current_column)
            if coordinate in seen:
                raise ValueError(f"duplicate write for row={current_row} column={current_column}")
            seen.add(coordinate)

            got = as_signed_32(word)
            expected = expected_value(current_row, current_column)
            if got != expected:
                print(
                    "FAIL "
                    f"request={request_index} row={current_row} column={current_column} "
                    f"got={got} expected={expected} address=0x{addr + lane * 4:x}"
                )
                return 1
            compared += 1

    expected_count = app_m * app_n
    if compared != expected_count or len(seen) != expected_count:
        raise ValueError(
            f"incomplete coverage: compared={compared}, unique={len(seen)}, "
            f"expected={expected_count}"
        )

    print(
        f"PASS compared {compared} GEMM outputs across {len(stores)} "
        f"CMemoryLoader write requests"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, SyntaxError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
