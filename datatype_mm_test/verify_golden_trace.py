#!/usr/bin/env python3
"""Strictly compare an upstream datatype_mm_test golden header with a CML trace."""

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


def parse_golden(header: str, rows: int, columns: int) -> list[list[int]]:
    declaration = re.search(
        rf"static\s+int\s+gloden_c\[{rows}\]\[{columns}\][^=]*=", header
    )
    if not declaration:
        raise ValueError("could not find gloden_c initializer")

    start = header.find("{", declaration.end())
    if start < 0:
        raise ValueError("gloden_c initializer has no opening brace")

    depth = 0
    for index in range(start, len(header)):
        if header[index] == "{":
            depth += 1
        elif header[index] == "}":
            depth -= 1
            if depth == 0:
                matrix = ast.literal_eval(
                    header[start : index + 1].replace("{", "[").replace("}", "]")
                )
                if len(matrix) != rows or any(len(row) != columns for row in matrix):
                    raise ValueError("gloden_c dimensions do not match APPLICATION_M/N")
                return matrix
    raise ValueError("gloden_c initializer has unbalanced braces")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()

    header = args.header.read_text()
    rows = parse_define(header, "APPLICATION_M")
    columns = parse_define(header, "APPLICATION_N")
    golden = parse_golden(header, rows, columns)

    trace = args.trace.read_text()
    start = re.search(
        r"Store D Tensor Start, Tensor_Block_BaseAddr:\s*([0-9a-fA-F]+),"
        r"\s*ApplicationTensor_D_Stride_M:\s*([0-9a-fA-F]+)",
        trace,
    )
    if not start:
        raise ValueError("no CMemoryLoader D-store start record found")
    base_address = int(start.group(1), 16)
    stride = int(start.group(2), 16)
    if stride != columns * 4:
        raise ValueError(f"D stride is {stride} bytes, expected {columns * 4}")

    stores = re.findall(
        r"CMemoryLoader_Store<[^\n]*?WriteRequest: RequestVirtualAddr=\s*"
        r"([0-9a-fA-F]+),.*?RequestData:([0-9a-fA-F]+)",
        trace,
    )
    if not stores:
        raise ValueError("no CMemoryLoader D write requests found")

    seen: set[tuple[int, int]] = set()
    for request_index, (address_text, data_text) in enumerate(stores):
        address = int(address_text, 16)
        offset = address - base_address
        if offset < 0 or offset % 4:
            raise ValueError(f"invalid D-store address 0x{address:x} at request {request_index}")
        row, row_offset = divmod(offset, stride)
        column = row_offset // 4
        words = [data_text[index : index + 8] for index in range(0, len(data_text), 8)]
        if len(words) != 16:
            raise ValueError(
                f"request {request_index} has {len(words)} words, expected 16"
            )

        # RequestData is printed most-significant word first, while the first
        # destination element is carried by the least-significant word.
        for lane, word in enumerate(reversed(words)):
            current_column = column + lane
            if row >= rows or current_column >= columns:
                raise ValueError(
                    f"out-of-range D write at request {request_index}: "
                    f"row={row}, column={current_column}"
                )
            coordinate = (row, current_column)
            if coordinate in seen:
                raise ValueError(f"duplicate D write at row={row}, column={current_column}")
            seen.add(coordinate)

            actual = int(word, 16)
            expected = golden[row][current_column] & 0xFFFFFFFF
            if actual != expected:
                print(
                    f"FAIL request={request_index} row={row} column={current_column} "
                    f"address=0x{address + lane * 4:x} "
                    f"actual=0x{actual:08x} expected=0x{expected:08x}"
                )
                return 1

    expected_count = rows * columns
    if len(seen) != expected_count:
        raise ValueError(
            f"incomplete D coverage: got {len(seen)} elements, expected {expected_count}"
        )
    print(
        f"PASS {args.header.name}: compared {expected_count} bit-exact D elements "
        f"across {len(stores)} CMemoryLoader writes"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, SyntaxError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
