#!/usr/bin/env python3
"""Bit-exact CMemoryLoader trace checker for a batch of CUTE GEMM macro tasks."""

import argparse
import re
import sys
from pathlib import Path


START_PATTERN = re.compile(
    r"\[CMemoryLoader_Start<[^\n]*?\]Store D Tensor Start, Tensor_Block_BaseAddr:\s*([0-9a-fA-F]+),"
    r"\s*ApplicationTensor_D_Stride_M:\s*([0-9a-fA-F]+)"
)
WRITE_PATTERN = re.compile(
    r"CMemoryLoader_Store<[^\n]*?WriteRequest: RequestVirtualAddr=\s*"
    r"([0-9a-fA-F]+),.*?RequestData:([0-9a-fA-F]+)"
)


def check_case(trace: str, start: re.Match, end: int, golden_word: int,
               m: int, n: int, case_index: int) -> int:
    base_addr = int(start.group(1), 16)
    stride = int(start.group(2), 16)
    if stride != m * 4:
        raise ValueError(f"case {case_index}: trace D stride {stride}, expected {m * 4}")

    stores = list(WRITE_PATTERN.finditer(trace, start.end(), end))
    if not stores:
        raise ValueError(f"case {case_index}: no CMemoryLoader writes")

    seen = set()
    for request_index, match in enumerate(stores):
        address = int(match.group(1), 16)
        data_text = match.group(2)
        offset = address - base_addr
        if offset < 0 or offset % 4:
            raise ValueError(f"case {case_index}: invalid address 0x{address:x}")
        row, row_offset = divmod(offset, stride)
        column = row_offset // 4
        words = [data_text[index:index + 8] for index in range(0, len(data_text), 8)]
        if len(words) != 16:
            raise ValueError(f"case {case_index} request {request_index}: {len(words)} words")

        for lane, word in enumerate(reversed(words)):
            current_column = column + lane
            if row >= n or current_column >= m:
                raise ValueError(
                    f"case {case_index}: out-of-range write row={row} col={current_column}"
                )
            coordinate = (row, current_column)
            if coordinate in seen:
                raise ValueError(f"case {case_index}: duplicate write {coordinate}")
            seen.add(coordinate)
            got = int(word, 16)
            if got != golden_word:
                print(
                    f"FAIL case={case_index} request={request_index} row={row} "
                    f"column={current_column} got=0x{got:08x} expected=0x{golden_word:08x} "
                    f"address=0x{address + lane * 4:x}"
                )
                return 1

    expected = m * n
    if len(seen) != expected:
        raise ValueError(
            f"case {case_index}: coverage {len(seen)}, expected {expected}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--golden-words", type=Path, required=True)
    parser.add_argument("--cases", type=int, required=True)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=64)
    args = parser.parse_args()

    golden = args.golden_words.read_bytes()
    if len(golden) != args.cases * 4:
        raise ValueError(f"golden size {len(golden)}, expected {args.cases * 4}")
    trace = args.trace.read_text()
    starts = list(START_PATTERN.finditer(trace))
    if len(starts) != args.cases:
        raise ValueError(
            f"found {len(starts)} D-store phases, expected {args.cases}; "
            "the simulation likely stopped early"
        )

    compared = 0
    for case_index, start in enumerate(starts):
        end = starts[case_index + 1].start() if case_index + 1 < len(starts) else len(trace)
        golden_word = int.from_bytes(golden[case_index * 4:case_index * 4 + 4], "little")
        result = check_case(trace, start, end, golden_word, args.m, args.n, case_index)
        if result != 0:
            return result
        compared += args.m * args.n

    print(
        f"PASS compared {compared} bit-exact GEMM outputs across "
        f"{args.cases} independent macro tasks"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
