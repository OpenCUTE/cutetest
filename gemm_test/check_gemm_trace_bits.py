#!/usr/bin/env python3
"""Compare CMemoryLoader trace words with a little-endian bit-exact golden file."""

import argparse
import re
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--golden", type=Path, required=True)
    parser.add_argument("--m", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()

    golden = args.golden.read_bytes()
    expected_bytes = args.m * args.n * 4
    if len(golden) != expected_bytes:
        raise ValueError(f"golden is {len(golden)} bytes, expected {expected_bytes}")

    trace = args.trace.read_text()
    start = re.search(
        r"Store D Tensor Start, Tensor_Block_BaseAddr:\s*([0-9a-fA-F]+),"
        r"\s*ApplicationTensor_D_Stride_M:\s*([0-9a-fA-F]+)",
        trace,
    )
    if not start:
        raise ValueError("CMemoryLoader store base address and stride were not found")
    base_addr = int(start.group(1), 16)
    stride = int(start.group(2), 16)
    if stride != args.m * 4:
        raise ValueError(f"trace D stride is {stride}, expected {args.m * 4}")

    stores = re.findall(
        r"CMemoryLoader_Store<[^\n]*?WriteRequest: RequestVirtualAddr=\s*"
        r"([0-9a-fA-F]+),.*?RequestData:([0-9a-fA-F]+)",
        trace,
    )
    if not stores:
        raise ValueError("no CMemoryLoader write requests found")

    seen = set()
    compared = 0
    for request_index, (address_text, data_text) in enumerate(stores):
        address = int(address_text, 16)
        offset = address - base_addr
        if offset < 0 or offset % 4:
            raise ValueError(f"invalid store address 0x{address:x} at request {request_index}")
        row, row_offset = divmod(offset, stride)
        column = row_offset // 4
        words = [data_text[index : index + 8] for index in range(0, len(data_text), 8)]
        if len(words) != 16:
            raise ValueError(f"request {request_index} has {len(words)} words, expected 16")

        for lane, word in enumerate(reversed(words)):
            current_column = column + lane
            if row >= args.n or current_column >= args.m:
                raise ValueError(
                    f"out-of-range write at request {request_index}: row={row} column={current_column}"
                )
            coordinate = (row, current_column)
            if coordinate in seen:
                raise ValueError(f"duplicate write for row={row} column={current_column}")
            seen.add(coordinate)

            got = int(word, 16)
            golden_index = (row * args.m + current_column) * 4
            expected = int.from_bytes(golden[golden_index : golden_index + 4], "little")
            if got != expected:
                print(
                    f"FAIL request={request_index} row={row} column={current_column} "
                    f"got=0x{got:08x} expected=0x{expected:08x} "
                    f"address=0x{address + lane * 4:x}"
                )
                return 1
            compared += 1

    expected_count = args.m * args.n
    if compared != expected_count or len(seen) != expected_count:
        raise ValueError(
            f"incomplete coverage: compared={compared}, unique={len(seen)}, expected={expected_count}"
        )
    print(f"PASS compared {compared} bit-exact GEMM outputs across {len(stores)} CMemoryLoader writes")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
