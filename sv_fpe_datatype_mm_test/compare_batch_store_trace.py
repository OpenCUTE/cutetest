#!/usr/bin/env python3
"""比较连续提交的多条 GEMM 宏任务。

不能按 ``Store D Tensor Start`` 的数量划分任务：转置或多 tile 任务可能被
CMemoryLoader 拆成多个 D-store 子任务。batch RISC-V 程序会在 UART 中打印每个
任务 D[0][0] 的实际地址和完整字节范围；本脚本以该范围筛选所有写请求，再复用
单任务比较器完成逐 bit golden 检查。
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--uart", type=Path, required=True)
    parser.add_argument("--headers", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    trace = args.trace.read_text()
    uart = args.uart.read_text()
    # key 是 batch 中的逻辑 case 序号，value 是 (D 基址, D 数组总字节数)。
    # 地址来自 RISC-V 程序，而非 host 的链接地址猜测。
    ranges = {}
    for index_text, address_text, bytes_text in re.findall(
        r"BATCH_D_RANGE case=(\d+) base=([0-9a-fA-F]+) bytes=(\d+)", uart
    ):
        ranges[int(index_text)] = (int(address_text, 16), int(bytes_text))
    if len(ranges) != len(args.headers):
        raise ValueError(
            f"found {len(ranges)} UART D ranges, expected {len(args.headers)}"
        )

    # CMemoryLoader_Store 的 WriteRequest 是唯一的 D 写回来源。每个请求的
    # 512-bit 数据都属于一个由 UART 打印的、不重叠的 D 地址范围。
    # 保留所有任务的 Store write request，后面按 D 地址范围归类。不能只取
    # 相邻日志段，因为执行/写回时间顺序与宏任务边界并非一一对应。
    write_lines = [
        line for line in trace.splitlines()
        if "[CMemoryLoader_Store<" in line and "WriteRequest: RequestVirtualAddr=" in line
    ]

    single = Path(__file__).with_name("compare_store_trace.py")
    with tempfile.TemporaryDirectory(prefix="cute_batch_trace_") as temp_dir:
        for index, header in enumerate(args.headers):
            segment = Path(temp_dir) / f"case_{index}.out"
            base_address, bytes_count = ranges[index]
            end_address = base_address + bytes_count
            # 对于标准 512-bit 外部总线，一个请求覆盖 16 个 D 元素。请求起始
            # 地址必定位于本任务 D 物理数组内；compare_store_trace.py 继续检查
            # 每个元素是否恰好出现一次、是否越界以及是否匹配 golden。
            selected = []
            for line in write_lines:
                match = re.search(r"RequestVirtualAddr=\s*([0-9a-fA-F]+),", line)
                if not match:
                    continue
                address = int(match.group(1), 16)
                if base_address <= address < end_address:
                    selected.append(line)
            if not selected:
                raise ValueError(f"case {index} has no D stores in its UART address range")
            segment.write_text("\n".join(selected) + "\n")
            result = subprocess.run(
                [
                    sys.executable, str(single), "--trace", str(segment),
                    "--header", str(header), "--base-address", hex(base_address),
                ],
                text=True,
                capture_output=True,
            )
            sys.stdout.write(
                f"== batch case {index} ({header.name}, D=0x{base_address:x}, bytes={bytes_count}) ==\n"
            )
            sys.stdout.write(result.stdout)
            sys.stderr.write(result.stderr)
            if result.returncode:
                return result.returncode
    print(f"PASS: {len(args.headers)} consecutive GEMM macro tasks are bit-exact")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
