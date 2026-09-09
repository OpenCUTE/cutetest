#!/usr/bin/env python3
"""将 CMemoryLoader 的写回 trace 与生成时的 C-model GEMM golden 逐元素比较。

该脚本不通过 RISC-V CPU 回读 D，而是直接解析 CUTE 的 CMemoryLoader Store
调试日志。这样验证的是 CUTE 写回到系统内存的数据，且不会受到 CPU L1 cache
或缓存可见性时序的影响。
"""

import argparse
import ast
import re
import sys
from pathlib import Path


def parse_define(header: str, name: str) -> int:
    """从自动生成的 C 头文件读取一个十进制 #define 常量。"""
    match = re.search(rf"^#define\s+{name}\s+(\d+)\s*$", header, re.MULTILINE)
    if not match:
        raise ValueError(f"missing #define {name}")
    return int(match.group(1))


def parse_golden(header: str):
    """提取二维 gloden_c 数组，并安全转换为 Python 的二维整数列表。

    gloden_c 是测试程序沿用的历史拼写；它保存每个 D[row][column] 的 32-bit
    原始结果。ast.literal_eval 只接受字面量，不会执行头文件里的任意代码。
    """
    match = re.search(
        r"static\s+int\s+gloden_c\[\d+\]\[\d+\][^=]*=\s*(\{.*?\});",
        header,
        re.DOTALL,
    )
    if not match:
        raise ValueError("could not find gloden_c in generated header")
    return ast.literal_eval(match.group(1).replace("{", "[").replace("}", "]"))


def main() -> int:
    # trace 是启用 CML debug 的仿真 .out；header 必须是生成该次仿真输入时的
    # 同一份头文件。Makefile 的 gemm-run 会将两者一同快照到 results/ 目录。
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument(
        "--base-address",
        type=lambda text: int(text, 0),
        help="D[0][0] 的运行时虚拟地址；省略时使用第一条 D store 地址",
    )
    args = parser.parse_args()

    # 从头文件恢复矩阵形状、D 的 byte stride、CUTE opcode、C-model dtype 和
    # 逐元素 golden。该脚本不假定矩阵一定为 64x64，尺寸以头文件宏为准。
    header = args.header.read_text()
    matrix_m = parse_define(header, "APPLICATION_M")
    matrix_n = parse_define(header, "APPLICATION_N")
    stride_d = parse_define(header, "STRIDE_D")
    transpose_result = parse_define(header, "TRANSPOSE_RESULT")
    cute_opcode = parse_define(header, "ELEMENT_TYPE")
    cmodel_dtype = parse_define(header, "CMODEL_DTYPE")
    golden = parse_golden(header)
    if len(golden) != matrix_m or any(len(row) != matrix_n for row in golden):
        raise ValueError("gloden_c dimensions do not match APPLICATION_M/N")

    # CML debug 日志中的每条 512-bit 写请求记录目标虚拟地址和 128 hex 字符的
    # RequestData。正则只抓 CMemoryLoader_Store 的行，避免混入其他模块访存。
    writes = re.findall(
        r"CMemoryLoader_Store<[^\n]*?WriteRequest: RequestVirtualAddr=\s*"
        r"([0-9a-fA-F]+),.*?RequestData:([0-9a-fA-F]+)",
        args.trace.read_text(),
    )
    if not writes:
        raise ValueError("no CMemoryLoader write requests found; use a CML debug config")

    # D 矩阵的第一个写请求应指向物理输出数组的 [0][0]，以它为基址把虚拟地址转换为二维
    # 矩阵坐标。若 trace 中夹杂其他存储或首地址不是 D 基址，下面的范围和
    # 完整性检查会报错，而不会给出错误的 PASS。
    base_address = args.base_address if args.base_address is not None else int(writes[0][0], 16)
    output_rows = matrix_n if transpose_result else matrix_m
    output_columns = matrix_m if transpose_result else matrix_n
    seen = set()
    compared = 0
    # 一个请求写入 512 bit = 16 个 32-bit D 元素。逐请求还原其写入位置。
    for request_index, (address_text, data_text) in enumerate(writes):
        address = int(address_text, 16)
        offset = address - base_address
        if offset < 0 or offset % 4:
            raise ValueError(f"invalid write address 0x{address:x} at request {request_index}")
        # 先按 D 的行 stride 找到行号，再把行内字节偏移换算为 FP32/INT32 列号。
        row, byte_in_row = divmod(offset, stride_d)
        column = byte_in_row // 4
        # 每 8 个十六进制字符是一项 32-bit 数据。日志按 MSW -> LSW 文本输出，
        # 而地址最低处应对应矩阵最左侧元素，因此在下面按 reversed(words) 遍历。
        words = [data_text[index : index + 8] for index in range(0, len(data_text), 8)]
        if len(words) != 16:
            raise ValueError(
                f"request {request_index} has {len(words)} words; expected 16 for a 512-bit store"
            )

        # Trace 文本最高有效 word 在前；CUTE 低地址 element 0 位于最低有效 word。
        # 反转后 lane=0 才对应 address + 0、即当前行的起始列。
        for lane, word in enumerate(reversed(words)):
            current_column = column + lane
            if row >= output_rows or current_column >= output_columns:
                raise ValueError(
                    f"out-of-range write: request={request_index} row={row} column={current_column}"
                )
            # 既不允许同一个 D 元素被重复写，也不允许遗漏元素；这能发现地址
            # 计算或 store 调度错误，即使某些重复写的数值恰好相同。
            coordinate = (row, current_column)
            if coordinate in seen:
                raise ValueError(f"duplicate write: row={row} column={current_column}")
            seen.add(coordinate)

            # transpose=1 时物理 D[row][column] 保存逻辑结果
            # golden[column][row]；transpose=0 则保持普通的 golden[row][column]。
            golden_row, golden_column = (
                (current_column, row) if transpose_result else (row, current_column)
            )

            # 逐 bit 比较，不把 int32/FP32 转成 Python 浮点数。这样符号位、NaN
            # payload、正负零和所有尾数位都必须与 C-model golden 完全一致。
            actual = int(word, 16)
            expected = golden[golden_row][golden_column] & 0xffffffff
            if actual != expected:
                print(
                    f"FAIL request={request_index} physical=({row},{current_column}) "
                    f"golden=({golden_row},{golden_column}) "
                    f"actual=0x{actual:08x} expected=0x{expected:08x} "
                    f"address=0x{address + lane * 4:x}"
                )
                return 1
            compared += 1

    # 只有恰好比较完 M*N 个互异位置才允许 PASS；少写任意一个元素均视为错误。
    expected_count = matrix_m * matrix_n
    if compared != expected_count:
        raise ValueError(f"compared {compared} outputs, expected {expected_count}")

    print(
        f"PASS: {compared} GEMM outputs are bit-exact against the C-model golden "
        f"(CUTE opcode={cute_opcode}, C-model dtype={cmodel_dtype})"
    )
    return 0


if __name__ == "__main__":
    try:
        # 退出码约定：0=通过，1=数值不匹配，2=输入文件/trace 格式异常。
        sys.exit(main())
    except (OSError, SyntaxError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)
