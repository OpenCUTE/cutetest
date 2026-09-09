#!/usr/bin/env python3
"""Turn +FPE_CAPTURE output into C-model and standalone-SV replay vectors."""

import argparse
import re
import subprocess
from collections import defaultdict
from pathlib import Path


CMODE_DTYPE = {7: 57, 8: 63, 9: 9, 10: 10}
SCALE_BYTES = {7: 1, 8: 1, 9: 4, 10: 2}

INPUT_RE = re.compile(
    r"FPE_CAPTURE_INPUT path=(?P<path>\S+) seq=(?P<seq>\d+) time=(?P<time>\d+) "
    r"opcode=(?P<opcode>\d+) A=(?P<a>[0-9a-fA-F]{64}) "
    r"B=(?P<b>[0-9a-fA-F]{64}) C=(?P<c>[0-9a-fA-F]{8}) "
    r"AS=(?P<as>[0-9a-fA-F]{8}) BS=(?P<bs>[0-9a-fA-F]{8})"
)
OUTPUT_RE = re.compile(
    r"FPE_CAPTURE_OUTPUT path=(?P<path>\S+) seq=(?P<seq>\d+) time=(?P<time>\d+) "
    r"D=(?P<d>[0-9a-fA-F]{8})"
)


def read_capture(path: Path):
    inputs = defaultdict(list)
    outputs = defaultdict(list)
    order = []
    text = path.read_text(errors="replace")
    # The RISC-V UART can print a progress message while Verilator is emitting
    # one $display line.  Remove that message before parsing the wrapper log.
    text = re.sub(
        r"cutenumeric GEMM dtype .*?\n(?:numeric GEMM dtype .*?\n)?",
        "cute",
        text,
    )
    for line in text.splitlines():
        match = INPUT_RE.search(line)
        if match:
            entry = {key: value.lower() for key, value in match.groupdict().items()}
            entry["seq"] = int(entry["seq"])
            if entry["path"] not in inputs:
                order.append(entry["path"])
            inputs[entry["path"]].append(entry)
            continue
        match = OUTPUT_RE.search(line)
        if match:
            entry = {key: value.lower() for key, value in match.groupdict().items()}
            entry["seq"] = int(entry["seq"])
            outputs[entry["path"]].append(entry)
    return order, inputs, outputs


def cmodel_result(oracle: Path, dtype: int, entry: dict[str, str]) -> str:
    # The SV vector is written MSB-first.  FPE C-model operand dumps are raw
    # byte order, so the 256-bit A/B buses must be reversed before replay.
    a_raw = bytes.fromhex(entry["a"])[::-1]
    b_raw = bytes.fromhex(entry["b"])[::-1]
    scale_bytes = SCALE_BYTES[dtype]
    a_scale_raw = bytes.fromhex(entry["as"])[-scale_bytes:]
    b_scale_raw = bytes.fromhex(entry["bs"])[-scale_bytes:]
    command = [
        str(oracle), str(CMODE_DTYPE[dtype]), "256", entry["c"],
        a_raw.hex(), b_raw.hex(), a_scale_raw.hex(), b_scale_raw.hex(),
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return completed.stdout.strip().lower()


def write_lines(path: Path, entries: list[dict[str, str]], key: str) -> None:
    path.write_text("".join(f"{entry[key]}\n" for entry in entries))


def consecutive(entries: list[dict[str, str]]) -> bool:
    return [entry["seq"] for entry in entries] == list(range(len(entries)))


def input_signature(entries: list[dict[str, str]]) -> list[tuple[str, ...]]:
    return [
        (entry["opcode"], entry["a"], entry["b"], entry["c"], entry["as"], entry["bs"])
        for entry in entries
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-log", type=Path, required=True)
    parser.add_argument("--dtype", type=int, choices=sorted(CMODE_DTYPE), required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--instance",
        help="exact captured instance path; defaults to the PE named Matrix_pe",
    )
    args = parser.parse_args()

    if not args.oracle.is_file():
        raise SystemExit(f"missing C-model oracle: {args.oracle}")

    order, inputs, outputs = read_capture(args.capture_log)
    if not order:
        raise SystemExit("no FPE_CAPTURE_INPUT records found")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    normalized_inputs = {}
    normalized_outputs = {}
    for instance in order:
        input_entries = sorted(inputs[instance], key=lambda entry: entry["seq"])
        output_entries = sorted(outputs[instance], key=lambda entry: entry["seq"])
        if not input_entries or len(input_entries) != len(output_entries):
            raise SystemExit(
                f"{instance}: captured {len(input_entries)} inputs and {len(output_entries)} outputs"
            )
        if not consecutive(input_entries) or not consecutive(output_entries):
            raise SystemExit(
                f"{instance}: non-consecutive capture sequence numbers"
            )
        for entry in input_entries:
            if int(entry["opcode"]) != args.dtype:
                raise SystemExit(f"{instance}: opcode {entry['opcode']} does not match dtype {args.dtype}")
        normalized_inputs[instance] = input_entries
        normalized_outputs[instance] = output_entries

    if args.instance:
        if args.instance not in normalized_inputs:
            raise SystemExit(f"requested instance not present: {args.instance}")
        selected = args.instance
    else:
        selected = next((path for path in order if path.endswith(".Matrix_pe")), order[0])

    selected_inputs = normalized_inputs[selected]
    selected_expected = [cmodel_result(args.oracle, args.dtype, entry) for entry in selected_inputs]
    selected_outputs = normalized_outputs[selected]
    selected_actual = [entry["d"] for entry in selected_outputs]
    mismatches = [
        index for index, (expected, actual) in enumerate(zip(selected_expected, selected_actual))
        if expected != actual
    ]
    same_inputs = [
        instance for instance in order
        if input_signature(normalized_inputs[instance]) != input_signature(selected_inputs)
    ]
    same_outputs = [
        instance for instance in order
        if [entry["d"] for entry in normalized_outputs[instance]] != selected_actual
    ]
    vectors = args.out_dir / "standalone_vectors"
    vectors.mkdir(exist_ok=True)
    write_lines(vectors / "A.txt", selected_inputs, "a")
    write_lines(vectors / "B.txt", selected_inputs, "b")
    write_lines(vectors / "C.txt", selected_inputs, "c")
    write_lines(vectors / "A_scale.txt", selected_inputs, "as")
    write_lines(vectors / "B_scale.txt", selected_inputs, "bs")
    (vectors / "D.txt").write_text("".join(f"{value}\n" for value in selected_expected))
    report = [
        f"selected_instance={selected}",
        f"instance_count={len(order)}",
        f"transaction_count={len(selected_inputs)}",
        f"unique_input_transactions={len(set(input_signature(selected_inputs)))}",
        f"other_instances_with_different_inputs={len(same_inputs)}",
        f"other_instances_with_different_outputs={len(same_outputs)}",
        f"cmodel_bit_exact_mismatch_count={len(mismatches)}",
        f"standalone_vectors={vectors}",
    ]
    if mismatches:
        first = mismatches[0]
        entry = selected_inputs[first]
        report.extend([
            f"first_cmodel_bit_exact_mismatch_txn={first}",
            f"first_cmodel=0x{selected_expected[first]}",
            f"first_sv_in_gemm=0x{selected_actual[first]}",
            f"first_input_A=0x{entry['a']}",
            f"first_input_B=0x{entry['b']}",
            f"first_input_C=0x{entry['c']}",
            f"first_input_AS=0x{entry['as']}",
            f"first_input_BS=0x{entry['bs']}",
        ])
    report.extend(
        f"txn={index} cmodel=0x{expected} sv_in_gemm=0x{actual} match={str(expected == actual).lower()}"
        for index, (expected, actual) in enumerate(zip(selected_expected, selected_actual))
    )
    (args.out_dir / "capture_report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report[:18]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
