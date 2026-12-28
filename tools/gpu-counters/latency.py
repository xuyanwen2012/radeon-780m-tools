#!/usr/bin/env python3
"""How long a wave waits for data: L0, GL1, L2 and memory, as the size of what is read grows.

    latency.py [--waves N,N,...] [--together N,N,...] [--lanes 32|64] [--blocks XxYxZ,...] [--linear] [--csv FILE] [KIB...]

Every wave follows a chain in random order: a trip starts only when the one before has brought its data. Columns:

    buffer         buffer_load of 8 bytes, all lanes read the same address: one cache line
    buffer 64      every lane reads its own 8 bytes, 64 of them side by side
    image          image_load from a 3D image of rgba16f, all lanes the same texel
    image 4x4x4    every lane reads its own texel of such a block
    image 16x1x4   the same for a block of 16 texels in a row and 4 slices
    scalar         s_buffer_load, through the small cache for scalar data

The numbers are cycles of the shader clock for one trip. They include about 10 cycles for the address in a buffer and 20
in an image, and at large sizes the time to look up the page of the address (TLB).

--waves       that run at the same time; 1 if not given. 192 waves of 64 lanes are 8 for each of the 24 SIMDs.
--together    loads, side by side, that are issued before the wave waits for them; 1 if not given
--blocks      the blocks of texels that the image columns read, one texel per lane, in place of those above
--linear      make the images with linear tiling, as ExecuTorch does on this GPU; if not given, the driver chooses (64 KiB blocks)

With more than one load under way a second table follows: GB/s of all waves together. It counts only the time in which
every wave was running, and is empty if there was no such time.
"""

import argparse
import csv
import fcntl
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path
from shutil import which

from tracing import without_tracing

HERE = Path(__file__).resolve().parent
LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"  # as in capture.py
SIZES = [
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    16384,
    32768,
    65536,
]
COLUMNS = {  # name: how the shader is compiled, the block of 8-byte elements that a load is about
    "buffer": ("", "16x1x1"),
    "buffer 64": ("", "64x1x1"),
    "image": ("-DIMAGE", "4x4x1"),
    "image 4x4x4": ("-DIMAGE", "4x4x4"),
    "image 16x1x4": ("-DIMAGE", "16x1x4"),
    "scalar": ("-DSCALAR", "16x1x1"),
}


def numbers(text: str) -> list[int]:
    return [int(number) for number in text.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--waves", type=numbers, default=[1])
    parser.add_argument("--together", type=numbers, default=[1])
    parser.add_argument("--lanes", type=int, default=64, choices=(32, 64), help="in a wave")
    parser.add_argument("--blocks", type=lambda text: text.split(","), help="of texels, such as 4x4x4,16x1x4")
    parser.add_argument("--linear", action="store_true", help="images with linear tiling, as ExecuTorch makes them")
    parser.add_argument("--csv", type=Path, help="write all numbers there, also the percentiles")
    parser.add_argument("kib", type=int, nargs="*", default=SIZES)
    options = parser.parse_args()
    columns = COLUMNS
    if options.blocks:
        columns = {f"image {block}": ("-DIMAGE", block) for block in options.blocks}
        columns = {f"buffer {options.lanes}": ("", f"{options.lanes}x1x1"), **columns}
    if options.linear:
        columns = {name.replace("image", "linear"): column for name, column in columns.items()}
    compiler = which("glslc") or max(Path.home().glob("vulkansdk/*/x86_64/bin/glslc"))
    found: dict[tuple[int, int, int, str], list[float]] = {}  # together, waves, KiB, column
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, LOCK.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for column, (define, block) in columns.items():
            code = Path(folder, f"{column}.spv")
            command = [compiler, "--target-env=vulkan1.3", "-O", *([define] if define else [])]
            subprocess.run([*command, HERE / "latency.comp", "-o", code], check=True)
            for together in options.together:
                node = 8 * prod(map(int, block.split("x"))) * together  # bytes
                sizes = [str(kib) for kib in options.kib if kib * 1024 >= 2 * node and kib * 1024 % node == 0]
                if not sizes:
                    continue
                command = [
                    HERE / "latency",
                    ("linear" if options.linear else "image") if "IMAGE" in define else "buffer",
                    code,
                    str(options.lanes),
                    block,
                ]
                command += [str(together), ",".join(map(str, options.waves)), *sizes]
                done = subprocess.run(command, env=without_tracing(), stdout=subprocess.PIPE, text=True, timeout=1800)
                if done.returncode:
                    sys.exit(f"{column}: latency returned {done.returncode}")
                for kib, waves, *values in map(str.split, done.stdout.splitlines()):
                    found[together, int(waves), int(kib), column] = [float(value) for value in values]

    for together in options.together:
        for waves in options.waves:
            print(f"\n{waves} waves of {options.lanes} lanes, cycles for one trip of {together} loads")
            print("     KiB" + "".join(f"{column:>14}" for column in columns) + "   ns, buffer      GHz")
            for kib in options.kib:
                row = [found.get((together, waves, kib, column)) for column in columns]
                cells = "".join(f"{cell[0]:14.0f}" if cell else " " * 14 for cell in row)
                print(f"{kib:8}{cells}" + (f"{row[0][3]:13.0f}{row[0][4]:9.2f}" if row[0] else ""))
            if waves * together == 1:
                continue
            print(f"\nthe same, GB/s of all {waves} waves\n     KiB" + "".join(f"{column:>14}" for column in columns))
            for kib in options.kib:
                row = [found.get((together, waves, kib, column)) for column in columns]
                print(
                    f"{kib:8}" + "".join(f"{cell[5]:14.1f}" if cell and cell[5] else " " * 14 for cell in row).rstrip()
                )
    if options.csv:
        with options.csv.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            head = [
                "lanes",
                "together",
                "waves",
                "kib",
                "kind",
                "cycles",
                "cycles_p5",
                "cycles_p95",
                "ns",
                "ghz",
                "gbps",
                "share",
            ]
            writer.writerow(head)
            writer.writerows([options.lanes, *key, *values] for key, values in found.items())


if __name__ == "__main__":
    main()
