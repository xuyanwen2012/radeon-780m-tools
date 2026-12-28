#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Are the hardware counters right? Compares counters.csv of counter_check with what it does.

The work is the same on every GPU, the names of the counters and the instructions per wave are not: see README.md.

check_counters.py DIR/counters.csv
"""

import csv
import sys

WAVES = 4096
MIB = 1 << 20
WORK = (
    "1000 multiply-adds",
    "1000 additions in shared memory",
    "read 64 MiB",
    "write 64 MiB",
    "read 4 KiB again and again",
)
# Dispatch, counter, lowest and highest right answer. The instructions per wave are those of the machine
# code for the Radeon 780M: count them again in yours. Up to 2 MiB may be in the L2 cache before or after a dispatch.
KNOWN = [
    *((dispatch, "Waves", WAVES, WAVES) for dispatch in range(1, 6)),
    (1, "VALU Instructions", 1000 * WAVES, 1010 * WAVES),
    (2, "LDS Instructions", 1000 * WAVES, 1000 * WAVES),
    (3, "VMEM Load Instructions", 16 * WAVES, 16 * WAVES),
    (3, "VRAM read size (bytes)", 62 * MIB, 64.1 * MIB),
    (4, "VMEM Store Instructions", 16 * WAVES, 16 * WAVES),
    (4, "VRAM write size (bytes)", 62 * MIB, 64.1 * MIB),
    (5, "VMEM Load Instructions", 100 * WAVES, 100 * WAVES),
    (5, "L0 cache hit ratio (%)", 95, 100),
    (5, "VRAM read size (bytes)", 0, MIB),
]


def main() -> int:
    with open(sys.argv[1], newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 2 * len(WORK):
        print(f"{len(rows)} dispatches instead of {2 * len(WORK)}: is this from counter_check?")
        return 1
    wrong = 0
    for row in rows:
        dispatch = int(row["dispatch"])
        for number, counter, low, high in KNOWN:
            if number == dispatch:
                value = float(row[counter])
                right = low <= value <= high
                wrong += not right
                print(
                    f"{'ok   ' if right else 'WRONG'} {WORK[dispatch - 1]}: {counter} {value:.6g}, expected {low:.6g} to {high:.6g}"
                )
    print("all counters are right" if not wrong else f"{wrong} wrong")
    return wrong > 0


if __name__ == "__main__":
    sys.exit(main())
