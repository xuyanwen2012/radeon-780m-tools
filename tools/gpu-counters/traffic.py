#!/usr/bin/env python3
"""What a program reads from the memory and writes to it, in an ordinary run.

    traffic.py --times FEW MANY [--json] PROGRAM ARGS...

For example, if --rounds says how often the program repeats its work on the GPU:

    traffic.py --times 100 1100 ./bench --rounds {}

It runs the program twice, with FEW and with MANY in the place of {}. The difference tells what one repetition moves,
without the work of the CPU before and after. The memory controllers count for the whole chip, so nothing else may run
meanwhile. The counts come from the service gpu-memory, which runs while the guard is armed.

It also tells the clock of the GPU during the repetitions that only the second run has. The clock needs 0.13 seconds of
steady work to rise, so FEW repetitions should take longer than that. If the GPU has pauses, it stays lower for good.
"""

import argparse
import fcntl
import glob
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

from agent_json import document, show
from tracing import without_tracing

LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"  # as in capture.py
MEMORY = Path("/run/gpu-memory/socket")  # of the service gpu-memory, which the guard starts
CLOCK = "/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"  # in Hz
FULL_CLOCK = 2799  # MHz
QUIET = 0.3  # seconds before the program, to see what the chip moves anyway

Sample = tuple[int, int, int]  # CLOCK_MONOTONIC in ns, bytes read and written since the sample before


class Run(NamedTuple):
    read: float
    written: float
    start: int  # CLOCK_MONOTONIC in ns
    end: int
    clocks: list[tuple[int, float]]  # when, MHz


def moved(samples: list[Sample], start: int, end: int) -> tuple[float, float]:
    """The bytes read and written from start to end, less what the chip moves anyway."""
    before = [sample for sample in samples if sample[0] < start]
    meanwhile = [sample for sample in samples if start <= sample[0] <= end]
    read, written = (
        sum(sample[i] for sample in meanwhile) - len(meanwhile) * sum(sample[i] for sample in before) / len(before)
        for i in (1, 2)
    )
    return read, written


def extra_clock(few: Run, many: Run) -> float | None:
    """The clock in MHz during the repetitions that only the longer run has: they are its last part."""
    extra = (many.end - many.start) - (few.end - few.start)
    clocks = [mhz for when, mhz in many.clocks if many.end - extra <= when <= many.end]
    return statistics.median(clocks) if clocks else None


def traffic(command: list[str]) -> Run:
    """What the memory moves while this command runs."""
    samples: list[Sample] = []
    clocks: list[tuple[int, float]] = []
    done = threading.Event()

    def listen() -> None:
        for line in lines:
            when, read, written = map(int, line.split(","))
            samples.append((when, read, written))

    def watch() -> None:
        for path in map(Path, glob.glob(CLOCK)):
            while not done.wait(0.005):
                clocks.append((time.monotonic_ns(), int(path.read_text()) / 1e6))

    with socket.socket(socket.AF_UNIX) as recorder:
        try:
            recorder.connect(str(MEMORY))
        except OSError as error:
            sys.exit(f"nothing answers at {MEMORY} ({error.strerror}): is the guard armed?")
        lines = recorder.makefile()
        next(lines)  # the names of the columns
        helpers = [threading.Thread(target=work) for work in (listen, watch)]
        for helper in helpers:
            helper.start()
        try:
            time.sleep(QUIET)
            start = time.monotonic_ns()
            code = subprocess.run(command, env=without_tracing(), stdout=subprocess.DEVNULL).returncode
            end = time.monotonic_ns()
        finally:
            done.set()
            recorder.shutdown(socket.SHUT_RDWR)
            for helper in helpers:
                helper.join()
    if code:
        sys.exit(f"{' '.join(command)}\nended with code {code}")
    return Run(*moved(samples, start, end), start, end, clocks)


def for_agents(sizes: dict[str, float], clock: float, repetitions: int, command: list[str]) -> dict:
    warnings = ["The whole chip is counted, the CPU too: trust differences from 20 % up."]
    if clock < 0.95 * FULL_CLOCK:
        warnings.append(f"The clock was {clock:.0f} MHz, not {FULL_CLOCK}: the bytes may differ at the full clock.")
    if min(sizes.values()) < 0:
        warnings.append(
            "The run with more repetitions moved less, so these numbers are noise. Use larger ones for --times."
        )
    return document(
        "traffic",
        clock_mhz=clock,
        repetitions=repetitions,
        program=command,
        results=[{"read_bytes": round(sizes["read"]), "written_bytes": round(sizes["written"])}],
        meaning={
            "read_bytes": "from memory in one repetition of an ordinary run",
            "written_bytes": "the same, to memory",
        },
        missing=[],
        warnings=warnings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--times", type=int, nargs=2, metavar=("FEW", "MANY"), required=True)
    parser.add_argument("--json", action="store_true", help="for programs and agents")
    parser.add_argument("command", nargs=argparse.REMAINDER, metavar="PROGRAM ARGS...")
    args = parser.parse_args()
    few, many = args.times
    if few >= many or not any("{}" in word for word in args.command):
        parser.error("FEW must be less than MANY, and {} must stand where the program takes the number")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another program is measuring on this GPU")
        first, second = (traffic([word.replace("{}", str(times)) for word in args.command]) for times in args.times)
    sizes = {what: (getattr(second, what) - getattr(first, what)) / (many - few) for what in ("read", "written")}
    clock = extra_clock(first, second)
    too_short = f"{many} repetitions took no longer than {few}: use larger numbers"
    if args.json:
        return show(for_agents(sizes, clock, many - few, args.command)) if clock is not None else sys.exit(too_short)
    for what, size in sizes.items():
        print(f"{size / 1e6:10.3f} MB {what} in one of {many - few} repetitions")
    if clock is None:
        sys.exit(too_short)
    print(f"{clock:10.0f} MHz was the clock meanwhile (median), the full one is {FULL_CLOCK}")
    if clock < 0.95 * FULL_CLOCK:
        print(
            "The bytes may differ at the full clock. Let the GPU work without pauses, and FEW take 0.2 seconds or more."
        )


if __name__ == "__main__":
    main()
