#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Which shaders take the time? One line per shader and size from counters.csv, the longest first.

summary.py DIR/counters.csv [LINES] [--json]

"share" is the part of the cycles of all dispatches, the other columns are means per dispatch.

"mem %" tells what limits an ordinary run, if its clock is higher than that of the capture and its memory is the same: the time
to move the bytes at memory_gb_per_s, over the time of the cycles at ordinary_mhz, both from GPU_FACTS. Above 100 the dispatch waits for memory, if an
ordinary run moves the same bytes. It can move fewer. The last line adds up the longer of the two times of every dispatch.
That is an estimate: if an ordinary run is faster, it moves fewer bytes than the capture counted.
"""

import argparse
from pathlib import Path
from statistics import fmean

from agent_json import NOT_AN_ORDINARY_RUN, document, kinds, read_capture, show
from gpu import fact

CYCLES, READ, WRITTEN = "GPU active cycles", "VRAM read size (bytes)", "VRAM write size (bytes)"
ORDINARY = fact("ordinary_mhz") * 1e6  # Hz
MEMORY = fact("memory_gb_per_s") * 1e9  # bytes/s, the most that an ordinary dispatch read
WHICH = ("submission", "dispatch", "shader", "x", "y", "z")
BUSY = "Check a counter for busy units on a shader with matrix instructions: on some GPUs it counts one cycle for each of them."
MEMORY_PART = (
    f"time to move the counted bytes at {MEMORY / 1e9:g} GB/s, over the time of the cycles at {ORDINARY / 1e6:g} MHz. Above 1 an ordinary run waits "
    "for memory if it moves the same bytes, but a capture can count more than an ordinary run moves"
)
COLUMNS = (  # heading, counter, unit
    ("Mcycles", CYCLES, 1e6),
    ("read MB", READ, 1e6),
    ("write MB", WRITTEN, 1e6),
    ("L0 %", "L0 cache hit ratio (%)", 1),
    ("L2 %", "L2 cache hit ratio (%)", 1),
)


def mean(group, counter):
    """A dispatch that never asked the cache has no hit ratio, it says nan."""
    values = [value for row in group if (value := float(row[counter])) == value]
    return fmean(values) if values else float("nan")


def ordinary(row):
    """Seconds of an ordinary run, if only the cycles counted and if only the memory did."""
    return float(row[CYCLES]) / ORDINARY, (float(row[READ]) + float(row[WRITTEN])) / MEMORY


def memory_part(group):
    """The time to move the bytes over the time of the cycles, in an ordinary run."""
    computing, moving = (sum(times) for times in zip(*map(ordinary, group), strict=True))
    return moving / computing


def by_cycles(rows):
    """Equal dispatches together with their share of all cycles, the longest first."""
    found = kinds(rows)
    cycles = {kind: sum(float(row[CYCLES]) for row in group) for kind, group in found.items()}
    whole = sum(cycles.values())
    return [(*kind, cycles[kind] / whole, found[kind]) for kind in sorted(found, key=lambda kind: -cycles[kind])]


def summary(rows):
    yield (
        "".join(f"{heading:>10}" for heading in ("share %", "count", *(c[0] for c in COLUMNS), "mem %"))
        + "  workgroups     shader"
    )
    for groups, shader, share, group in by_cycles(rows):
        means = "".join(f"{mean(group, counter) / unit:>10.2f}" for _, counter, unit in COLUMNS)
        yield (
            f"{100 * share:>10.1f}{len(group):>10}{means}{100 * memory_part(group):>10.0f}"
            f"  {'x'.join(map(str, groups)):<13}  {shader}"
        )


def total(rows, mhz):
    """Milliseconds of all dispatches in the capture, at its clock, and an estimate for an ordinary run."""
    cycles, estimate = sum(float(row[CYCLES]) for row in rows), sum(max(ordinary(row)) for row in rows)
    return cycles / mhz / 1000 if mhz else None, 1000 * estimate


def for_agents(capture, lines):
    """All values are means per dispatch, but for "share"."""
    results = []
    for groups, shader, share, group in by_cycles(capture.rows)[:lines]:
        counts = {name: mean(group, name) for name in group[0] if name not in WHICH}
        results.append(
            capture.names(shader)
            | {"groups": groups, "dispatches": len(group), "share_of_cycles": share, "memory_part": memory_part(group)}
            | {"counts": counts}
        )
    ms, estimate = total(capture.rows, capture.run.get("clock_mhz"))
    unknown = {capture.unknown_code(result["shader"]) for result in results} - {None} if capture.codes else set()
    return document(
        "summary",
        **capture.head(),
        dispatches=len(capture.rows),
        capture_ms=ms,
        ordinary_run_estimate_ms=estimate,
        results=results,
        meaning={
            "memory_part": MEMORY_PART,
            "capture_ms": "the cycles of all dispatches at the clock of the capture, without the time between them",
            "ordinary_run_estimate_ms": "for every dispatch the longer of the two times behind memory_part. No lower "
            "bound: an ordinary run that is faster moves fewer bytes than the capture counted",
        },
        missing=[*capture.missing, *sorted(unknown)],
        warnings=[NOT_AN_ORDINARY_RUN, BUSY, *capture.warnings],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("counters", type=Path, help="counters.csv")
    parser.add_argument("lines", type=int, nargs="?", help="how many shaders, all if left out")
    parser.add_argument("--json", action="store_true", help="for programs and agents, with all counters")
    args = parser.parse_args()
    capture = read_capture(args.counters)
    if args.json:
        return show(for_agents(capture, args.lines))
    print(*list(summary(capture.rows))[: None if args.lines is None else 1 + args.lines], sep="\n")
    mhz = capture.run.get("clock_mhz")
    ms, estimate = total(capture.rows, mhz)
    here = f"{ms:.1f} ms in the capture at {mhz} MHz, " if ms else ""
    print(f"all {len(capture.rows)}: {here}about {estimate:.1f} ms in an ordinary run")


if __name__ == "__main__":
    main()
