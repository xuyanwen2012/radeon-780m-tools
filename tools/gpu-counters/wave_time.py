#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""What do the waves of a shader wait for? One line per shader and size from counters.csv, the longest first.

wave_time.py DIR/counters.csv [LINES] [--json]

counters.csv must hold the events of wave-time.events beside this file. While the guard is armed:

    capture.py --out DIR --counters ... -- env RADV_RAW_COUNTERS=$HOME/tools/gpu-counters/wave-time.events PROGRAM

"share" is the part of the GPU cycles of all dispatches, "waves" how many waves a compute unit held on average. Then the
time of the waves in percent; the ten columns add up to 100:

    load      waits for data of a buffer or an image that it has asked for
    shared    waits for shared memory or for a scalar load (descriptors, push constants)
    barrier   waits for the other waves of its workgroup
    result    waits for the result of its own vector instruction
    code      waits for instructions
    other     waits for something else
    VALU      could go on, but the vector unit takes nothing now, mostly because it works for another wave
    LDS, VMEM could go on, but the unit for shared memory, or for buffers and images, takes nothing now
    issue     issues instructions, or could go on but for another unit

"latency" is the mean time in cycles from the issue of a load to its data. A wave that waits long for loads with a short
latency asks for them one after the other.

The counters take two runs of the program. "result", VALU, LDS and VMEM are from the second one, but are compared with the
time of the waves in the first. The waits of the first run must add up to the time that the hardware counts for all waits
together, in every dispatch, and no part may be below zero. If the counters disagree by more than 5 %, the line says so.
"""

import argparse
import math
import sys
from pathlib import Path

from agent_json import NOT_AN_ORDINARY_RUN, document, kinds, read_capture, show

CYCLES, WAVES = "GPU cycles", "Wave cycles"
UNITS = 12  # compute units of the Radeon 780M
WAITS = {  # heading: counter
    "load": "Waiting for loads",
    "shared": "Waiting for shared memory or scalar loads",
    "barrier": "Waiting at a barrier",
    "code": "Waiting for instructions",
}
BLOCKED = {"VALU": "Cannot issue vector ALU", "LDS": "Cannot issue shared memory", "VMEM": "Cannot issue loads"}
HEADINGS = ("load", "shared", "barrier", "result", "code", "other", "VALU", "LDS", "VMEM", "issue")
MEANING = {  # of the headings
    "load": "waits for data of a buffer or an image that it has asked for",
    "shared": "waits for shared memory or for a scalar load",
    "barrier": "waits for the other waves of its workgroup",
    "result": "waits for the result of its own vector instruction",
    "code": "waits for instructions",
    "other": "waits for something that no counter names",
    "VALU": "could go on, but the vector unit takes nothing now, mostly because it works for another wave",
    "LDS": "could go on, but the unit for shared memory takes nothing now",
    "VMEM": "could go on, but the unit for buffers and images takes nothing now",
    "issue": "issues instructions, or could go on but for another unit",
}
ELSE, RESULT, ALL = "Waiting for something else", "Waiting for an ALU result", "Waiting"
NEEDED = (CYCLES, WAVES, ALL, *WAITS.values(), ELSE, RESULT, *BLOCKED.values(), "Loads", "Loads in flight")
TOLERANCE = 0.05  # of the time of the waves


def wave_time(rows):
    """Parts of the time of the waves, by heading, and by how much the counters disagree."""
    total = {name: sum(float(row[name]) for row in rows) for name in NEEDED}
    waves = total[WAVES]
    if not waves:
        return None, 0.0
    parts = {heading: total[counter] / waves for heading, counter in (WAITS | BLOCKED).items()}
    parts["result"] = total[RESULT] / waves
    rest = total[ELSE] / waves - parts["result"]
    parts["other"] = max(0.0, rest)
    parts["issue"] = 1 - sum(parts.values())
    # Dispatch by dispatch: too much in one must not make up for too little in another.
    apart = sum(abs(sum(float(row[name]) for name in (*WAITS.values(), ELSE)) - float(row[ALL])) for row in rows)
    return parts, max(apart / waves, -rest, -parts["issue"])


def has_waits(rows):
    """Whether the capture counted all events of wave-time.events."""
    return bool(rows) and all(name in rows[0] for name in NEEDED)


def shaders(rows):
    """One entry for equal dispatches, the longest first. A shader without waves has none."""
    found = kinds(rows)
    cycles = {kind: sum(float(row[CYCLES]) for row in group) for kind, group in found.items()}
    whole = sum(cycles.values())
    for kind in sorted(found, key=lambda kind: -cycles[kind]):
        group = found[kind]
        parts, error = wave_time(group)
        if not parts:
            continue
        loads = sum(float(row["Loads"]) for row in group)
        yield {
            "groups": kind[0],
            "shader": kind[1],
            "dispatches": len(group),
            "share_of_cycles": cycles[kind] / whole,
            "waves_per_unit": sum(float(row[WAVES]) for row in group) / cycles[kind] / UNITS,
            "wave_time": {heading: parts[heading] for heading in HEADINGS},
            "load_latency_cycles": sum(float(row["Loads in flight"]) for row in group) / loads if loads else math.nan,
            "counters_disagree_by": error,
        }


def summary(rows):
    yield (
        f"{'share %':>8}{'count':>7}{'waves':>7}"
        + "".join(f"{heading:>8}" for heading in HEADINGS)
        + f"{'latency':>9}  workgroups     shader"
    )
    for one in shaders(rows):
        error = one["counters_disagree_by"]
        yield (
            f"{100 * one['share_of_cycles']:>8.1f}{one['dispatches']:>7}{one['waves_per_unit']:>7.1f}"
            + "".join(f"{100 * part:>8.1f}" for part in one["wave_time"].values())
            + f"{one['load_latency_cycles']:>9.0f}  {'x'.join(map(str, one['groups'])):<13}  {one['shader']}"
            + (f"  WRONG: the counters disagree by {100 * error:.0f} % of the wave time" if error > TOLERANCE else "")
        )


def for_agents(capture, lines):
    results = [capture.names(one["shader"]) | one for one in shaders(capture.rows)][:lines]
    wrong = [
        f"{one['shader']} {one['groups']}: the counters disagree by {one['counters_disagree_by']:.0%} of the wave time, "
        "so its wave_time is left out"
        for one in results
        if one["counters_disagree_by"] > TOLERANCE
    ]
    results = [one | {"wave_time": None} if one["counters_disagree_by"] > TOLERANCE else one for one in results]
    unknown = {capture.unknown_code(one["shader"]) for one in results} - {None} if capture.codes else set()
    return document(
        "wave_time",
        **capture.head(),
        results=results,
        meaning=MEANING
        | {"measure": "parts of the time of the waves; they add up to 1 and are not parts of the dispatch"},
        missing=[*capture.missing, *sorted(unknown)],
        warnings=[NOT_AN_ORDINARY_RUN, *wrong, *capture.warnings],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("counters", type=Path)
    parser.add_argument("lines", type=int, nargs="?", default=20)
    parser.add_argument("--json", action="store_true", help="for programs and agents")
    options = parser.parse_args()
    capture = read_capture(options.counters)
    rows = capture.rows
    if not has_waits(rows):
        sys.exit(f"{options.counters} does not hold the events of wave-time.events: see --help")
    if options.json:
        return show(for_agents(capture, options.lines))
    for number, line in enumerate(summary(rows)):
        if number > options.lines:
            break
        print(line)


if __name__ == "__main__":
    main()
