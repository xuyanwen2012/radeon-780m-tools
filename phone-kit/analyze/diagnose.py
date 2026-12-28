#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Where does the time of a shader go? One JSON document per shader and size, for programs and agents.

diagnose.py DIR [DIR ...] [--shader NAME] [--groups X Y Z]

DIR is a folder with a counters.csv, code.csv and run.json as README.md describes them. Give two of them, one with the ordinary counters and one with the events of
wave-time.events: only together they fill all parts. Captures are put together only if both say themselves that they ran
the same machine code with the same driver, wave size and clock. A capture of a program that failed is refused.

    loss      what the waves wait for, the largest part first. "value" is a part of what "measure" names, here the time
              of the waves; "range" goes from the lowest to the highest dispatch.
              It is not a part of the time of the dispatch, and removing a wait need not save that much.
    unattributed  the part of the wave time that no loss names: issuing instructions, and waits that no counter names
    capacity  how many workgroups the GPU holds at once, and in how many rounds they run. An estimate from the
              registers and the shared memory. "limited_by" names all limits that are equally low. It is no time, so do not add it to a loss.
    memory    the counted bytes, and whether an ordinary run would wait for them if it moved as many
    unknown   what these captures cannot tell. Do not guess it.
"""

import argparse
import sys
from pathlib import Path

import summary
import wave_time
from agent_json import Capture, document, kinds, read_capture, show
from gpu import FACTS

# How workgroups are placed. The rule in capacity() was seen on a Radeon 780M: a workgroup stays in one block (there a WGP),
# all SIMDs of the block take its waves. Leave "capacity" out of GPU_FACTS until traces show that yours does the same.
PLACES = FACTS.get("capacity")
WAVES_COUNTER = "Waves"
NOT_A_CAUSE = ("issue", "other")
CAUSES = tuple(heading for heading in wave_time.HEADINGS if heading not in NOT_A_CAUSE)
MEASURE = "wave time"


def capacity(code: dict[str, str], groups: int, waves: float) -> dict | None:
    """None if the dispatch had groups of different sizes, or if a number or the rule is not known."""
    if not PLACES or not groups or not waves or waves % groups:
        return None
    each = int(waves) // groups
    registers, block = PLACES["registers"][code["subgroup size"]]
    blocks, simds, most = PLACES["blocks"], PLACES["simds_per_block"], PLACES["waves_per_simd"]
    used = -(-max(1, int(code["VGPRs"])) // block) * block
    on_simd = min(most, registers // used)
    limits = {
        "registers": simds * (registers // used) // each,
        f"{most} waves on a SIMD": simds * most // each,
    }
    if shared := int(code["LDS size"]):
        limits["shared memory"] = PLACES["shared_bytes_per_block"] // shared
    if each > 1:
        limits[f"{PLACES['groups_per_block']} workgroups in a block"] = PLACES["groups_per_block"]
    lowest = min(limits.values())
    at_once = blocks * lowest
    if not at_once:
        return None
    rounds = -(-groups // at_once)
    return {
        "groups_at_once": at_once,
        "limited_by": " and ".join(name for name, limit in limits.items() if limit == lowest)
        if groups > at_once
        else "the number of workgroups",
        "rounds": rounds,
        "empty_places": 1 - groups / (rounds * at_once),
        "waves_per_group": each,
        "waves_per_simd": on_simd,
    }


def losses(capture: Capture, rows: list[dict[str, str]]) -> tuple[list[dict], dict | None, list[str]]:
    """What the waves waited for, the part that this does not explain, and what cannot be said about it."""
    parts, error = wave_time.wave_time(rows)
    if not parts:
        return [], None, ["what the waves wait for: this capture counted no waves"]
    if error > wave_time.TOLERANCE:
        return [], None, [f"what the waves wait for: the counters disagree by {error:.0%} of the wave time"]
    single = [one for row in rows if (one := wave_time.wave_time([row])[0])]
    found = []
    for cause in CAUSES:
        values = [one[cause] for one in single]
        if parts[cause] > 0:
            found.append(
                {
                    "cause": cause,
                    "meaning": wave_time.MEANING[cause],
                    "where": [],
                    "measure": MEASURE,
                    "value": parts[cause],
                    "range": [min(values), max(values)],
                    "evidence": str(capture.counters),
                }
            )
    found.sort(key=lambda loss: -loss["value"])
    unknown = ["where in the code the waves wait: that takes a trace"]
    rest = {name: max(0.0, parts[name]) for name in NOT_A_CAUSE}
    for name, value in rest.items():
        if value > 0:
            unknown.append(f"{value:.1%} of the wave time: {wave_time.MEANING[name]}")
    unattributed = {
        "measure": MEASURE,
        "value": sum(rest.values()),
        "parts": rest,
        "meaning": {name: wave_time.MEANING[name] for name in NOT_A_CAUSE},
        "counters_disagree_by": error,
        "evidence": str(capture.counters),
    }
    return found, unattributed, unknown


def has_bytes(capture: Capture) -> bool:
    return summary.READ in capture.rows[0] and WAVES_COUNTER in capture.rows[0]


def diagnosis(
    groups: tuple[int, int, int], shader: str, ordinary: Capture | None, waits: Capture | None, unknown: list[str]
) -> dict:
    """Of equal dispatches. Whoever calls this has made sure that both captures belong together."""
    capture = ordinary or waits
    assert capture
    unknown = list(unknown)
    loss, unattributed, room, memory = [], None, None, None
    dispatches = {}
    if waits:
        rows = kinds(waits.rows)[groups, shader]
        dispatches["waits"] = len(rows)
        loss, unattributed, more = losses(waits, rows)
        unknown += more
    else:
        unknown.append("what the waves wait for: no capture with wave-time.events of this machine code")
    if ordinary:
        rows = kinds(ordinary.rows)[groups, shader]
        dispatches["bytes"] = len(rows)
        memory = {
            "read_bytes": summary.mean(rows, summary.READ),
            "written_bytes": summary.mean(rows, summary.WRITTEN),
            "part_of_ordinary_run": summary.memory_part(rows),
            "meaning": summary.MEMORY_PART,
            "evidence": str(ordinary.counters),
        }
        code = ordinary.code(shader)
        waves = {float(row[WAVES_COUNTER]) for row in rows}
        room = code and len(waves) == 1 and capacity(code, groups[0] * groups[1] * groups[2], waves.pop()) or None
        if not room:
            unknown.append("how many workgroups the GPU holds at once")
    else:
        unknown.append("bytes and workgroups at once: no capture with the ordinary counters of this machine code")
    if why := capture.unknown_code(shader):
        unknown.append(why)
    if not capture.run.get("driver"):
        unknown.append("driver and clock of the capture")
    return document(
        "diagnosis",
        **capture.names(shader),
        groups=groups,
        driver=capture.run.get("driver"),
        clock_mhz=capture.run.get("clock_mhz"),
        runs=[one.run["run"] for one in (ordinary, waits) if one and one.run.get("run")],
        dispatches=dispatches,
        loss=loss,
        unattributed=unattributed,
        capacity=room,
        memory=memory,
        unknown=unknown,
        warnings=[
            "The shares are parts of the wave time in a capture, not of the time of the dispatch. They "
            "say where to look, not how much a change will save. Test every change in an ordinary run.",
            *dict.fromkeys(warning for one in (ordinary, waits) if one for warning in one.warnings),
        ],
    )


def same_program(one: Capture, other: Capture, shader: str) -> str | None:
    """Why the counters of this shader do not belong together, or None."""
    names = [capture.names(shader) for capture in (one, other)]
    both = {
        "machine code": [name["kernel"] for name in names],
        "driver": [capture.run.get("driver") for capture in (one, other)],
        "wave size": [name["wave"] for name in names],
        "clock in MHz": [capture.run.get("clock_mhz") for capture in (one, other)],
    }
    if unknown := [what for what, values in both.items() if None in values]:
        return f"at least one of them does not say its {' and '.join(unknown)}"
    for what, (first, second) in both.items():
        if first != second:
            return f"the {what} was {first} in one and {second} in the other"
    return None


def diagnoses(ordinary: Capture | None, waits: Capture | None) -> list[dict]:
    """The longest dispatches first, by all their cycles."""
    order = list(dict.fromkeys(
        [(groups, shader) for groups, shader, *_ in summary.by_cycles(ordinary.rows)] if ordinary else []
    ))  # fmt: skip
    if waits:
        order += [key for one in wave_time.shaders(waits.rows) if (key := (one["groups"], one["shader"])) not in order]
    found = []
    for key in order:
        sides = [capture if capture and key in kinds(capture.rows) else None for capture in (ordinary, waits)]
        if all(sides) and (why := same_program(*sides, key[1])):
            text = f"the {{}} of the other capture, which is not used: {why}"
            found.append(diagnosis(*key, sides[0], None, [text.format("waits")]))
            found.append(diagnosis(*key, None, sides[1], [text.format("bytes")]))
        else:
            found.append(diagnosis(*key, *sides, []))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+", metavar="DIR")
    parser.add_argument("--shader", help="only this one, named as in counters.csv")
    parser.add_argument("--groups", type=int, nargs=3, metavar=("X", "Y", "Z"), help="only this number of workgroups")
    args = parser.parse_args()
    ordinary = waits = None
    for folder in args.folders:
        if not (folder / "counters.csv").exists():
            sys.exit(f"{folder} has no counters.csv: see README.md")
        capture = read_capture(folder / "counters.csv")
        if not capture.rows:
            sys.exit(f"{folder}/counters.csv holds no dispatch")
        if wave_time.has_waits(capture.rows) and not waits:
            waits = capture
        elif has_bytes(capture) and not ordinary:
            ordinary = capture
        else:
            sys.exit(f"{folder} holds the same kind of counters as a folder before it, or none that this tool reads")
    found = [
        one
        for one in diagnoses(ordinary, waits)
        if args.shader in (None, one["shader"]) and (args.groups in (None, one["groups"]))
    ]
    if not found:
        sys.exit("no such dispatch was counted")
    show(found)


if __name__ == "__main__":
    main()
