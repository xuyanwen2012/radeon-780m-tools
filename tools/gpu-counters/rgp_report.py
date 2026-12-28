#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""An .rgp capture of a Radeon 780M as text: its dispatches, the instructions that cost time, its counter curves.

rgp_report.py FILE.rgp                  dispatches, wave states and the 25 most expensive instructions per shader
rgp_report.py FILE.rgp --isa            every instruction in order, as RGP's "Instruction timing" shows them
rgp_report.py FILE.rgp --table OUT.csv  the same for scripts, with the load that every wait stood still for
rgp_report.py FILE.rgp --curves OUT.csv the counter curves of a capture made with capture.py --spm
--shaders DIR                           shows the names of the .spv files there instead of checksums

A dispatch lasts from the start of its first wave to the end of its last one, on all SIMDs. "gap us" is the time before
it in which no wave ran: barriers, cache flushes, the start of the first wave. It is negative if dispatches overlap.
"per SIMD" is the mean number of its waves that a SIMD held at once, "at once" the most that the whole GPU held. If a
dispatch has more waves, they run in rounds, and a last round that is not full wastes a part of the GPU.

"latency" is the number of cycles until the same wave issued its next instruction, "stall" the part of it in which the
instruction could not issue. Only the waves of one SIMD are recorded in this detail. RGP shows the same numbers, except
for matrix instructions (v_wmma...): it never shows less than the 32 cycles they occupy the unit.

A load itself hardly ever stalls: the wave stands still at the s_waitcnt that needs its data. Loads of one kind return in
the order of their issue, so --table books every wait on the last load that it needs: how often a wave stood still for
that load, for how many cycles, and how long the data took from the issue of the load. The last number exists only for
waves that stood still, because a capture does not record when data arrives. A wait for vector memory and shared memory
at once is booked on vector memory. Scalar loads may return in another order, so what is booked on them is a guess.

Needs AMD's trace decoder, built by decoder/build.sh, and llvm-objdump.
"""

import argparse
import csv
import math
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from pathlib import Path
from statistics import fmean

from shader_names import names_in

DECODER = Path.home() / "tools/rocprof-trace-decoder-6469534"
TRACE, CODE, LOADS, PIPELINES, CURVES = 2, 9, 10, 11, 128  # chunk types
DISASSEMBLY = re.compile(r"^\s+(.*?)\s*// ([0-9A-F]+): ((?:[0-9A-F]{8} ?)+)")
STATES = {1: "idle", 2: "issuing", 3: "waiting", 4: "stalled"}
# The instructions that each counter of s_waitcnt counts until their data is there.
COUNTED = {
    "vmcnt": re.compile(r"(image|t?buffer|global|scratch|flat)_(load|sample|gather|msaa|bvh|atomic.* glc)"),
    "lgkmcnt": re.compile(r"ds_|s_(buffer_)?load"),
}
KEEPS = re.compile(r"(vmcnt|lgkmcnt)\((\d+)\)")
NO_WAIT = 2  # cycles that s_waitcnt stalls when the data is already there


@dataclass
class Curve:
    group: str
    name: str
    values: tuple[float, ...]


@dataclass
class Capture:
    traces: list[bytes] = field(default_factory=list)
    code: list[bytes] = field(default_factory=list)  # ELF files
    loads: list[tuple[int, int]] = field(default_factory=list)  # address and pipeline of each
    names: dict[int, str] = field(default_factory=dict)  # of the pipelines
    times: tuple[int, ...] = ()  # of the curves, in ticks of 10 ns
    interval: int = 0  # shader clocks between two of them
    curves: list[Curve] = field(default_factory=list)


def read(data: bytes) -> Capture:
    capture = Capture()
    at = struct.unpack_from("<i", data, 16)[0]
    while at + 16 <= len(data):
        kind, size = data[at], struct.unpack_from("<i", data, at + 8)[0]
        if size <= 0:
            raise ValueError(f"damaged chunk at byte {at}")
        if kind == TRACE:
            offset, length = struct.unpack_from("<ii", data, at + 16)
            capture.traces.append(data[offset : offset + length])
        elif kind == CODE:
            count, here = struct.unpack_from("<I", data, at + 28)[0], at + 32
            for _ in range(count):
                length = struct.unpack_from("<I", data, here)[0]
                capture.code.append(data[here + 4 : here + 4 + length])
                here += 4 + length
        elif kind == LOADS:
            record, count = struct.unpack_from("<II", data, at + 24)
            capture.loads += [struct.unpack_from("<QQ", data, at + 40 + i * record) for i in range(count)]
        elif kind == PIPELINES:
            record, count = struct.unpack_from("<II", data, at + 24)
            for here in range(at + 32, at + 32 + count * record, record):
                name = data[here + 24 : here + 88].split(b"\0")[0].decode(errors="replace")
                capture.names[struct.unpack_from("<Q", data, here + 8)[0]] = name
        elif kind == CURVES:
            read_curves(data, at, capture)
        at += size
    return capture


def read_curves(data: bytes, at: int, capture: Capture) -> None:
    """RADV's own chunk of finished counters: times, groups, counters, their components, values of both."""
    ticks, groups, counters, components, capture.interval = struct.unpack_from("<5I", data, at + 24)
    here = at + 44
    capture.times = struct.unpack_from(f"<{ticks}Q", data, here)
    here += 8 * ticks
    group_of = {}
    for _ in range(groups):
        size, start, name, description, members = struct.unpack_from("<5I", data, here)
        text = data[here + start : here + start + name].decode()
        for member in struct.unpack_from(f"<{members}I", data, here + start + name + description):
            group_of[member] = text
        here += size
    names = []
    for _ in range(counters):
        size, start, name = struct.unpack_from("<3I", data, here)
        names.append(data[here + start : here + start + name].decode())
        here += size
    for _ in range(components):
        size, start, name = struct.unpack_from("<3I", data, here)
        names.append(data[here + start : here + start + name].decode())
        here += size
    for i, name in enumerate(names):
        group = group_of.get(i, "") if i < counters else "components"
        capture.curves.append(Curve(group, name, struct.unpack_from(f"<{ticks}d", data, here)))
        here += 8 * ticks


class Isa:
    """The text of the instruction at an address, for the decoder and for us."""

    def __init__(self, capture: Capture, cpu: str) -> None:
        self.at: dict[int, tuple[str, int]] = {}
        self.shader: dict[int, int] = {}
        for index, (elf, (base, _)) in enumerate(zip(capture.code, capture.loads, strict=True)):
            code = disassemble(elf, cpu)
            first = min(code, default=0)
            for address, instruction in code.items():
                self.at[base + address - first] = instruction
                self.shader[base + address - first] = index

    def isa_for_pc(self, pc) -> tuple[str, int] | None:
        return self.at.get(pc.address)


def disassemble(elf: bytes, cpu: str) -> dict[int, tuple[str, int]]:
    with tempfile.NamedTemporaryFile(suffix=".elf") as file:
        file.write(elf)
        file.flush()
        command = ["llvm-objdump", "-d", f"--mcpu={cpu}", file.name]
        lines = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()
    found = [match for line in lines if (match := DISASSEMBLY.match(line))]
    return {int(match[2], 16): (match[1].strip(), 4 * len(match[3].split())) for match in found}


def decode(capture: Capture, isa: Isa, decoder: Path) -> list:
    sys.path.insert(0, str(decoder / "python"))
    from rocprof_trace_decoder.bindings import Decoder  # ty: ignore[import-not-found]

    with Decoder(str(decoder / "lib/librocprof-trace-decoder.so")) as library:
        return [library.parse(trace, isa=isa) for trace in capture.traces]


def shader_names(capture: Capture, folder: Path | None) -> list[str]:
    """A name per piece of code. Drivers other than ours leave the name of a pipeline empty."""
    files = names_in(folder)
    labels = [(capture.names.get(pipeline, ""), pipeline) for _, pipeline in capture.loads]
    return [files.get(name, name) or f"{pipeline:#x}" for name, pipeline in labels]


def at_once(waves) -> int:
    """The most waves that ran at the same time. One that ends makes room for one that begins then."""
    changes = sorted([(wave[0], 1) for wave in waves] + [(wave[1], -1) for wave in waves])
    return max(accumulate(change for _, change in changes))


def dispatches(records, isa: Isa, names: list[str]):
    """One line per dispatch, from the begin and end of all its waves on all SIMDs."""
    ticks = records.realtime
    clock = (ticks[-1].shader_clock - ticks[0].shader_clock) / (ticks[-1].realtime_clock - ticks[0].realtime_clock)
    running, spans = {}, defaultdict(list)
    for event in records.occupancy:
        slot = (event.cu, event.simd, event.wave_id)
        if event.start:
            running[slot] = event
        elif begun := running.pop(slot, None):
            spans[begun.dispatch_id].append((begun.time, event.time, begun.cu, begun.simd))
    heads = ("start us", 10), ("gap us", 8), ("us", 10), ("waves", 8), ("per SIMD", 10), ("threads", 9), ("LDS", 7)
    yield "dispatch" + "".join(f"{head:>{width}}" for head, width in heads) + f"{'at once':>9}  shader"
    found = [
        (min(wave[0] for wave in waves), max(wave[1] for wave in waves), dispatch, waves)
        for dispatch in records.dispatches
        if (waves := spans.get(dispatch.dispatch_id))
    ]
    found.sort(key=lambda row: row[:2])
    origin = quiet_since = found[0][0] if found else 0
    for begin, end, dispatch, waves in found:
        simds = len({wave[2:] for wave in waves})
        mean = sum(wave[1] - wave[0] for wave in waves) / max(1, end - begin) / simds
        # The upper halves of these registers hold the size of a last group that is smaller.
        size = (dispatch.thread_dim_x, dispatch.thread_dim_y, dispatch.thread_dim_z)
        threads = math.prod(threads & 0xFFFF for threads in size)
        shader = names[isa.shader[dispatch.entry_point.address]] if dispatch.entry_point.address in isa.shader else "?"
        start, gap, us = (cycles / clock / 100 for cycles in (begin - origin, begin - quiet_since, end - begin))
        quiet_since = max(quiet_since, end)
        yield (
            f"{dispatch.dispatch_id:>8}{start:>10.1f}{gap:>8.1f}{us:>10.1f}"
            f"{len(waves):>8}{mean:>10.2f}{threads:>9}{dispatch.lds_size:>7}{at_once(waves):>9}  {shader}"
        )


@dataclass
class Cost:
    hits: int = 0
    latency: int = 0
    stall: int = 0
    waits: int = 0  # how often a wave stood still for this load
    waited: int = 0  # cycles that it stood still
    returned: int = 0  # cycles from the issue of the load to the end of these waits
    stood_for: Counter[int] = field(default_factory=Counter)  # of an s_waitcnt: the addresses of such loads


def role(text: str) -> tuple[str, dict[str, int]]:
    """The counter that an instruction raises, and for s_waitcnt how many loads each counter may leave under way."""
    if text.startswith("s_waitcnt "):
        return "", {counter: int(keep) for counter, keep in KEEPS.findall(text)}
    return next((counter for counter, kind in COUNTED.items() if kind.match(text)), ""), {}


def costs(waves, isa: Isa) -> dict[int, dict[int, Cost]]:
    """Per shader and address. The last instruction of a wave has no next one, so it has no latency."""
    found: dict[int, dict[int, Cost]] = defaultdict(lambda: defaultdict(Cost))
    roles = {address: role(text) for address, (text, _) in isa.at.items()}
    for wave in waves:
        under_way: dict[str, list[tuple[Cost, int, int]]] = {counter: [] for counter in COUNTED}
        for now, after in pairwise(wave.instructions):
            address, issued = now.pc.address, now.time + now.stall
            cost = found[isa.shader.get(address, -1)][address]
            cost.hits += 1
            cost.latency += after.time - now.time
            cost.stall += now.stall
            counter, keeps = roles.get(address, ("", {}))
            if counter:
                under_way[counter].append((cost, address, issued))
            needed = []
            for name, loads in under_way.items() if keeps else ():
                done = len(loads) - keeps.get(name, len(loads))
                if done > 0:
                    needed.append(loads[done - 1])
                    del loads[:done]
            if needed and now.stall > NO_WAIT:
                load, where, start = needed[0]
                load.waits += 1
                load.waited += now.stall
                load.returned += issued - start
                cost.stood_for[where] += 1
    return found


def instructions(cost: dict[int, Cost], isa: Isa, top: int | None):
    whole = sum(entry.latency for entry in cost.values())
    yield f"{'share %':>8}{'hits':>9}{'latency':>10}{'stall':>9}  {'offset':<8}instruction"
    if top is None:
        shader = {isa.shader[address] for address in cost if address in isa.shader}
        order = sorted(address for address, index in isa.shader.items() if index in shader)
    else:
        order = sorted(cost, key=lambda address: -cost[address].latency)[:top]
    first = {}
    for address, index in isa.shader.items():
        first[index] = min(address, first.get(index, address))
    for address in order:
        entry = cost.get(address, Cost())
        hits = max(1, entry.hits)
        offset = address - first.get(isa.shader.get(address, -1), 0)
        yield (
            f"{100 * entry.latency / whole:>8.2f}{entry.hits:>9}{entry.latency / hits:>10.1f}{entry.stall / hits:>9.1f}"
            f"  {offset:<#8x}{isa.at.get(address, ('?', 0))[0]}"
        )


def write_table(out: Path, waves, isa: Isa, names: list[str]) -> None:
    """Every instruction of every shader that ran, in order; the means are per execution, or per wait for a load."""
    first = {}
    for address, index in isa.shader.items():
        first[index] = min(address, first.get(index, address))
    recorded = Counter(isa.shader.get(wave.instructions[0].pc.address, -1) for wave in waves if wave.instructions)
    head = ["shader", "kernel", "waves", "offset", "instruction", "executions", "mean latency", "mean stall"]
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([*head, "waits for it", "mean cycles waited", "mean cycles to data", "stood still for"])
        for shader, cost in sorted(costs(waves, isa).items()):
            for address in sorted(address for address, index in isa.shader.items() if index == shader):
                row = [shader, names[shader], recorded[shader], f"{address - first[shader]:#x}", isa.at[address][0]]
                entry = cost.get(address, Cost())
                means = [f"{total / max(1, entry.hits):.1f}" for total in (entry.latency, entry.stall)]
                writer.writerow([*row, entry.hits, *(means if entry.hits else ["", ""]), *booked(entry, first[shader])])


def booked(entry: Cost, first: int) -> list[str]:
    """The last columns of the table: of a load who waited for it, of an s_waitcnt the load it mostly stood still for."""
    if entry.waits:
        return [str(entry.waits), f"{entry.waited / entry.waits:.1f}", f"{entry.returned / entry.waits:.1f}", ""]
    return ["", "", "", f"{entry.stood_for.most_common(1)[0][0] - first:#x}" if entry.stood_for else ""]


def states(waves) -> str:
    spent = Counter()
    for wave in waves:
        for state in wave.timeline:
            spent[STATES.get(state.type, "other")] += state.duration
    whole = max(1, spent.total())
    return ", ".join(f"{name} {100 * cycles / whole:.1f} %" for name, cycles in spent.most_common())


def curve_table(capture: Capture):
    span = (capture.times[-1] - capture.times[0]) / 100
    yield f"{len(capture.times)} samples in {span:.0f} us, one every {capture.interval} shader clocks"
    yield f"{'mean':>14}{'highest':>14}  counter"
    for curve in capture.curves:
        if curve.group != "components":
            yield f"{fmean(curve.values):>14.2f}{max(curve.values):>14.2f}  {curve.group}: {curve.name}"


def write_curves(capture: Capture, out: Path) -> None:
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["us", *(f"{curve.group}: {curve.name}" for curve in capture.curves)])
        for i, tick in enumerate(capture.times):
            writer.writerow([(tick - capture.times[0]) / 100, *(curve.values[i] for curve in capture.curves)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rgp", type=Path)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--isa", action="store_true")
    parser.add_argument("--table", type=Path, metavar="OUT.csv")
    parser.add_argument("--curves", type=Path, metavar="OUT.csv")
    parser.add_argument("--shaders", type=Path, metavar="DIR")
    parser.add_argument("--cpu", default="gfx1103")
    parser.add_argument("--decoder", type=Path, default=DECODER)
    args = parser.parse_args()

    capture = read(args.rgp.read_bytes())
    isa = Isa(capture, args.cpu)
    names = shader_names(capture, args.shaders)
    decoded = decode(capture, isa, args.decoder)
    if args.table:
        write_table(args.table, [wave for records in decoded for wave in records.waves], isa, names)
    for records in decoded:
        if any(records.info):
            print("the decoder warns:", records.info)
        print(*dispatches(records, isa, names), sep="\n")
        for shader, cost in costs(records.waves, isa).items():
            ours = [wave for wave in records.waves if isa.shader.get(wave.instructions[0].pc.address, -1) == shader]
            name = names[shader] if shader >= 0 else "unknown code"
            print(f"\n{name}: {len(ours)} waves recorded in detail; {states(ours)}")
            print(*instructions(cost, isa, None if args.isa else args.top), sep="\n")
    if capture.times:
        print()
        print(*curve_table(capture), sep="\n")
        if args.curves:
            write_curves(capture, args.curves)
    elif args.curves:
        sys.exit("this capture has no counter curves: make it with capture.py --spm")


if __name__ == "__main__":
    main()
