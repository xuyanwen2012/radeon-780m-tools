#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Reads what `capture.py --timeline` wrote: how long did every dispatch take, and did the GPU wait for the program?

    timeline.py DIR [--shaders FOLDER] [--top 20] [--from MS] [--to MS] [--perfetto TRACE.json] [--json]

One line per shader, all its dispatches added up: their share of the time in which any dispatch ran, their
number, the mean, shortest and longest time of one, and the memory traffic meanwhile.

The recording begins when the program does, so it holds the loading of a model too, where the GPU mostly waits. Look
at the longest part without a wait, or limit the report with --from and --to: ms since the recording began.

The time of a dispatch runs from the end of the one before it to its own end. So the times add up without a
gap, and a barrier belongs to the dispatch after it. When its first wave really began is only in an RGP trace.

GB/s appears if DIR has a memory.csv: lines of CLOCK_MONOTONIC in ns, and the bytes read and written since the line
before. It is the traffic of the whole chip, and neighbours share the samples: trust it only for dispatches that are
longer than the sampling interval.

FOLDER holds the .spv files that give the shaders their names. TRACE.json opens in https://ui.perfetto.dev,
which reads it in the browser and uploads nothing.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from agent_json import document, show
from shader_names import label, names_in

# Mesa forgets commas between its records and may be cut off, so this is not read as JSON.
EVENT = re.compile(r'"event": "radv_(begin|end)_(\w+)",\s*"time_ns": "(\d+)",\s*"params": (\{[^{}]*\})')
SUBMISSION, DISPATCHES = "cmd_buffer", ("DispatchBase", "DispatchIndirect", "DispatchIndirect2KHR")
WAIT = 1_000_000  # ns between command buffers that end a part
MIXED = 1.5  # the longest of equal dispatches over the shortest: above it their mean may hide two kinds


@dataclass
class Span:
    kind: str
    begin: int  # ns of the GPU's clock
    end: int
    about: dict[str, str]
    bytes: float = 0

    @property
    def us(self) -> float:
        return (self.end - self.begin) / 1000


@dataclass
class Sample:
    begin: int
    end: int
    read: int  # bytes
    written: int


def read_spans(text: str) -> list[Span]:
    spans, running = [], defaultdict(list)
    for edge, kind, time, about in EVENT.findall(text):
        if edge == "begin":
            running[kind].append((int(time), json.loads(about)))
        elif running[kind]:
            begin, details = running[kind].pop()
            spans.append(Span(kind, begin, int(time), details))
    return sorted(spans, key=lambda span: (span.begin, -span.end))


def read_samples(folder: Path) -> list[Sample]:
    """Memory traffic, moved from the system's clock to that of the GPU."""
    if not (folder / "memory.csv").exists():
        return []
    notes = [line.split() for line in (folder / "clocks.txt").read_text().splitlines()]
    (system_a, gpu_a), (system_b, gpu_b) = ((int(n[0]), int(n[1]) * float(n[2])) for n in (notes[0], notes[-1]))
    speed = (gpu_b - gpu_a) / (system_b - system_a)
    with (folder / "memory.csv").open(newline="") as file:
        rows = [(int(row["ns"]), int(row["read"]), int(row["written"])) for row in csv.DictReader(file)]
    times = [round(gpu_a + (system - system_a) * speed) for system, *_ in rows]
    return [Sample(a, b, *row[1:]) for a, b, row in zip(times, times[1:], rows[1:], strict=False)]


def add_bytes(dispatches: list[Span], samples: list[Sample]) -> None:
    """Split the traffic of a sample among the dispatches that ran meanwhile."""
    ends = [sample.end for sample in samples]
    for span in dispatches:
        for sample in samples[bisect.bisect_right(ends, span.begin) :]:
            if sample.begin >= span.end:
                break
            overlap = min(sample.end, span.end) - max(sample.begin, span.begin)
            span.bytes += (sample.read + sample.written) * overlap / (sample.end - sample.begin)


def name_of(span: Span, names: dict[str, str]) -> str:
    if "spirv_size" not in span.about:
        return span.kind
    shader = label(int(span.about["spirv_crc32"]), int(span.about["spirv_size"]))
    return names.get(shader, shader)


def groups_of(span: Span) -> str:
    return "x".join(span.about.get(axis, "?") for axis in "xyz")


def parts_of(submissions: list[Span]) -> list[tuple[int, int]]:
    """Begin and end of the parts in which command buffers follow each other without a long wait."""
    parts: list[tuple[int, int]] = []
    for span in submissions:
        if parts and span.begin - parts[-1][1] < WAIT:
            parts[-1] = parts[-1][0], max(parts[-1][1], span.end)
        else:
            parts.append((span.begin, span.end))
    return parts


def waited(submissions: list[Span]) -> int:
    """Nanoseconds between command buffers. One can begin and end while another one runs."""
    total, end = 0, submissions[0].begin if submissions else 0
    for span in submissions:
        total += max(0, span.begin - end)
        end = max(end, span.end)
    return total


def by_time(dispatches: list[Span], names: dict[str, str]) -> list[tuple[tuple[str, str], list[Span]]]:
    """Equal dispatches together: shader and workgroups. Those that took the longest first."""
    kinds = defaultdict(list)
    for span in dispatches:
        kinds[name_of(span, names), groups_of(span)].append(span)
    return sorted(kinds.items(), key=lambda item: -sum(span.us for span in item[1]))


def for_agents(
    file: Path, spans: list[Span], samples: list[Sample], names: dict[str, str], top: int, start: int
) -> dict:
    submissions = [span for span in spans if span.kind == SUBMISSION]
    dispatches = [span for span in spans if span.kind in DISPATCHES]
    missing, longest, results, mixed = [], None, [], []
    waiting = waited(submissions) / 1000
    if submissions:
        begin, end = max(parts_of(submissions), key=lambda part: part[1] - part[0])
        longest = [(begin - start) / 1e6, (end - start) / 1e6]
    first, last = (spans[0].begin, max(span.end for span in spans)) if spans else (0, 0)
    meanwhile = [sample for sample in samples if sample.end > first and sample.begin < last]
    add_bytes(dispatches, meanwhile)
    if not meanwhile:
        missing.append("memory traffic: no memory.csv")
    busy = sum(span.us for span in dispatches)
    for (shader, groups), same in by_time(dispatches, names)[:top]:
        times = [span.us for span in same]
        if max(times) > MIXED * min(times):
            mixed.append(f"{shader} {groups} took {min(times):.0f} to {max(times):.0f} us: perhaps different work")
        covered = meanwhile and all(meanwhile[0].begin <= span.begin and span.end <= meanwhile[-1].end for span in same)
        results.append(
            {
                "shader": shader,
                "groups": [int(size) if size.isdigit() else None for size in groups.split("x")],
                "dispatches": len(same),
                "share_of_dispatch_time": sum(times) / busy if busy else None,
                "mean_us": sum(times) / len(times),
                "min_us": min(times),
                "max_us": max(times),
                "gb_per_s": sum(span.bytes for span in same) / sum(times) / 1000 if covered and sum(times) else None,
            }
        )
    return document(
        "timeline",
        evidence=str(file),
        whole_ms=(last - first) / 1e6,
        dispatch_ms=busy / 1000,
        waited_for_program_ms=waiting / 1000,
        longest_part_without_wait_ms=longest,
        dispatches=len(dispatches),
        results=results,
        meaning={
            "mean_us": "from the end of the dispatch before it to its own end, so a barrier belongs to the one after it",
            "longest_part_without_wait_ms": f"begin and end, for --from and --to; waits below {WAIT / 1e6:.0f} ms do not end a part",
            "waited_for_program_ms": "no command buffer ran; most likely the program had not submitted the next one",
            "gb_per_s": "traffic of the whole chip meanwhile; good only for dispatches longer than a millisecond",
        },
        missing=[*missing, "machine code: a timeline does not hold it, and its names of shaders have no constants"],
        warnings=["The times are those of the capture, at its low clock. Measure speed in an ordinary run.", *mixed],
    )


def report(spans: list[Span], samples: list[Sample], names: dict[str, str], top: int, start: int):
    submissions = [span for span in spans if span.kind == SUBMISSION]
    dispatches = [span for span in spans if span.kind in DISPATCHES]
    if not dispatches:
        yield "no dispatch"
        return
    first, last = spans[0].begin, max(span.end for span in spans)
    busy = sum(span.end - span.begin for span in dispatches)
    waiting = waited(submissions)
    yield (
        f"{len(submissions)} command buffers, {len(dispatches)} dispatches, "
        f"{sum('Barrier' in span.kind for span in spans)} barriers in {(last - first) / 1e6:.2f} ms"
    )
    for text, time in (
        ("dispatches and the barriers before them", busy),
        ("other commands", last - first - busy - waiting),
        ("between command buffers: the GPU waited for the program", waiting),
    ):
        yield f"  {time / 1e6:9.2f} ms {100 * time / (last - first):5.1f} %  {text}"
    parts = parts_of(submissions)
    if len(parts) > 1:
        begin, end = max(parts, key=lambda part: part[1] - part[0])
        yield (
            f"  longest part without a wait of {WAIT / 1e6:.0f} ms: {(begin - start) / 1e6:.2f} to "
            f"{(end - start) / 1e6:.2f} ms, {sum(begin <= span.begin < end for span in dispatches)} dispatches"
        )
    meanwhile = [sample for sample in samples if sample.end > first and sample.begin < last]
    if meanwhile:
        add_bytes(dispatches, meanwhile)
        seconds = sum(sample.end - sample.begin for sample in meanwhile) / 1e9
        read, written = sum(sample.read for sample in meanwhile), sum(sample.written for sample in meanwhile)
        yield (
            f"  memory, GPU and CPU together: {read / 1e9 / seconds:.1f} GB/s read, {written / 1e9 / seconds:.1f} "
            f"written; a sample every {seconds * 1000 / len(meanwhile):.1f} ms"
        )

    traffic = f"{'GB/s':>7}" if meanwhile else ""
    yield f"\n{'share':>7}{'ms':>9}{'n':>6}{'mean us':>10}{'min':>9}{'max':>9}{traffic}  groups  shader"
    for (shader, groups), same in by_time(dispatches, names)[:top]:
        total = sum(span.us for span in same)
        speed = f"{sum(span.bytes for span in same) / total / 1000:>7.1f}" if meanwhile and total else ""
        yield (
            f"{100_000 * total / busy:>6.1f}%{total / 1000:>9.3f}{len(same):>6}{total / len(same):>10.1f}"
            f"{min(span.us for span in same):>9.1f}{max(span.us for span in same):>9.1f}{speed}  {groups}  {shader}"
        )


def perfetto(spans: list[Span], samples: list[Sample], names: dict[str, str]) -> dict:
    """Chrome's trace format. Dispatches that overlap get rows of their own."""
    first = spans[0].begin
    events, rows = [], {}
    ends: dict[str, list[int]] = defaultdict(list)
    for span in spans:
        if span.begin == span.end:  # a barrier: its time is in the dispatch after it
            continue
        sort = SUBMISSION if span.kind == SUBMISSION else "dispatches" if span.kind in DISPATCHES else "copies"
        lane = next((i for i, end in enumerate(ends[sort]) if end <= span.begin), len(ends[sort]))
        ends[sort][lane : lane + 1] = [span.end]
        title = f"{sort} {lane + 1}" if lane else sort
        name = f"{name_of(span, names)} {groups_of(span)}" if span.kind in DISPATCHES else span.kind
        about = {"name": name, "ts": (span.begin - first) / 1000, "dur": span.us, "args": span.about}
        events.append({"ph": "X", "pid": 1, "tid": rows.setdefault(title, len(rows) + 1)} | about)
    for title, row in rows.items():
        events.append({"ph": "M", "pid": 1, "tid": row, "name": "thread_name", "args": {"name": title}})
    last = max(span.end for span in spans)
    for sample in samples:
        if first <= sample.begin and sample.end <= last:
            seconds = (sample.end - sample.begin) / 1e9
            speed = {"read": sample.read / 1e9 / seconds, "written": sample.written / 1e9 / seconds}
            events.append(
                {"ph": "C", "pid": 1, "name": "memory GB/s", "ts": (sample.begin - first) / 1000, "args": speed}
            )
    events.append({"ph": "M", "pid": 1, "name": "process_name", "args": {"name": "Radeon 780M"}})
    return {"traceEvents": events}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--shaders", type=Path, help="folder with .spv files")
    parser.add_argument("--top", type=int, default=20, help="lines")
    parser.add_argument("--from", type=float, default=0, metavar="MS", dest="begin", help="leave out what began before")
    parser.add_argument("--to", type=float, default=float("inf"), metavar="MS", dest="end", help="and what began later")
    parser.add_argument("--perfetto", type=Path, metavar="TRACE.json")
    parser.add_argument("--json", action="store_true", help="for programs and agents: a list, one entry per timeline")
    args = parser.parse_args()
    files = [file for file in sorted(args.folder.glob("*.json")) if EVENT.search(file.read_text())]
    if not files:
        sys.exit(f"{args.folder} holds no timeline of capture.py --timeline")
    if args.perfetto and len(files) > 1:
        parser.error(f"--perfetto takes one timeline, but there are {len(files)}: one per run, process and device")
    names, samples = names_in(args.shaders), read_samples(args.folder)
    results = []
    for file in files:
        spans = read_spans(file.read_text())
        start = spans[0].begin
        spans = [span for span in spans if args.begin <= (span.begin - start) / 1e6 < args.end]
        if args.json:
            results.append(for_agents(file, spans, samples, names, args.top, start))
        else:
            print(f"{file.name}:")
            print("\n".join(report(spans, samples, names, args.top, start)))
        if args.perfetto and spans:
            args.perfetto.write_text(json.dumps(perfetto(spans, samples, names)))
    if args.json:
        show(results)


if __name__ == "__main__":
    main()
