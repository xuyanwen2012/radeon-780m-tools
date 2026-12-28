#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Traces and counters of GPU programs on gpu-host, only while the guard is armed. Needs no root.

    capture.py --peer DESKTOP --out DIR [MODE] -- PROGRAM ARGS...

    (no mode)     an .rgp file for every submission: which waves ran when, how long each instruction took
    --spm [FILE]  the same, with counters sampled every 4096 clocks: RADV's own, or those that FILE names
    --counters    the totals of every dispatch, in counters.csv
    --timeline    the time of every dispatch, in .json files, and the traffic of the memory, in memory.csv

RADV's own way of capturing froze this host twice: every captured program forced the
2799 MHz state and left it again, with the cache counters on. Here one process holds
938 MHz for the whole session; while it does, the kernel refuses (EBUSY) every change by
the captured programs. The trace buffer is large, because its automatic growth is
defective in Mesa 26.1.

Every mode uses the Mesa of build.sh, so that they all measure the same machine
code. It stops the sampled counters (SPM) the way AMD's own driver does: without that, one stop
in 250 left the GPU's counter hardware busy until the GPU slept.

The GPU cannot count everything at once, so --counters runs the program once per group of
counters, and counters.csv joins the runs. Every one of these runs also writes which machine
code it made. code.csv has what was the same in all of them, and run.json names the capture, its
driver and its clock. run.json is written last: without it, the capture did not end well.

How to use it: docs/profiling.md in the repository radeon-780m-tools.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import glob
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator
from pathlib import Path

from guard_link import CAPTURE_LOCK, GUARD_LOCK, HOST, WATCHDOG_SYS, GuardError, Link, between, command

LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"
TRACES = Path("/tmp")  # where RADV writes them
GPU = Path("/sys/class/drm/card0/device")
CLOCK_STATE = "power_dpm_force_performance_level"
OURS = (
    *("MESA_VK_TRACE", "MESA_GPU_TRACE", "MESA_PROCESS_NAME", "GPU_COUNTERS"),
    *("RADV_THREAD_TRACE", "RADV_PROFILE_PSTATE", "RADV_SPM", "RADV_CACHE_COUNTERS", "RADV_RAW_COUNTERS"),
)
IDLE_WITHIN = 10.0  # seconds after the last job
SIGNALS: list[int] = []  # any one means: end the program, then clean up

CTX_IOCTL = 0xC0106442  # DRM_IOCTL_AMDGPU_CTX
ALLOC_CTX, GET_CLOCKS, SET_CLOCKS = 1, 5, 6
CLOCKS = {"auto": 0, "standard": 1, "min_sclk": 2}  # names as in RADV
MEGAHERTZ = {"standard": 938, "min_sclk": 800}

DRIVER = Path.home() / "tools/mesa-26.3.3-profiling/share/vulkan/icd.d/radeon_icd.x86_64.json"
TOOLS = Path.home() / "tools/gpu-counters"
MEMORY = Path("/run/gpu-memory/socket")  # of the service gpu-memory, which the guard starts
RADVS_OWN = Path()  # counters: hit ratios of the caches, bytes read and written
SPM_BUFFER = 256 << 20  # bytes
GROUPS = re.compile(r"^gpu-counters: group \d+ of (\d+):", re.MULTILINE)
UNCOUNTED = re.compile(r"^gpu-counters: (\d+ dispatches were not counted.*)$", re.MULTILINE)
DRIVER_NAME = re.compile(r"^gpu-counters: driver: (.+)$", re.MULTILINE)
DRAFT = "run.json.unfinished"
WHICH_CODE = ("Hash", "Code size", "subgroup size")  # columns that tell the machine code of a shader
WHICH_DISPATCH = 6  # columns that name a dispatch, before its counters

RGP_MAGIC = 0x50303042
SQTT_DATA, SPM_CURVES = 2, 128  # chunk types
CHUNK_HEADER, SQTT_HEADER = 16, 24  # bytes


class Clocks:
    """A clock state that is ours until this process ends, however it ends."""

    def __init__(self, node: str) -> None:
        self.fd = os.open(node, os.O_RDWR | os.O_CLOEXEC)
        self.context = 0
        self.context = self.call(ALLOC_CTX)

    def close(self) -> None:
        os.close(self.fd)  # the kernel then takes the clocks back too

    def call(self, operation: int, value: int = 0) -> int:
        request = struct.pack("4I", operation, value, self.context, 0)
        return struct.unpack("4I", fcntl.ioctl(self.fd, CTX_IOCTL, request))[0]

    def set(self, name: str) -> None:
        self.call(SET_CLOCKS, CLOCKS[name])
        if self.call(GET_CLOCKS) != CLOCKS[name]:
            raise GuardError(f"the GPU did not take the {name} clocks")


def is_held(lock: Path) -> bool:
    """Whether another process has the exclusive lock."""
    try:
        with lock.open() as file:
            fcntl.flock(file, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def require_guard() -> None:
    armed = (WATCHDOG_SYS / "state").read_text().strip() == "active"
    if not armed or not is_held(GUARD_LOCK):
        raise GuardError("the guard is not armed, so a hang would need a hand reboot")


@contextlib.contextmanager
def our_turn() -> Generator[None]:
    """Keep other GPU jobs away, and the guard running until we are done."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as job, CAPTURE_LOCK.open() as protection:
        try:
            fcntl.flock(job, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GuardError("another GPU job holds the gpu-lab lock") from None
        try:
            fcntl.flock(protection, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GuardError("the guard is not armed yet, or about to end") from None
        require_guard()  # with this lock it cannot leave any more
        if asked_to_stop():
            raise GuardError("the guard was asked to stop")
        yield


def asked_to_stop() -> bool:
    return bool(GUARD_LOCK.read_text())


def rest(seconds: float) -> None:
    end = time.monotonic() + seconds
    while not SIGNALS and time.monotonic() < end:
        time.sleep(0.1)


def gpu_errors(since: float) -> list[str]:
    kernel = ("journalctl", "-k", "-p", "warning", "-o", "cat", "--no-pager")
    lines = command(*kernel, f"--since=@{int(since)}").splitlines()
    return [line for line in lines if "amdgpu" in line or "[drm" in line]


def require_all_well(since: float) -> None:
    if SIGNALS:
        raise GuardError("interrupted")
    require_guard()
    if errors := gpu_errors(since):
        raise GuardError("the GPU driver reported a problem: " + " | ".join(errors[:5]))


def contents(data: bytes) -> tuple[int, int] | None:
    """Of an .rgp file: the bytes of thread trace and the samples of its counters. None when the file is damaged."""
    if len(data) < 20 or struct.unpack_from("<I", data)[0] != RGP_MAGIC:
        return None
    traced, samples, offset = 0, 0, struct.unpack_from("<i", data, 16)[0]
    while 0 < offset <= len(data) - CHUNK_HEADER:
        kind, _, _, size = struct.unpack_from("<IHHi", data, offset)
        if size < (SQTT_HEADER if kind & 0xFF == SQTT_DATA else CHUNK_HEADER):
            return None
        if kind & 0xFF == SQTT_DATA:
            traced += size - SQTT_HEADER
        elif kind & 0xFF == SPM_CURVES and offset + 28 <= len(data):
            samples += struct.unpack_from("<I", data, offset + 24)[0]
        offset += size
    return (traced, samples) if offset == len(data) else None


def driver(args: argparse.Namespace) -> dict[str, str]:
    return {} if args.system_driver else {"VK_DRIVER_FILES": str(DRIVER)}


def tracing(args: argparse.Namespace, name: str) -> dict[str, str]:
    env = driver(args) | {
        "MESA_PROCESS_NAME": name,  # begins the names of its .rgp files
        "MESA_VK_TRACE": "rgp",
        "MESA_VK_TRACE_PER_SUBMIT": "1",
        "RADV_PROFILE_PSTATE": args.clocks,
        "RADV_THREAD_TRACE_BUFFER_SIZE": str(args.buffer_mib << 20),
        "RADV_THREAD_TRACE_CACHE_COUNTERS": "false",
    }
    if args.spm is not None:
        env["RADV_THREAD_TRACE_CACHE_COUNTERS"] = "true"
        env["RADV_CACHE_COUNTERS_BUFFER_SIZE"] = str(SPM_BUFFER)
        env["RADV_SPM_SAMPLE_INTERVAL"] = str(args.spm_interval)
        if args.spm != RADVS_OWN:
            env["RADV_SPM_COUNTERS_CONFIG"] = str(args.spm.absolute())
    return env


def timing(args: argparse.Namespace, name: str) -> dict[str, str]:
    return driver(args) | {
        "MESA_VK_TRACE": "ranges",
        "MESA_VK_TRACE_PER_SUBMIT": "1",
        "MESA_GPU_TRACES": "print_json",
        "MESA_GPU_TRACEFILE": str(args.out.absolute() / f"{name}-%p-%i.json"),
    }


def note_the_gpus_clock(args: argparse.Namespace) -> None:
    """Two such lines tie the times of the GPU to those of the system, see clock_sync.cpp."""
    with (args.out / "clocks.txt").open("a") as file:
        file.write(command(str(TOOLS / "clock_sync")))


@contextlib.contextmanager
def memory_traffic(args: argparse.Namespace, mark: Callable[[str], None]) -> Generator[None]:
    """Goes to memory.csv meanwhile. A timeline without it is still good."""
    note_the_gpus_clock(args)
    with socket.socket(socket.AF_UNIX) as recorder:
        try:
            recorder.connect(str(MEMORY))
        except OSError as error:
            mark(f"no memory.csv, because nothing answers at {MEMORY}: {error.strerror}")
            yield
        else:
            with (args.out / "memory.csv").open("wb") as file:
                copying = threading.Thread(target=shutil.copyfileobj, args=(recorder.makefile("rb"), file))
                copying.start()
                try:
                    yield
                finally:
                    recorder.shutdown(socket.SHUT_RDWR)
                    copying.join()
    note_the_gpus_clock(args)


def counting(args: argparse.Namespace, name: str, group: int) -> dict[str, str]:
    shaders = {"GPU_COUNTERS_SHADERS": str(args.shaders.absolute())} if args.shaders else {}
    return shaders | {
        "VK_DRIVER_FILES": str(DRIVER),
        "VK_ADD_LAYER_PATH": str(TOOLS),
        "VK_INSTANCE_LAYERS": "VK_LAYER_COMPUTE_gpu_counters",
        "GPU_COUNTERS_OUT": str(args.out.absolute() / f"{name}.csv"),
        "GPU_COUNTERS_CODE": str(args.out.absolute() / f"{name}-code.csv"),
        "GPU_COUNTERS_GROUP": str(group),
        "GPU_COUNTERS_CLOCKS": str(GPU / CLOCK_STATE),  # the layer refuses to count unless they are held
    }


def run_program(args: argparse.Namespace, name: str, mark: Callable[[str], None], extra: dict[str, str]) -> int:
    """Its exit code, negative when a signal or the time limit ended it. Driver messages go to the desktop at once."""
    env = {key: value for key, value in os.environ.items() if not key.startswith(OURS)} | extra
    with subprocess.Popen(
        args.program,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,  # so that kill_all reaches what the program started
    ) as program:
        ended, killed = threading.Event(), threading.Event()

        def kill_all() -> None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(program.pid, signal.SIGKILL)

        def supervise() -> None:
            end = time.monotonic() + args.limit
            while not ended.wait(0.1):
                if SIGNALS or time.monotonic() > end:
                    killed.set()
                    kill_all()
                    return

        threading.Thread(target=supervise, daemon=True).start()
        try:
            assert program.stdout
            with (args.out / f"{name}.log").open("w") as log:
                for line in program.stdout:
                    log.write(line)
                    if any(word in line.lower() for word in ("radv:", "rgp", "spm-config", "gpu-counters", "driver:")):
                        mark(f"  {line.strip()}")
            code = program.wait()
        finally:
            ended.set()
            kill_all()
        return -signal.SIGKILL if killed.is_set() else code


def let_the_gpu_idle(args: argparse.Namespace, mark: Callable[[str], None]) -> None:
    """After a forced clock state the 780M stays at full clock until a job has run."""
    if args.program:
        mark("one ordinary run, so that the GPU can go idle")
        code, log = run_program(args, "ordinary", mark, {}), args.out / "ordinary.log"
        if code < 0:
            raise GuardError(f"the ordinary run crashed or took too long, see {log}")
        if code:  # some programs insist on a trace, but only after their GPU work
            mark(f"the ordinary run ended with code {code}, see {log}; the traces are fine")
    end = time.monotonic() + IDLE_WITHIN
    while int((GPU / "gpu_busy_percent").read_text()) > 10:
        if time.monotonic() > end:
            raise GuardError("the GPU is still busy although all programs have ended")
        time.sleep(0.5)
    mark("the GPU is idle")


def traces_of(name: str) -> list[Path]:
    return sorted(TRACES.glob(f"{glob.escape(name)}_*.rgp"))


def session(args: argparse.Namespace, mark: Callable[[str], None]) -> None:
    require_guard()
    with our_turn():
        started = time.time()
        forced = (GPU / CLOCK_STATE).read_text().strip()
        if forced != "auto":
            raise GuardError(f"the clocks are already forced to {forced}")
        if not args.system_driver and not DRIVER.exists():
            raise GuardError(f"{DRIVER} is missing: run build.sh of gpu-counters")
        args.out.mkdir(parents=True)
        clocks = Clocks(args.gpu_node)
        try:
            mark(f"setting the {args.clocks} clocks for the whole session")
            clocks.set(args.clocks)
            rest(args.pause)
            with memory_traffic(args, mark) if args.timeline else contextlib.nullcontext():
                stopped = captures(args, mark, started)
        except BaseException:
            mark(
                "the GPU stays at full clock until one more GPU program has run. After an error of the GPU the owner decides"
            )
            raise
        finally:
            mark("setting the clocks back to auto")
            try:
                clocks.set("auto")
            finally:
                clocks.close()
        require_all_well(started)
        let_the_gpu_idle(args, mark)
        require_all_well(started)
        if (draft := args.out / DRAFT).exists():
            draft.rename(args.out / "run.json")
    if stopped:
        raise GuardError(stopped)


def captures(args: argparse.Namespace, mark: Callable[[str], None], started: float) -> str:
    """Empty, or why there are fewer runs than planned: the guard was asked to stop meanwhile."""
    run, runs, tables = 0, args.runs, []
    while run < runs:
        require_all_well(started)
        if asked_to_stop():
            return f"the guard was asked to stop after {run} of {runs} runs"
        run += 1
        name = f"{args.out.name}-{run:03}"
        if old := traces_of(name):
            raise GuardError(f"traces of an earlier session are in the way: {old[0]}")
        mark(f"run {run} of {runs} starts")
        begun = time.monotonic()
        if args.counters:
            extra = counting(args, name, run)
        elif args.timeline:
            extra = timing(args, name)
        else:
            extra = tracing(args, name) if args.trace else driver(args)
        code = run_program(args, name, mark, extra)
        seconds = time.monotonic() - begun

        found = []
        for file in traces_of(name):
            saved = Path(shutil.move(file, args.out))
            with saved.open("rb") as trace:
                found.append(contents(trace.read()))
                os.fsync(trace.fileno())
        report = f"run {run} took {seconds:.1f} s, code {code}"
        if args.trace:
            report += f", thread trace bytes: {[one and one[0] for one in found]}"
        if args.spm is not None:
            report += f", counter samples: {[one and one[1] for one in found]}"
        mark(report)
        require_all_well(started)
        log = args.out / f"{name}.log"
        if code:
            raise GuardError(f"the program failed or took too long, see {log}")
        whole = [one for one in found if one]
        if len(whole) < len(found):
            raise GuardError("a trace file is damaged: is the disk full?")
        if args.trace and not any(traced for traced, _ in whole):
            raise GuardError("the program ran, but there is no thread trace")
        if args.spm is not None and not all(samples for _, samples in whole):
            raise GuardError("a trace without counter samples: the counter hardware is stuck until the GPU has slept")
        if args.timeline and not any(file.stat().st_size for file in args.out.glob(f"{name}-*.json")):
            raise GuardError(f"the program ran, but there is no timeline, see {log}")
        if args.counters:
            if not (groups := GROUPS.search(log.read_text())):
                raise GuardError(f"the program ran, but the layer counted nothing, see {log}")
            runs = int(groups[1])
            tables.append(args.out / f"{name}.csv")
        rest(args.pause)
    if tables:
        logs = [table.with_suffix(".log").read_text() for table in tables]
        drivers = sorted({name for text in logs for name in DRIVER_NAME.findall(text)})
        if len(drivers) > 1:
            raise GuardError(f"the runs used different drivers: {', '.join(drivers)}")
        warnings = join_code([table.with_name(f"{table.stem}-code.csv") for table in tables], args.out / "code.csv")
        report = join(tables, args.out / "counters.csv")
        mark(f"{report}, see {args.out / 'counters.csv'}")
        for warning in warnings:
            mark(warning)
        if "more did not happen" in report:
            warnings.append(report)
        warnings += dict.fromkeys(text for one in logs for text in UNCOUNTED.findall(one))
        note_the_run(args, len(tables), drivers, started, warnings)
    return ""


def note_the_run(
    args: argparse.Namespace, passes: int, drivers: list[str], started: float, warnings: list[str]
) -> None:
    """What a program that reads counters.csv has to know about it. An unknown value is left out."""
    code = (args.out / "code.csv").exists()
    about = {
        "schema": "radeon_780m.run.v1",
        "run": f"counting-{uuid.uuid4()}",
        "kind": "counting",
        "passes": passes,  # of the program
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "clocks": args.clocks,
        "clock_mhz": MEGAHERTZ[args.clocks],  # held for the whole capture
        "files": {"counters": "counters.csv"} | ({"code": "code.csv"} if code else {}),
        "program": args.program,
        "exit_code": 0,  # else there is no counters.csv
        "warnings": warnings,
    }
    if drivers:
        about["driver"] = drivers[0]
    (args.out / DRAFT).write_text(json.dumps(about, indent=1) + "\n")


def join_code(tables: list[Path], out: Path) -> list[str]:
    """One table of the machine code that all runs had, and what is not in it. Counters of different code do not belong
    together, and a shader that one run did not name has no known code."""
    if not all(table.exists() for table in tables):
        return ["no code.csv, because the installed layer is too old: nothing tells which machine code was counted"]
    columns: list[str] = []
    rows, found = {}, []
    for table in tables:
        codes: dict[str, set[tuple[str, ...]]] = {}
        with table.open(newline="") as file:
            for row in csv.DictReader(file):
                code = tuple(row[column] for column in WHICH_CODE)
                codes.setdefault(row["shader"], set()).add(code)
                columns = columns or list(row)
                rows.setdefault((row["shader"], code), row)
        found.append(codes)
    for shader in set.intersection(*map(set, found)):
        if any(codes[shader] != found[0][shader] for codes in found):
            raise GuardError(f"the runs compiled different machine code for {shader}, see {tables[0].name}")
    everywhere = set.intersection(*map(set, found))
    if not everywhere:
        return ["no code.csv, because no shader is in the tables of all runs"]
    with out.open("w", newline="") as file:
        writer = csv.DictWriter(file, ["driver", *columns])
        writer.writeheader()
        writer.writerows({"driver": "ours"} | row for (shader, _), row in rows.items() if shader in everywhere)
    partly = sorted(set.union(*map(set, found)) - everywhere)
    return [f"machine code unknown, because not every run made it: {', '.join(partly)}"] if partly else []


def join(tables: list[Path], out: Path) -> str:
    """Every run counted other events. Puts those of equal dispatches side by side: same shader, size and turn."""
    names, runs = [], []
    for table in tables:
        with table.open(newline="") as file:
            header, *rows = csv.reader(file)
        names += header[WHICH_DISPATCH:]
        run, turns = {}, Counter()
        for row in rows:
            counts = zip(header[WHICH_DISPATCH:], row[WHICH_DISPATCH:], strict=True)
            if all(value == "nan" if name.endswith("(%)") else float(value) == 0 for name, value in counts):
                # RADV calls a missing result a success. An empty shader has zeros too, but never 0 of 0.
                raise GuardError(f"dispatch {row[1]} of submission {row[0]} has no counts in {table}")
            work = tuple(row[2:WHICH_DISPATCH])
            turns[work] += 1
            run[work, turns[work]] = row
        runs.append(run)
    equal = [key for key in runs[0] if all(key in run for run in runs)]
    if not equal:
        raise GuardError("the program did other work in every run, so its counters do not belong together")
    with out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header[:WHICH_DISPATCH] + names)
        for key in equal:
            counts = [value for run in runs for value in run[key][WHICH_DISPATCH:]]
            writer.writerow(runs[0][key][:WHICH_DISPATCH] + counts)
    others = max(len(run) for run in runs) - len(equal)
    return f"counted {len(equal)} dispatches" + (f"; {others} more did not happen in every run" if others else "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--peer", required=True, help="address of the desktop")
    parser.add_argument("--port", type=int, default=6667)
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--runs", type=between(0, 1000, int), default=1, help="0 only sets the clocks")
    parser.add_argument("--pause", type=between(0, 60), default=1.0, help="seconds between runs")
    parser.add_argument("--limit", type=between(0.1, 300), default=120.0, help="seconds per run")
    parser.add_argument("--buffer-mib", type=between(32, 2048, int), default=512, help="thread trace buffer")
    parser.add_argument("--gpu-node", default="/dev/dri/renderD128")
    parser.add_argument(
        "--clocks",
        choices=["standard", "min_sclk"],
        default="standard",
        help="938 MHz or 800 MHz",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-trace", dest="trace", action="store_false", help="the same clocks and driver, no trace")
    mode.add_argument("--spm", nargs="?", type=Path, const=RADVS_OWN, metavar="FILE", help="trace, and sample counters")
    mode.add_argument("--counters", action="store_true", help="count events per dispatch, trace nothing")
    mode.add_argument("--timeline", action="store_true", help="time every dispatch, trace nothing")
    parser.add_argument("--spm-interval", type=between(512, 65504, int), default=4096, help="clocks between samples")
    parser.add_argument("--system-driver", action="store_true", help="trace the system's Mesa instead")
    parser.add_argument("--shaders", type=Path, help="folder with .spv files: --counters shows their names, not hashes")
    parser.add_argument("program", nargs="*")
    args = parser.parse_args(argv)
    if args.runs and not args.program:
        parser.error("which program?")
    args.trace = args.trace and not args.counters and not args.timeline
    if args.counters and args.runs != 1:
        parser.error("--counters runs the program once per group of counters, so it takes no --runs")
    if args.spm not in (None, RADVS_OWN) and not args.spm.is_file():
        parser.error(f"--spm: there is no file {args.spm}")
    if args.spm_interval % 32:
        parser.error("--spm-interval must be a multiple of 32")
    if args.system_driver and (args.counters or args.timeline or args.spm is not None):
        parser.error("--system-driver only goes with plain traces: the other modes need the Mesa of gpu-counters")
    if args.shaders and not (args.counters and args.shaders.is_dir()):
        parser.error("--shaders needs --counters and an existing folder")
    return args


def main() -> int:
    args = parse_args()
    for name in [name for name in os.environ if name.startswith(OURS)]:
        del os.environ[name]  # no program that this one starts may trace by itself
    link = Link(args.peer, args.port)

    def mark(text: str) -> None:
        link.send("mark", text=text)
        with contextlib.suppress(OSError, ValueError):  # the terminal may be gone
            print(text, flush=True)

    if socket.gethostname() != HOST:
        print(f"this only runs on {HOST}", file=sys.stderr)
        return 1

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda number, _: SIGNALS.append(number))
    try:
        session(args, mark)
    except (GuardError, OSError) as error:
        mark(f"STOPPED: {error}")
        return 1
    mark("all runs passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
