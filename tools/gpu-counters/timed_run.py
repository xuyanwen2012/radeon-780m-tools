#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Runs a program that times itself, and notes which machine code it ran and at which clock. No guard, no root, no trace.

    timed_run.py --out DIR [--shaders FOLDER] [--system-driver] -- PROGRAM ARGS...

A time and a counter can only be compared if both runs had the same machine code. So the timed run has to say itself
which code it had: a second start of the program may compile something else. The new folder DIR gets

    program.log   what the program printed, with the times that it measured
    code.csv      a line per compute pipeline that the program made, also if it never ran it: its name, the checksum of
                  its machine code, registers, instructions
    run.json      the name of this run, the driver, and the clock of the GPU while it was busy

The clock is the median of the samples in which the GPU was busy for more than half of the time. If the program also
does other work on the GPU than what it times, that is in there too. `capture.py --counters` writes the same three
kinds of files for a counted run. If the program failed, "exit_code" is not 0 and the first warning says so: do not use
the time. All this is for a program of one process. FOLDER holds .spv files that give the shaders their names: use the same one for both.
"""

import argparse
import fcntl
import glob
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from tracing import without_tracing

LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"  # as in capture.py
TOOLS = Path.home() / "tools/gpu-counters"
OURS = Path.home() / "tools/mesa-26.3.3-profiling/share/vulkan/icd.d/radeon_icd.x86_64.json"
SYSTEM = Path("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json")
GPU = "/sys/class/drm/card*/device"
SAMPLE = 0.01  # seconds
STEADY = 0.05  # of the clock
DRIVER_NAME = re.compile(r"^gpu-counters: driver: (.+)$", re.MULTILINE)

Sample = tuple[float, int]  # MHz, percent of the time that the GPU was busy


def one(pattern: str) -> Path:
    found = glob.glob(f"{GPU}/{pattern}")
    if len(found) != 1:
        sys.exit(f"{len(found)} GPUs have {GPU}/{pattern}, not one")
    return Path(found[0])


def clock_under_load(samples: list[Sample]) -> dict:
    """Nothing if the GPU was never busy: an unknown clock is left out."""
    clocks = sorted(mhz for mhz, busy in samples if busy > 50)
    if not clocks:
        return {}
    low, high = clocks[len(clocks) // 20], clocks[-1 - len(clocks) // 20]
    return {"clock_mhz": round(statistics.median(clocks)), "clock_mhz_90_percent": [round(low), round(high)]}


def run(command: list[str], env: dict[str, str], log: Path, frequency: Path, busy: Path) -> tuple[int, list[Sample]]:
    samples: list[Sample] = []
    done = threading.Event()

    def watch() -> None:
        while not done.wait(SAMPLE):
            samples.append((int(frequency.read_text()) / 1e6, int(busy.read_text())))

    watcher = threading.Thread(target=watch)
    with log.open("w") as file:
        watcher.start()
        try:
            code = subprocess.run(command, env=env, stdout=file, stderr=subprocess.STDOUT).returncode
        finally:
            done.set()
            watcher.join()
    return code, samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--shaders", type=Path, help="folder with .spv files")
    parser.add_argument("--system-driver", action="store_true", help="the system's Mesa, not the one that counts")
    parser.add_argument("program", nargs="+")
    args = parser.parse_args()
    if args.shaders and not args.shaders.is_dir():
        parser.error(f"there is no folder {args.shaders}")
    if args.out.exists():
        parser.error(f"{args.out} exists already")
    sensors = one("hwmon/hwmon*/freq1_input"), one("gpu_busy_percent")
    level = one("power_dpm_force_performance_level").read_text().strip()
    if level != "auto":
        sys.exit(f"the clocks are forced to {level}: this would not be an ordinary run")

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another program is measuring on this GPU")
        args.out.mkdir(parents=True)
        table, log = args.out / "code.csv", args.out / "program.log"
        env = without_tracing() | {
            "VK_DRIVER_FILES": str(SYSTEM if args.system_driver else OURS),
            "VK_ADD_LAYER_PATH": str(TOOLS),
            "VK_INSTANCE_LAYERS": "VK_LAYER_COMPUTE_gpu_counters",
            "GPU_COUNTERS_STATISTICS": str(table.absolute()),
        }
        if args.shaders:
            env["GPU_COUNTERS_SHADERS"] = str(args.shaders.absolute())
        started = time.gmtime()
        code, samples = run(args.program, env, log, *sensors)

    text = log.read_text(errors="replace")
    print(text, end="")
    lines = table.read_text().splitlines() if table.exists() else []
    if len(lines) > 1:
        # As in the tables of shader_stats.py and capture.py: the first column names the driver, equal lines are one.
        head, *rows = lines
        name = "system" if args.system_driver else "ours"
        table.write_text("\n".join([f"driver,{head}", *(f"{name},{row}" for row in dict.fromkeys(rows))]) + "\n")
    about = {
        "schema": "radeon_780m.run.v1",
        "run": f"timing-{uuid.uuid4()}",
        "kind": "timing",
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", started),
        "clocks": "auto",
        **clock_under_load(samples),
        "files": {"log": log.name} | ({"code": table.name} if len(lines) > 1 else {}),
        "program": args.program,
        "exit_code": code,
    }
    warnings = [f"the program failed with code {code}: do not use its times"] if code else []
    drivers = sorted(set(DRIVER_NAME.findall(text)))
    if len(drivers) == 1:
        about["driver"] = drivers[0]
    elif drivers:
        warnings.append(f"the program used {len(drivers)} drivers: {', '.join(drivers)}")
    if "clock_mhz" not in about:
        warnings.append("the GPU was never busy for long enough to tell its clock")
    elif about["clock_mhz_90_percent"][0] < (1 - STEADY) * about["clock_mhz"]:
        warnings.append("the clock was not steady: let the program work without pauses, and longer")
    if len(lines) < 2:
        warnings.append("the program made no compute pipeline, so nothing tells which machine code it ran")
    (args.out / "run.json").write_text(json.dumps(about | {"warnings": warnings}, indent=1) + "\n")
    for warning in warnings:
        print(f"timed_run: {warning}", file=sys.stderr)
    return code if code >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
