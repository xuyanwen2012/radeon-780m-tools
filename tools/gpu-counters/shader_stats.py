#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""What does the driver's compiler make of the shaders of a program? Needs no GPU, no guard and no root.

    shader_stats.py [--compare] [--shaders FOLDER] [--out FILE.csv] [--json] -- PROGRAM ARGS...

The program runs on a simulated Radeon 780M that compiles everything and executes nothing: its results
are garbage, and it may end with an error. The table has a line for every compute shader:

    VGPRs    vector registers of a wave
    LDS      bytes of shared memory that a workgroup gets, in blocks of 1024
    waves    that fit on a SIMD at once, limited by the registers, by shared memory, and by 16
    instr    instructions in the code, each once
    latency  cycles from the first to the last instruction, as the compiler guesses

--compare compiles with the system's Mesa too, and shows what differs. FILE.csv gets all statistics. Its "Subgroups per
SIMD" is the driver's own number, which counts a wave of 64 threads twice. "Waves per SIMD" does not.
FOLDER holds the .spv files that give the shaders their names (else they are hashes). A name ends with
+XXXXXXXX when the program set specialization constants; FILE.csv lists their values.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import subprocess
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path

from agent_json import document, kernel, show
from tracing import without_tracing

TOOLS = Path.home() / "tools/gpu-counters"
MESA = Path.home() / "tools/mesa-26.3.3-profiling"
SIMULATOR = MESA / "lib64/libamdgpu_noop_drm_shim.so"
LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"  # as in capture.py
DRIVERS = {
    "ours": MESA / "share/vulkan/icd.d/radeon_icd.x86_64.json",
    "system": Path("/usr/share/vulkan/icd.d/radeon_icd.x86_64.json"),
}
SHOWN = {
    "VGPRs": "VGPRs",
    "LDS": "LDS size",
    "waves": "Waves per SIMD",
    "instr": "Instructions",
    "latency": "Latency",
}


STATISTICS = {
    "vgprs": "VGPRs",
    "shared_bytes": "LDS size",
    "waves_per_simd": "Waves per SIMD",
    "instructions": "Instructions",
    "latency_cycles": "Latency",
    "spilled_vgprs": "Spilled VGPRs",
    "valu": "VALU",
    "salu": "SALU",
    "vmem": "VMEM",
    "smem": "SMEM",
    "vopd": "VOPD",
}
MEANING = {
    "vgprs": "vector registers of a wave",
    "shared_bytes": "shared memory of a workgroup, in blocks of 1024",
    "waves_per_simd": "that fit at once, limited by the registers, by shared memory, and by 16",
    "instructions": "in the code, each once, however often it runs; so are valu, salu, vmem, smem and vopd (pairs)",
    "latency_cycles": "from the first to the last instruction, as the compiler guesses. Not a measurement",
}


def waves_per_simd(row: dict[str, str]) -> str:
    """The driver counts in waves of 32 threads (radv_get_max_waves in radv_shader.c)."""
    return str(int(row["Subgroups per SIMD"]) * 32 // int(row["subgroup size"]))


def for_agents(found: dict[str, dict[str, dict[str, str]]], real_gpu: bool, problems: list[str]) -> dict:
    results = []
    for driver, rows in found.items():
        for row in rows.values():
            results.append(
                {
                    "kernel": kernel(row),
                    "wave": int(row["subgroup size"]),
                    "shader": row["shader"],
                    "driver": driver,
                    "constants": row["constants"],
                    "statistics": {name: int(row[column]) for name, column in STATISTICS.items() if row.get(column)},
                }
            )
    return document(
        "shader_stats",
        drivers={name: str(DRIVERS[name]) for name in found},
        real_gpu=real_gpu,
        results=results,
        meaning=MEANING,
        missing=[],
        warnings=[
            "The code is from a start of the program for this purpose, not from a timed or a counted run.",
            *problems,
        ],
    )


@contextlib.contextmanager
def our_turn(real_gpu: bool) -> Generator[None]:
    """Only the real GPU has to be shared."""
    if not real_gpu:
        yield
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another program is measuring on this GPU")
        yield


def compile_with(driver: Path, args: argparse.Namespace, problems: list[str]) -> dict[str, dict[str, str]]:
    """The statistics of every shader by its name. A program that did not end well may have compiled only a part."""
    with tempfile.TemporaryDirectory() as folder:
        table, log = Path(folder, "table.csv"), Path(folder, "log")
        env = without_tracing() | {
            "VK_DRIVER_FILES": str(driver),
            "VK_ADD_LAYER_PATH": str(TOOLS),
            "VK_INSTANCE_LAYERS": "VK_LAYER_COMPUTE_gpu_counters",
            "GPU_COUNTERS_STATISTICS": str(table),
            "MESA_SHADER_CACHE_DISABLE": "true",
        }
        if args.shaders:
            env["GPU_COUNTERS_SHADERS"] = str(args.shaders.absolute())
        if not args.real_gpu:
            env |= {"LD_PRELOAD": str(SIMULATOR), "AMDGPU_GPU_ID": "phoenix"}
        with log.open("w") as output:
            try:
                code = subprocess.run(
                    args.program, env=env, stdout=output, stderr=output, timeout=args.limit
                ).returncode
                if code:
                    problems.append(f"The program ended with code {code}, so shaders may be missing.")
            except subprocess.TimeoutExpired:
                problems.append(f"The program did not end within {args.limit:.0f} s, so shaders may be missing.")
                print(problems[-1], file=sys.stderr)
        rows = []
        if table.exists():
            with table.open(newline="") as file:
                rows = list(csv.DictReader(file))
        if not rows:
            last = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
            sys.exit(f"the program made no compute pipeline with {driver}. It said:\n{last}")
        return {
            f"{row['shader']} wave{row['subgroup size']}": row | {"Waves per SIMD": waves_per_simd(row)} for row in rows
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compare", action="store_true", help="with the system's Mesa as well")
    parser.add_argument("--shaders", type=Path, help="folder with .spv files")
    parser.add_argument("--out", type=Path, help="a CSV file for all statistics")
    parser.add_argument("--limit", type=float, default=300, help="seconds for each compiler")
    parser.add_argument("--real-gpu", action="store_true", help="run the program on the real GPU instead")
    parser.add_argument("--json", action="store_true", help="for programs and agents, in place of the table")
    parser.add_argument("program", nargs="+")
    args = parser.parse_args()
    if args.shaders and not args.shaders.is_dir():
        parser.error(f"there is no folder {args.shaders}")

    drivers = ["ours", "system"] if args.compare else ["ours"]
    problems: list[str] = []
    with our_turn(args.real_gpu):
        found = {name: compile_with(DRIVERS[name], args, problems) for name in drivers}
    if args.out:
        with args.out.open("w", newline="") as file:
            columns = list(dict.fromkeys(column for rows in found.values() for row in rows.values() for column in row))
            writer = csv.DictWriter(file, ["driver", *columns])
            writer.writeheader()
            for name, rows in found.items():
                writer.writerows({"driver": name} | row for row in rows.values())

    if args.json:
        return show(for_agents(found, args.real_gpu, problems))
    print("".join(f"{title:>14}" if args.compare else f"{title:>9}" for title in SHOWN), " shader")
    differ = 0
    for shader in sorted(set().union(*found.values())):
        cells = []
        for column in SHOWN.values():
            values = [found[name].get(shader, {}).get(column, "-") for name in drivers]
            cells.append(values[0] if len(set(values)) == 1 else " | ".join(values))
        limits = {
            tuple(found[name].get(shader, {}).get(SHOWN[key]) for key in ("VGPRs", "LDS", "waves")) for name in drivers
        }
        differ += len(limits) > 1
        print("".join(f"{cell:>14}" if args.compare else f"{cell:>9}" for cell in cells), f" {shader}")
    if args.compare:
        print(f"\nleft: {DRIVERS['ours']}\nright: {DRIVERS['system']}")
        print(f"registers, shared memory or waves differ for {differ} of {len(set().union(*found.values()))} shaders")


if __name__ == "__main__":
    main()
