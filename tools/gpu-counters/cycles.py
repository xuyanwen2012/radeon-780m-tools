#!/usr/bin/env python3
"""How many cycles a piece of GLSL takes on the real GPU.

    cycles.py [--wave 32|64] [--busy WAVES] [--setup GLSL] [--show] [--json] CODE...

For example the latency of a multiply-add, and the cost of one that waits for nothing:

    cycles.py 'f = fma(f, g, h);' 'f = fma(f, i, i); g = fma(g, i, i); h = fma(h, i, i); j = fma(j, i, i);'

One wave, alone on the GPU, runs 16 copies of CODE in a row and then 64, and reads the shader clock before and after.
The difference tells the time of one copy. With --busy 4 there are 4 waves on every SIMD that start together, and the
time until the last one is done tells what the SIMD needs for one copy. The compiler sees all copies at once, so look at
the machine code (--show) before you believe a number. CODE can use:

    f g h i j          float
    u v w              uint
    a b                cooperative matrices of 16 x 16, factors of float16
    c d e, x y z       sums for them: of float32, of float16
    p q, r s t         factors of int8, sums of int32
    table[4096]        uint in shared memory, all zero
    data[]             uint in a buffer of 1 MiB, all zero
"""

import argparse
import fcntl
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import which

from agent_json import document, show
from tracing import without_tracing

HERE = Path(__file__).resolve().parent
SIMDS = 24  # of the Radeon 780M: 12 compute units of 2
ROUNDS, SHORT, LONG = 8, 16, 64
TICKS = 0.8 * 2**20 / 28  # of 10 ns, until the shader clock can start again from zero, at 2.8 GHz
LOCK = Path.home() / ".cache/gpu-lab/lock-00000000-c400-0000-0000-000000000000"  # as in capture.py
SHADER = """#version 460
#extension GL_ARB_shader_clock : require
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_null_initializer : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_realtime_clock : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#pragma use_vulkan_memory_model
layout(local_size_x = %(wave)d) in;
layout(set = 0, binding = 0) buffer Data { uint data[]; };
layout(set = 0, binding = 1) coherent buffer Times { uint arrived; layout(offset = 4) uint times[][3]; };
shared uint table[4096] = {};
void main() {
    %(variables)s
    %(setup)s
    uint start, start_ticks;
    for (uint round_ = data[0]; round_ <= %(rounds)d; ++round_) {
        if (round_ == 1) {  // Round 0 has loaded the machine code. Now all waves start together.
            if (subgroupElect()) atomicAdd(arrived, 1);
            uint together = 0;
            for (uint i_ = 0; i_ < 5000 && together < gl_NumWorkGroups.x; ++i_) together = atomicAdd(arrived, 0);
            if (gl_LocalInvocationIndex == 0) times[gl_WorkGroupID.x][0] = together;
            start_ticks = clockRealtime2x32EXT().x;
            start = clock2x32ARB().x;
        }
        %(code)s
        if (%(used)s) data[1] = 1;  // never, but the results must be there before the clock is read
    }
    const uint took = (clock2x32ARB().x - start) & 0xFFFFF;  // the clock has 20 bits
    const uint ticks = clockRealtime2x32EXT().x - start_ticks;
    if (gl_LocalInvocationIndex == 0) {
        times[gl_WorkGroupID.x][1] = took;
        times[gl_WorkGroupID.x][2] = ticks;
    }
}
"""


def declarations() -> dict[str, str]:
    """How each variable that CODE can use comes to its value, which the compiler must not know."""
    known = {
        name: f"float {name} = uintBitsToFloat(data[gl_LocalInvocationIndex + {at}]);"
        for at, name in enumerate("fghij", 64)
    }
    known |= {name: f"uint {name} = data[gl_LocalInvocationIndex + {at}];" for at, name in enumerate("uvw", 256)}
    for names, kind, use, width in (
        ("a", "float16_t", "A", 8),
        ("b", "float16_t", "B", 8),
        ("cde", "float", "Accumulator", 16),
        ("xyz", "float16_t", "Accumulator", 8),
        ("p", "int8_t", "A", 4),
        ("q", "int8_t", "B", 4),
        ("rst", "int", "Accumulator", 16),
    ):
        for name in names:
            known[name] = (
                f"coopmat<{kind}, gl_ScopeSubgroup, 16, 16, gl_MatrixUse{use}> {name}; "
                f"coopMatLoad({name}, data, {1024 + 256 * ord(name)}u, {width}u, gl_CooperativeMatrixLayoutRowMajor);"
            )
    return known


def shader(code: str, copies: int, wave: int, setup: str) -> str:
    used = {name: how for name, how in declarations().items() if re.search(rf"\b{name}\b", code + setup)}
    results = [f"int({name}{'[0]' if 'coopmat' in how else ''}) == 77" for name, how in used.items()]
    return SHADER % {
        "wave": wave,
        "variables": "\n    ".join(used.values()),
        "setup": setup,
        "rounds": ROUNDS,
        "code": "\n        ".join([code] * copies),
        "used": " || ".join(results) or "false",
    }


def measure(codes: list[str], wave: int, busy: int | None, setup: str, show: bool) -> list[float]:
    """The cycles for one copy of each."""
    compiler = which("glslc") or max(Path.home().glob("vulkansdk/*/x86_64/bin/glslc"))
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor() as pool:

        def compiled(number: int) -> Path:
            code, copies = codes[number // 2], (SHORT, LONG)[number % 2]
            source = Path(folder, f"{number}.comp")
            source.write_text(shader(code, copies, wave, setup))
            command = [compiler, "--target-env=vulkan1.3", "-O", source, "-o", source.with_suffix(".spv")]
            if problem := subprocess.run(command, stderr=subprocess.PIPE, text=True).stderr:
                sys.exit(f"{code}\n{problem.splitlines()[0].split(':', 2)[-1].strip()}")
            return source.with_suffix(".spv")

        files = list(pool.map(compiled, range(2 * len(codes))))
        debug = {"RADV_DEBUG": "shaders", "MESA_SHADER_CACHE_DISABLE": "true"} if show else {}
        done = subprocess.run(
            [HERE / "cycles", str(wave), str(SIMDS * busy if busy else 1), *files],
            env=without_tracing() | debug,
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        )
    found = [[int(n) for n in line.split()] for line in done.stdout.splitlines() if re.fullmatch(r"\d+ \d+ \d+", line)]
    for number, (_, together, ticks) in enumerate(found):
        if together < SIMDS * (busy or 0):
            sys.exit(f"{codes[number // 2]}\nonly {together} waves of this fit on the GPU at once")
        if ticks > TICKS:
            sys.exit(f"{codes[number // 2]}\ntakes too long for the clock: give less code or fewer waves")
    times = [cycles for cycles, _, _ in found]
    copies = (LONG - SHORT) * ROUNDS * (busy or 1)
    return [(long - short) / copies for short, long in zip(times[::2], times[1::2], strict=True)]


def for_agents(codes: list[str], waves: list[int], columns: list[list[float]], busy: int | None, setup: str) -> dict:
    return document(
        "cycles",
        clocks="not forced",
        waves_per_simd=busy,
        setup=setup,
        results=[
            {"code": code, "wave": wave, "cycles": cycles}
            for wave, column in zip(waves, columns, strict=True)
            for code, cycles in zip(codes, column, strict=True)
        ],
        meaning={
            "cycles": f"of the shader clock that a SIMD with {busy} waves needs for one copy of the code"
            if busy
            else "of the shader clock from one copy of the code to the next, in one wave alone on the GPU"
        },
        missing=[],
        warnings=[
            "The difference of two programs, with 16 and with 64 copies. The compiler sees all copies at once: check with "
            "--show that the machine code is what you want to time.",
            *["A cost of 0 or less means that it removed the copies."] * (min(map(min, columns)) <= 0),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wave", type=int, choices=(32, 64), action="append", help="the default is both")
    parser.add_argument("--busy", type=int, metavar="WAVES", help="so many waves on every SIMD, not one on the GPU")
    parser.add_argument("--setup", default="", metavar="GLSL", help="runs before the clock starts")
    parser.add_argument("--show", action="store_true", help="print the machine code to stderr")
    parser.add_argument("--json", action="store_true", help="for programs and agents, in place of the table")
    parser.add_argument("code", nargs="+", metavar="CODE")
    args = parser.parse_args()
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another program is measuring on this GPU")
    waves = args.wave or [32, 64]
    columns = [measure(args.code, wave, args.busy, args.setup, args.show) for wave in waves]
    if args.json:
        return show(for_agents(args.code, waves, columns, args.busy, args.setup))
    print(*(f"wave{wave:<6}" for wave in waves), "cycles for one copy of")
    for code, *times in zip(args.code, *columns, strict=True):
        print(*(f"{time:<10.2f}" for time in times), code)


if __name__ == "__main__":
    sys.exit(main())
