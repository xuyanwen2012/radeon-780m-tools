#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""How often does a wave wait for its data? Reads the machine code of compute shaders; needs no GPU and measures nothing.

    waits.py SHADER.comp [-DNAME=VALUE ...] [--spec ID=VALUE ...] [--lanes 32|64]
    waits.py SHADER.spv [--spec ID=VALUE ...] [--lanes 32|64]
    waits.py -- PROGRAM ARGUMENTS ...    every compute shader that the program compiles
    waits.py --dump FILE                 a saved output of RADV_DEBUG=shaders

--json prints the same for programs and agents.

One line for the code before the loops, one for every loop, one for the code after them. A loop with matrix instructions
has three more: before, with and after them. The numbers of a loop are those of one round, without its inner loops. Of an
"if" and its "else", such as "inside the image" and "outside of it", only the side that loads more is counted. Columns:

    loads   image, buffer     loads of vector memory, of images and of everything else
    trips   image, buffer     how often the wave waits for loads that it has issued since the wait before. Loads that are
                              issued together are one trip, however many waits collect them. image: one of them is of an
                              image; only the slowest one counts
            hidden            the same, but matrix instructions were issued after the loads and work meanwhile
    stores                    to vector memory, and atomics
    scalar  trips             waits for scalar loads issued since the wait before. Inside a loop these mostly fetch the
                              descriptor of an image or a buffer, from a cache of their own
    shared  all, waits        instructions for shared memory; waits for its data
    matrix, vector            matrix instructions; other instructions of the vector unit

The compiler runs on a simulated 780M: a Mesa with the DRM shim in ~/tools/mesa-26.3.3-simulated-780m, or where
SIMULATED_780M says. What a program computes there is nonsense, so its own checks fail.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from agent_json import document, show

HERE = Path(__file__).resolve().parent
MESA = Path(os.environ.get("SIMULATED_780M", Path.home() / "tools/mesa-26.3.3-simulated-780m"))
IMAGE = re.compile(r"image_(load|sample|gather|msaa)")
BUFFER = re.compile(r"(t?buffer|global|flat|scratch)_load")
STORE = re.compile(r"(image|t?buffer|global|flat|scratch)_(store|atomic)")
SHARED = re.compile(r"ds_")
SHARED_STORE = re.compile(r"ds_(store|write)")
SCALAR = re.compile(r"s_(buffer_)?load")
MATRIX = re.compile(r"v_\w*mma")
# What spirv-cross calls them, and the VkDescriptorType. A buffer of texels is told by the type of the variable.
DESCRIPTORS = {
    "samplers": 0,
    "textures": 1,
    "separate_images": 2,
    "separate_samplers": 0,
    "images": 3,
    "ubos": 6,
    "ssbos": 7,
}
TEXEL_BUFFERS = {"separate_images": 4, "textures": 4, "images": 5}
HEADER = """\
                                loads         trips               scalar     shared
                             image buffer  image buffer hidden stores  trips    all  waits  matrix vector"""


@dataclass
class Wait:
    at: int  # which instruction of the way
    new: list[str]  # the loads for which it waits and that were not under way at the wait before
    hidden: bool  # matrix instructions were issued after the last of them
    scalar: bool  # waits for scalar loads that were not under way at the wait before
    shared: bool  # waits for shared memory


def shaders(text: str) -> Iterator[tuple[str, list[str], dict[str, int]]]:
    """Name, machine code and the compiler's statistics of every compute shader in an output of RADV_DEBUG=shaders."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    found = re.split(r"(?m)^Compute Shader\s*\ndisasm:$", text)[1:]
    for number, part in enumerate(found, 1):
        listing, _, rest = part.partition("Compute Shader:")
        code = []
        for line in listing.splitlines():
            if more := re.search(r"\(then repeated (\d+) times\)", line):
                code += [code[-1]] * int(more[1])
            elif line := re.sub(r"\s*(;|//).*$", "", line).strip():
                code.append(line)
        numbers = {name: int(value) for name, value in re.findall(r"(?m)^([A-Z][\w /-]+): (\d+)$", rest[:2000])}
        yield f"shader {number} of {len(found)}", code, numbers


def lanes_of(text: str) -> int | None:
    """Threads in a wave. The machine code only shows it where it uses a mask of all threads."""
    if re.search(r"\b(exec|vcc)_lo\b", text):
        return 32
    return 64 if re.search(r"\b(exec|vcc)\b", text) else None


def loops(code: list[str]) -> list[tuple[int, int]]:
    """First and last line of every loop, outer ones first."""
    labels = {line[:-1]: at for at, line in enumerate(code) if line.endswith(":")}
    ends: dict[int, int] = {}
    for at, line in enumerate(code):
        if (jump := re.match(r"s_c?branch\w* (\w+)", line)) and labels.get(jump[1], at) < at:
            ends[labels[jump[1]]] = at
    return sorted(ends.items(), key=lambda span: (span[0], -span[1]))


def weight(piece: list[tuple[int, str]]) -> tuple[int, int]:
    return sum(bool(IMAGE.match(line) or BUFFER.match(line)) for _, line in piece), len(piece)


def way(code: list[str], begin: int, end: int, inner: dict[int, int]) -> list[tuple[int, str]]:
    """What a wave executes between two lines, without the inner loops. Of an if and its else the side that loads more."""
    labels = {line[:-1]: at for at, line in enumerate(code) if line.endswith(":")}
    found: list[tuple[int, str]] = []
    sides: list[int] = []  # where the first side of every open "if" begins in found
    at, before = begin, ""
    while at <= end:
        line = code[at]
        if at in inner:
            at = inner[at] + 1
            continue
        at += 1
        if line.endswith(":"):
            continue
        found.append((at - 1, line))
        name, first = [*line.replace(",", " ").split(), ""][:2]
        target = labels.get(first, -1) if "branch" in name else -1
        if name.startswith("s_and_saveexec") or (name.startswith("s_and_b") and first.startswith("exec")):
            sides.append(len(found))
        elif name.startswith(("s_mov_b", "s_or_b")) and first.startswith("exec") and sides:
            sides.pop()
        elif not at <= target <= end:
            pass  # no jump, the way back of a loop, or out of it
        elif name == "s_branch":
            at = target
        elif name == "s_cbranch_execz" and before.startswith("s_and_not1") and sides:  # the lanes that did not go there
            other = way(code, at, target - 1, inner)
            if weight(other) > weight(found[sides[-1] :]):
                found[sides[-1] :] = other
            at = target
        elif not name.startswith("s_cbranch_exec"):  # all lanes go the same way
            side = way(code, at, target - 1, inner)
            jump = re.match(r"s_branch (\w+)", code[target - 1])
            if jump and target < labels[jump[1]] <= end:
                other = way(code, target, labels[jump[1]] - 1, inner)
                found += max(side, other, key=weight)
                at = labels[jump[1]]
        before = name if first.startswith("exec") else ""
    return found


def waits(code: list[str], again: bool) -> list[Wait]:
    """The waits that find something under way. again: a round of a loop that is already running."""
    pending: list[tuple[str, int]] = []  # vector loads under way: which kind, and matrix instructions until then
    quick: list[str] = []  # scalar loads and shared memory, which share a counter
    known = busy = seen = 0  # known, seen: how many of them were under way at the wait before
    found: list[Wait] = []
    for _ in range(1 + again):
        found = []
        for at, line in enumerate(code):
            if MATRIX.match(line):
                busy += 1
            elif IMAGE.match(line) or BUFFER.match(line):
                pending.append(("image" if IMAGE.match(line) else "buffer", busy))
            elif SCALAR.match(line):
                quick.append("scalar")
            elif SHARED.match(line) and not SHARED_STORE.match(line):
                quick.append("shared")
            elif line.startswith("s_waitcnt "):
                new: list[tuple[str, int]] = []
                keep = re.search(r"vmcnt\((\d+)\)", line)
                if keep and (ready := len(pending) - int(keep[1])) > 0:
                    new = pending[known:ready]
                    pending = pending[ready:]
                    known = len(pending)
                keep = re.search(r"lgkmcnt\((\d+)\)", line)
                scalar = shared = False
                if keep and (ready := len(quick) - int(keep[1])) > 0:
                    scalar, shared = "scalar" in quick[seen:ready], "shared" in quick[:ready]
                    quick = quick[ready:]
                    seen = len(quick)
                if new or scalar or shared:
                    found.append(Wait(at, [kind for kind, _ in new], bool(new) and busy > new[-1][1], scalar, shared))
    return found


def numbers(code: list[str], found: list[Wait], begin: int, end: int) -> dict[str, int]:
    piece = code[begin:end]
    trips = [wait for wait in found if wait.new and begin <= wait.at < end]
    return {
        "image_loads": sum(bool(IMAGE.match(line)) for line in piece),
        "buffer_loads": sum(bool(BUFFER.match(line)) for line in piece),
        "image_trips": sum("image" in wait.new and not wait.hidden for wait in trips),
        "buffer_trips": sum("image" not in wait.new and not wait.hidden for wait in trips),
        "hidden_trips": sum(wait.hidden for wait in trips),
        "stores": sum(bool(STORE.match(line)) for line in piece),
        "scalar_trips": sum(wait.scalar for wait in found if begin <= wait.at < end),
        "shared": sum(bool(SHARED.match(line)) for line in piece),
        "shared_waits": sum(wait.shared for wait in found if begin <= wait.at < end),
        "matrix": sum(bool(MATRIX.match(line)) for line in piece),
        "vector": sum(line.startswith("v_") and not MATRIX.match(line) for line in piece),
    }


def table(code: list[str]) -> list[tuple[str, dict[str, int]]]:
    spans = loops(code)
    found = []

    def add(name: str, body: list[str], again: bool) -> None:
        waiting = waits(body, again)
        found.append((name, numbers(body, waiting, 0, len(body))))
        matrix = [at for at, line in enumerate(body) if MATRIX.match(line)]
        if again and matrix:
            cuts = (0, matrix[0], matrix[-1] + 1, len(body))
            for part, begin, end in zip(("before", "matrix", "after"), cuts, cuts[1:], strict=False):
                found.append((" " * (len(name) - len(name.lstrip()) + 2) + part, numbers(body, waiting, begin, end)))

    first = min((begin for begin, _ in spans), default=len(code))
    outside = way(code, 0, len(code) - 1, dict(spans))
    add("before the first loop" if spans else "all", [line for at, line in outside if at < first], False)
    for begin, end in spans:
        depth = sum(a < begin and end <= b for a, b in spans)
        inner = {a: b for a, b in spans if begin < a and b <= end}
        add(f"{'  ' * depth}loop {code[begin][:-1]}", [line for _, line in way(code, begin, end, inner)], True)
    if spans:
        add("outside, after it", [line for at, line in outside if at > first], False)
    return found


def simulated(command: list[str]) -> str:
    """Runs a program with the simulated 780M and returns what the driver prints about its compute shaders."""
    shim = MESA / "lib64/libamdgpu_noop_drm_shim.so"
    if not shim.exists():
        sys.exit(f"there is no {shim}: SIMULATED_780M must name a Mesa that was built with the DRM shim")
    names = "\n".join(sorted({line for line in os.environ if line.startswith(("RADV_", "VK_INSTANCE_LAYERS"))}))
    if names:
        print(f"note: these variables also apply: {names}", file=sys.stderr)
    env = os.environ | {
        "LD_PRELOAD": str(shim),
        "AMDGPU_GPU_ID": "phoenix",
        "VK_DRIVER_FILES": str(MESA / "share/vulkan/icd.d/radeon_icd.x86_64.json"),
        "MESA_SHADER_CACHE_DISABLE": "true",
        "RADV_DEBUG": "cs,asm,shaderstats",
    }
    with tempfile.TemporaryFile("w+", errors="replace") as out:
        code = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, stderr=out, check=False).returncode
        out.seek(0)
        text = out.read()
    if code:
        print(f"note: the program ended with {code}", file=sys.stderr)
    if "disasm:" not in text:
        sys.exit("no compute shader was compiled. The program said:\n" + text[-2000:])
    return text


def compiled(shader: Path, defines: list[str], constants: list[str], lanes: int, folder: Path) -> str:
    """The driver's output about one shader. The descriptors come from the shader itself."""
    code = folder / "shader.spv"
    if shader.suffix == ".spv":
        code = shader
    else:
        subprocess.run(
            ["glslc", "--target-env=vulkan1.3", "-O", *defines, "-fshader-stage=comp", shader, "-o", code], check=True
        )
    described = subprocess.run(["spirv-cross", code, "--reflect"], check=True, capture_output=True, text=True).stdout
    bindings = []
    for kind, variables in json.loads(described).items():
        for variable in variables if kind in DESCRIPTORS else ():
            texels = variable["type"].endswith("Buffer")
            size = variable.get("array", [1])[0] or 1
            type_ = (TEXEL_BUFFERS if texels else DESCRIPTORS)[kind]
            bindings.append(f"{variable['set']}.{variable['binding']}.{type_}.{size}")
    program = folder / "compile_only"
    subprocess.run(
        ["g++", "-std=c++20", "-O1", HERE / "compile_only.cpp", "-o", program, "-l:libvulkan.so.1"], check=True
    )
    return simulated([str(program), str(code), str(lanes), ",".join(bindings) or "-", ",".join(constants) or "-"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, metavar="FILE")
    parser.add_argument("--spec", action="append", default=[], metavar="ID=VALUE", help="specialization constant")
    parser.add_argument("--lanes", type=int, choices=(32, 64), default=0)
    parser.add_argument(
        "--only", default="", metavar="TEXT", help="shaders whose machine code contains this, like v_wmma"
    )
    parser.add_argument("--csv", type=Path, metavar="FILE")
    parser.add_argument("--json", action="store_true", help="for programs and agents, in place of the tables")
    parser.add_argument("-D", dest="defines", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("command", nargs="*", metavar="SHADER or -- PROGRAM ARGUMENTS")
    options = parser.parse_args()
    if options.json and options.csv:
        parser.error("--json or --csv")
    if bool(options.dump) == bool(options.command):
        parser.error("name a shader, a program or a --dump")
    return options


def for_agents(results: list[dict]) -> dict:
    return document(
        "waits",
        results=results,
        meaning={
            "parts": "the code before, in and after the loops; a loop counts one round, without its inner loops",
            "trips": "how often a wave waits for loads that it issued since the wait before; loads issued together are one",
            "hidden_trips": "the same, but matrix instructions were issued after the loads and may hide the wait",
            "wave": "threads in a wave, null if the machine code does not show it",
        },
        missing=["how often each loop runs, and which side of an if is taken: the side that loads more is counted"],
        warnings=["Read from the machine code. Nothing was measured."],
    )


def main() -> None:
    options = parse_args()
    shader = Path(options.command[0]) if options.command else Path()
    with tempfile.TemporaryDirectory() as folder:
        if options.dump:
            text = options.dump.read_text(errors="replace")
        elif len(options.command) == 1 and shader.suffix in (".spv", ".comp", ".glsl"):
            text = compiled(shader, [f"-D{one}" for one in options.defines], options.spec, options.lanes, Path(folder))
        else:
            text = simulated(options.command)
    rows, results, seen = [], [], set()
    for name, code, statistics in shaders(text):
        whole = "\n".join(code)
        if whole in seen or options.only not in whole:
            continue
        seen.add(whole)
        lanes = lanes_of(whole)
        waves = statistics.get("Subgroups per SIMD", 0) * 32 // (lanes or 32)  # RADV counts a wave of 64 twice
        shared = statistics.get("LDS size", 0)
        parts = table(code)
        if options.json:
            fits = {
                "wave": lanes,
                "waves_per_simd": waves if lanes and "Subgroups per SIMD" in statistics else None,
                "shared_bytes": statistics.get("LDS size"),
                "lines": len(code),
            }
            listed = [
                {"part": part.strip(), "depth": (len(part) - len(part.lstrip())) // 2} | found for part, found in parts
            ]
            results.append({"shader": name} | fits | {"parts": listed})
            continue
        print(
            f"\n{name}: {len(code)} lines, wave{lanes or ' size unknown'}, {waves} waves fit into a SIMD, {shared} bytes of shared memory\n{HEADER}"
        )
        for part, found in parts:
            image, buffer, *trips, stores, scalar, all_, waits_, matrix, vector = found.values()
            print(
                f"{part:28}{image:6}{buffer:7} {trips[0]:6}{trips[1]:7}{trips[2]:7}{stores:7}{scalar:7}{all_:7}{waits_:7} {matrix:7}{vector:7}"
            )
            rows.append({"shader": name, "part": part.strip()} | found)
    if not rows and not results:
        sys.exit("no such shader")
    if options.json:
        return show(for_agents(results))
    if options.csv:
        with options.csv.open("w", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
