# radeon-780m-tools

Find out where the time of a Vulkan compute shader goes on the Radeon 780M (RDNA3, `gfx1103`): what its waves wait for, how many
workgroups fit on the GPU at once, and whether memory limits it. The tools print tables for people and JSON for agents.

How fast the GPU can be at best, and how far a kernel is from that, is the job of
[igpu-roofline](https://github.com/xuyanwen2012/igpu-roofline). The two fit together.

> [!NOTE]
> This is a mirror, generated from a private repository that also holds documents which may not be passed on. Changes
> made here would be overwritten by the next export.

## What is here

| Folder | Content |
|---|---|
| [`tools/`](tools/README.md) | The tools, a patch for Mesa's RADV driver that makes the counters of this GPU right, and the tests |
| [`docs/profiling.md`](docs/profiling.md) | How to measure, step by step, and what must not be concluded |
| [`docs/`](docs) | Tutorials, in Chinese: [the hardware](docs/hardware.md), [how RDNA3 executes a shader](docs/rdna3.md), [from GLSL to SPIR-V and machine code](docs/spirv-isa.md), [how to analyse a shader](docs/performance.md), [which tools work on this GPU](docs/tools.md) |
| [`.claude/skills/`](.claude/skills/radeon-780m-diagnose/SKILL.md) | A skill that teaches an agent to use the tools and to read their JSON |
| [`phone-kit/`](phone-kit/README.md) | The parts that do not depend on the 780M, Linux or Mesa, for the study of another GPU |

## Read this before you capture

Capturing traces or counters froze our machine twice, and only the power button helped. `capture.py` and `traffic.py`
therefore refuse to run without a *guard*: a root service that feeds the hardware watchdog, so that a frozen machine resets
itself. **The guard is not included**, because ours is tied to our machine. [tools/README.md](tools/README.md) says what yours
has to offer.

These tools need no guard:

| Question | Tool |
|---|---|
| How many registers, instructions and how much shared memory does a shader use? | `shader_stats.py` |
| How many cycles do a few lines of GLSL take? | `cycles.py` |
| How long does a load take from each cache, and from memory? | `latency.py` |
| How often does a wave stop for its data? | `waits.py` |
| Which machine code did a timed run have, and which clock? | `timed_run.py` |
| Put the counters of two captures together, as JSON | `diagnose.py` |

`shader_stats.py`, `cycles.py`, `latency.py` and `timed_run.py` want the patched Mesa and the Vulkan layer that
`tools/gpu-counters/build.sh` builds in a podman container. `waits.py` runs on any Linux machine with the same Mesa: set
`SIMULATED_780M` to its folder, `~/tools/mesa-26.3.3-profiling`.

## Tests

They need no GPU. One of them compiles GLSL and needs a recent `glslc`.

```bash
uv run python -m unittest discover tools/tests
python3 -m unittest discover phone-kit/tests
```

CI runs the same tests on every pull request. It has no Radeon 780M: a green run says nothing about the driver patch, the capture on
real hardware or the numbers in `docs/`.

## Limits

Everything was measured on one machine: a Ryzen 9 7940HS with DDR5-5600, Linux 6.12, and Mesa 26.3.3 with our patch. Do not carry a
number over to another GPU, driver or memory.

## Licence

[Apache 2.0](LICENSE). The two patches keep the MIT licence of the projects that they change, see [NOTICE.md](NOTICE.md).
