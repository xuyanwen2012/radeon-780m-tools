---
name: radeon-780m-diagnose
description: Find out where the time of a Vulkan compute shader goes on the Radeon 780M - what its waves wait for, how many workgroups fit at once, whether memory limits it - and read the JSON of diagnose.py, summary.py, wave_time.py, timed_run.py and the other tools here. Use after a kernel turned out to be far from its limits, before deciding what to change in it, or to give a timed run its machine code hash. Not for how fast the GPU or a kernel could be (use igpu-roofline), and not for other GPUs.
---
# radeon-780m-diagnose

It answers one question: where do the waves of this shader lose their time? What the hardware can reach, and how
far a kernel is from that, is the job of igpu-roofline.

## Safety

These rules are not optional. A capture that ignored them froze the whole machine twice.

- Capture only with `capture.py`, and only while the guard is armed. This repository
  does not contain a guard. If the machine has none, do not capture: use only the tools that need no guard.
- Never set `MESA_VK_TRACE*`, `RADV_THREAD_TRACE*`, `RADV_PROFILE_PSTATE` or a clock state by hand.
- One measuring process at a time. The tools take the lock of gpu-lab and stop if somebody has it. Then wait; do not
  remove the lock. igpu-roofline has a lock of its own, so check for its runs too.
- After an error of the guard, the GPU or its driver, stuck counters, a reset, or a lock file of the receiver: stop and
  report. Leave the guard and the receiver running, keep the files, and start nothing more on the GPU. No retry, no
  "ordinary run", no new session, and never delete the lock file. This rule wins over every repair that
  `docs/profiling.md` describes: those are for the owner. A program that only ended with its own error code may be
  corrected and captured again.

## Steps

The commands run on gpu-host, except `waits.py`, which needs the simulated GPU of the desktop. The tools are in
`~/tools/gpu-counters`. `ADDRESS` is the LAN address of the desktop. `PROGRAM` is the program that you study, `SPV` the folder with its `.spv` files; use the
same one everywhere, because it gives the shaders their names. Details: `docs/profiling.md`.

1. **Without the guard.** `shader_stats.py --json --shaders SPV -- PROGRAM` shows registers, shared memory and
   instructions. `waits.py --json` counts the waits in the machine code, `cycles.py --json` times a few lines of GLSL.
   Often this is enough to form a hypothesis.
2. **Time it.** `timed_run.py --out DIR-TIME --shaders SPV -- PROGRAM`. The times are in `program.log`, as the program
   prints them; `run.json` has the driver and the clock, `code.csv` the machine code of this very run. Read its `warnings`
   first. If `exit_code` is not 0, do not use the time.
3. **Count it**, with the guard armed, twice, because one capture cannot hold everything:
   - `capture.py --peer ADDRESS --out DIR-BYTES --counters --shaders SPV -- PROGRAM`
   - `capture.py --peer ADDRESS --out DIR-WAITS --counters --shaders SPV -- env RADV_RAW_COUNTERS=$HOME/tools/gpu-counters/wave-time.events PROGRAM`
4. **Diagnose.** `diagnose.py DIR-BYTES DIR-WAITS`, with `--shader NAME --groups X Y Z` for one dispatch. It prints a
   list, one entry per shader and size, the longest first.
5. **Read it** in the order below, write down one hypothesis and what would refute it, change one thing, and time again.

For igpu-roofline's `jobs.json`, take `run`, `driver` and, from the timed run, `clock_mhz` out of each `run.json`; `raw`
is the folder and `code` its `code.csv` with the driver `ours`. The two runs must have different names in `run`. The whole
format, with `memory`, `work` and `necessary_bytes`, is in `docs/DISPATCH.md` of igpu-roofline. The part from here belongs
into an entry of `dispatches` and looks like this:

```json
"timing": {"median_us": 1496, "clock_mhz": 2799, "driver": "RADV Mesa 26.3.3", "run": "timing-UUID", "raw": "DIR-TIME",
           "code": {"csv": "DIR-TIME/code.csv", "driver": "ours", "run": "timing-UUID"}},
"counts": {"csv": "DIR-BYTES/counters.csv", "driver": "RADV Mesa 26.3.3", "run": "counting-UUID", "raw": "DIR-BYTES",
           "code": {"csv": "DIR-BYTES/code.csv", "driver": "ours", "run": "counting-UUID"}}
```

## Read a result

1. `kernel` is `null`: the result cannot be joined with anything. `unknown` says why.
2. `warnings` and `unknown`: what must not be concluded from this result.
3. `memory.part_of_ordinary_run` above 1: an ordinary run probably waits for memory. Check it with your timed run: if that
   was faster than the bytes at 85 GB/s allow, it moved fewer bytes than the capture counted, and this says nothing
   (`traffic.py` measures it). Otherwise look at the bytes first, and at `loss` later.
4. `loss`, the largest `value` first. Each entry is a part of what its `measure` names. `range` tells how much
   the dispatches differ. `where` is empty, because counters do not know the instruction.
5. `unattributed`: the rest of the wave time. Always report it beside `loss`. If it is larger than the largest `loss`, the
   counters do not explain this shader.
6. `capacity`: more `rounds` than needed, or many `empty_places` with few rounds, mean that part of the GPU has no work.

| Seen | A possible reason, and what to try |
|---|---|
| `memory.part_of_ordinary_run` above 1 | move fewer bytes: smaller types, reuse while the data are in the cache |
| `load` is large | `waits.py`: many trips per round mean that loads wait for each other; issue them together |
| `shared` is large | wider accesses, fewer conflicts between memory banks; look at the scalar loads too |
| `barrier` is large | equal work for all waves of a group, fewer meetings. Never remove a barrier that is needed |
| `result` is large | long chains of dependent instructions; `cycles.py` tells what one costs |
| `VALU` is large | the vector unit is probably busy with other waves: fewer or cheaper instructions |
| `LDS` or `VMEM` is large | that unit is full: fewer accesses, wider ones |
| `code` is large | the code may not fit into the instruction cache; try to unroll less |
| many `rounds`, limited by registers or shared memory | use less of everything that `limited_by` names, or make the groups smaller |

The table says where to look first, not what will help.

## Do not conclude

- That removing a wait saves its `value`. Another wait may hide behind it. Only an ordinary timed run decides.
- A sum of values with different `measure`. A part of the wave time is no part of the time of the dispatch.
- Anything about `capacity` as time. It is a number of places, so do not subtract `empty_places` from a time.
- A cause for what `unknown` lists. Write "unknown", or measure it.
- The instruction or line that waits, without a trace (`capture.py` without a mode, then `rgp_report.py --table`).
- Speed from a capture. Its clock is low while memory is hardly slower, so a kernel that waits for memory looks better
  than it is.
- That a shader is limited by memory from the counted bytes alone, or a shortest possible time from
  `ordinary_run_estimate_ms`. A capture can count more bytes than an ordinary run moves.
- Anything from two results with different `kernel` or `driver`. The name of a shader is not enough: compare `kernel`.
- That a matrix kernel leaves the vector unit idle because `VALU Busy (%)` is low. That counter is wrong for them.

After a change, go back to `igpu-roofline dispatch` with the new timing, to see how far the kernel is now.
