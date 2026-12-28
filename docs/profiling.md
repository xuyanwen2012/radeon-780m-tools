# Profiling the Radeon 780M

Which tool answers which question about a shader on the GPU of gpu-host:

| Question | Tool | Read it with | Guard |
|---|---|---|---|
| What did the compiler make of it: registers, shared memory, instructions, waves that fit? | `shader_stats.py` | its own table | no |
| How many cycles does an instruction, or a few lines of GLSL, take on this GPU? | `cycles.py` | its own table | no |
| How often does a wave stand still for its data, and in which loop? | `waits.py` | its own table | no |
| How long does it stand still: for each cache, for images and buffers, with many waves? | `latency.py` | its own table | no |
| How long does each dispatch take, how fast is the memory meanwhile, and does the GPU wait for the program? | `capture.py --timeline` | `timeline.py`, Perfetto | yes |
| How much does each dispatch do: waves, instructions, bytes of memory, cache hits? | `capture.py --counters` | `summary.py` | yes |
| What do the waves of a shader wait for: loads, shared memory, a barrier, a busy unit? | [`capture.py --counters`](#count-other-events) | `wave_time.py` | yes |
| Everything that the counters say about a shader, for an agent | [`capture.py --counters`](#for-agents-json) | `diagnose.py` | yes |
| Which machine code did a timed run have, and which clock? | [`timed_run.py`](#time-a-program-and-know-its-machine-code) | its `run.json` | no |
| How much memory does a program read and write in an ordinary run? | `traffic.py` | its own lines | yes |
| Which instruction costs the time? How long is the gap between two dispatches? | `capture.py` | `rgp_report.py`, Radeon GPU Profiler (RGP) | yes |
| How do waiting, cache misses and bank conflicts change while a dispatch runs? | `capture.py --spm` | `rgp_report.py`, RGP | yes |

A trace is made by SQTT, the trace hardware of the GPU. SPM is the hardware that samples its counters.

> [!warning] Only with `capture.py`, and only while the guard is armed
> Capturing the usual way (`MESA_VK_TRACE=rgp` in front of a program) froze this host twice,
> and only the power button brought it back. Never set `MESA_VK_TRACE*`, `RADV_THREAD_TRACE*`,
> `RADV_PROFILE_PSTATE` or a forced GPU clock state by hand.

## The tools

Source, and how to install them: [`tools/`](../tools/README.md). The guard is not part of this repository, see there.

| Tool | Runs on | What it does |
|---|---|---|
| `capture.py` | gpu-host, `~/tools/gpu-counters` | Runs a program in one of the modes above. One process holds 938 MHz (`standard`) for the whole session. The trace buffer is 512 MiB. Refuses to run without an armed guard, stops at the first GPU error and kills a program after `--limit` seconds. |
| `shader_stats.py`, `cycles.py`, `latency.py`, `traffic.py`, `summary.py`, `wave_time.py`, `diagnose.py`, `timed_run.py` | gpu-host, `~/tools/gpu-counters` | Tables and JSON about shaders, instructions, loads, memory traffic, dispatches and waiting. |
| `waits.py` | desktop, `tools/gpu-counters` | Counts the waits for data in the machine code. Needs the simulated 780M in `~/tools/mesa-26.3.3-simulated-780m`. |
| `rgp_report.py`, `timeline.py` | desktop | The same for the files that a capture leaves. |
| Mesa 26.3.3 | gpu-host, `~/tools/mesa-26.3.3-profiling` | The GPU driver of all these tools, with [our corrections](../tools/gpu-counters/radv.patch). Every other program keeps the system's Mesa 26.1.1, which cannot count on this GPU. |

## Look at the compiled shaders

This needs no guard and leaves the GPU alone: the program runs on a simulated 780M that compiles
everything and executes nothing. Its results are garbage, and it may end with an error.

```bash
~/tools/gpu-counters/shader_stats.py --shaders FOLDER --out stats.csv -- PROGRAM ARGS...
```

`FOLDER` holds the program's `.spv` files and gives the shaders their names; for ExecuTorch it is
`vulkan_compute_shaders` in the build folder. `--compare` shows what the system's Mesa compiles differently.

## Time a few lines of GLSL

This needs no guard either. The shader reads its own clock, at ordinary GPU clocks, for about a second:

```bash
~/tools/gpu-counters/cycles.py 'c = coopMatMulAdd(a, b, c);'
~/tools/gpu-counters/cycles.py --busy 4 'c = coopMatMulAdd(a, b, c);'
```

The first command runs one wave alone on the GPU, which tells latencies. The second one puts 4 waves on every
SIMD and tells what the SIMD needs for one copy. `--help` lists the variables that the code can use, and `--show`
prints the machine code: check there that the compiler kept what you want to time. Some results, in cycles, the
same with both versions of Mesa:

| | One wave | SIMD with 4 waves |
|---|---|---|
| Multiply-add of a chain, `float` | 5 | 1.3 (wave32), 2.1 (wave64) |
| 16 x 16 x 16 matrix multiply-add (WMMA) of a chain, `float16` or `int8` | 35 | 34 |
| Load of a chain from shared memory, with its shift | 49 to 51 | |
| Load of a chain that hits the L0 cache, with its shift | 88 to 90 | 22 |

AMD's calculator says 32 cycles for a WMMA. It keeps the SIMD for 34, so the real peak is 94 % of the paper one.

## Find out why a wave waits for data

First count how often. This runs on the desktop and needs no GPU:

```bash
./waits.py SHADER.comp -DNAME=VALUE --lanes 64
./waits.py -- PROGRAM ARGS...
```

It prints one line per loop. A trip is one stop for data that the wave has asked for since the stop before. Loads that
are issued side by side cost one trip together, loads that wait for each other cost one each. So in a loop with
many trips it helps to issue the loads together; in a loop with one trip per round only fewer loads or fewer rounds help.
`waits.py` does not know how often a loop runs or which side of an `if` is taken: it counts the side that loads more.

Then time a trip on gpu-host, at ordinary GPU clocks, without the guard:

```bash
~/tools/gpu-counters/latency.py
~/tools/gpu-counters/latency.py --waves 1,48,192 --together 1,4 16 1024 32768
```

The numbers at the end are KiB. 16 fit into the cache of a compute unit (L0), 128 into that of three workgroup
processors (GL1), 1024 into the L2, and 32768 only into memory.

Measured on 2026-12-24, one wave of 64 lanes, cycles at 2.8 GHz for one trip:

| Data in | buffer | image, tiled | image, linear | scalar |
|---|---|---|---|---|
| L0 (scalar cache) | 98 | 110 | 110 | 42 |
| GL1 | 152 | 164 | 164 | 104 |
| L2 | 242 | 257 | 255 | 189 |
| memory | 553 (197 ns) | 570 | 609 | 498 |

ExecuTorch makes its 3D images linear on this GPU, other programs leave the tiling to the driver; `--linear` measures the
first kind. A cache line of 128 bytes holds 16 RGBA16F texels of one row in a linear image, and a block of 4x2x2 in a tiled one.
Read tiled images in small blocks: a row of 32 texels gets 22 GB/s from memory, and 88 from a linear image.

With more than one load under way, `latency.py` also prints how many GB/s all waves get. Memory reaches its limit only
with 24 KiB or more under way: one wave with one load of 512 bytes gets 2.6 GB/s.

**Address bits 8 and 9 alone choose the memory channel and the slice of the L2.** Loads and stores that go through memory
in steps of a multiple of 1024 bytes therefore all use one channel: 20 GB/s instead of 80. The usual case is a linear 3D
image that a shader walks through along its depth, with a row size times a number of rows of such a multiple; one more row
cures it.

## Time a program and know its machine code

A time and a counter belong together only if both runs had the same machine code, and only the runs themselves can
say so. This runs a program that prints its own times, at ordinary clocks, without the guard and without a trace:

```bash
~/tools/gpu-counters/timed_run.py --out ~/timing/sdpa --shaders FOLDER -- PROGRAM ARGS...
```

`program.log` holds what the program printed, `code.csv` its machine code, and `run.json` the driver and the median
clock of the GPU while it was busy. By default it uses the Mesa that counts, so that the code can be the same.
`code.csv` lists all pipelines that the program made, also those that it never ran. If the program failed, the first of the
`warnings` in `run.json` says so: do not use its times. This works for programs of one process only.

`Hash` in `code.csv` is Mesa's CRC32 of the machine code and its constants. It has 32 bits: the same `Hash` and `Code size`
are the same code for all practical purposes, but no proof. `Driver pipeline hash` is no use: it differs from run to run.

## Capture

Nothing else may use the GPU meanwhile.

1. Choose the machine that receives the notes of `capture.py` over UDP: `DESKTOP` below is its address.
2. Arm your guard. Without it `capture.py` refuses to start.

3. On gpu-host, capture the program into a new folder:

   ```bash
   ~/tools/gpu-counters/capture.py --peer DESKTOP --out ~/gpu-guard/out/sdpa [MODE] -- PROGRAM ARGS...
   ```

   | Mode | Result in the folder |
   |---|---|
   | none | An `.rgp` file for every queue submission. The largest one usually holds the main dispatch. |
   | `--spm` | The same with RADV's own curves: cache hit ratios and memory traffic |
   | `--spm ~/tools/gpu-counters/compute.spm --spm-interval 1024` | The same with curves for compute shaders: waiting, vector and shared-memory instructions, bank conflicts, cache misses |
   | `--counters` | `counters.csv`, one line per dispatch. The program runs twice, because the GPU cannot count everything at once. Both runs write which machine code they had; it is in `code.csv`, and `run.json` names the capture, its driver and clock |
   | `--timeline` | A `.json` file with the time of every dispatch, and `memory.csv` with the traffic of the memory |
   | `--no-trace` | Nothing: an ordinary run at the same clocks |

   `--runs N` repeats the program. `--system-driver` traces the code that the system's Mesa compiles; it
   works only without a mode.

   The program always runs once more at the end, as usual, so that the GPU can go idle.

4. Look at the results. `summary.py` is on gpu-host, beside `shader_stats.py`. For the others copy the
   folder to the desktop:

   ```bash
   ~/tools/gpu-counters/summary.py counters.csv           # equal dispatches added up, the slowest first
   cd radeon-780m-tools/tools/gpu-counters
   ./timeline.py DIR --shaders FOLDER --perfetto trace.json   # trace.json opens in https://ui.perfetto.dev
   ./rgp_report.py FILE.rgp --shaders FOLDER                  # --isa: every instruction, --curves OUT.csv: SPM
   ```

   `.rgp` files also open in `RadeonGPUProfiler` from AMD's Radeon Developer Tool Suite.
   `rgp_report.py` prints the same as text; `--table OUT.csv` also names the load behind every wait.

5. Stop the guard as soon as the captures are done.

**After an error, an agent stops and reports.** That means an amdgpu warning or `ring ... timeout`, an error of the guard,
counter hardware that is stuck, a reset, or a lock file of the receiver. It leaves the guard and the receiver running, keeps
the files, and starts nothing more on the GPU: no retry, no ordinary run to calm the GPU, no new session, no deleted lock
file. Everything that repairs or tries again is for the owner. A program that only ended with an error code of its
own, without any of these, may be corrected and captured again.

## Read the results with care

All modes:

- Times are for 938 MHz, while an ordinary run reaches 2799 MHz. Memory is hardly slower than usual (a
  dispatch read 72 GB/s, the ordinary best is 85), so a kernel that waits for memory looks better in a
  capture than it is. Compare captures with each other, and measure speed in ordinary runs.
- **An ordinary run reaches 2799 MHz only if the GPU works more than half of the time.** Idle it has 800 MHz, and
  it needs 0.13 seconds of steady work to get up. With pauses, for example because the program waits after every
  short submission, the clock stays lower for good: 0.9 GHz if the GPU works 37 % of the time, 1.3 at 43 %, 2.65
  at 50 %, and the full clock from 53 % up. During a measurement read `freq1_input` in
  `/sys/class/drm/card*/device/hwmon/hwmon*/`.
- The ratio of the two times tells what limits a shader. Convolution kernels that only compute take 2.9 to 3.0
  times as long as in an ordinary run, those that wait for memory 1.3 to 2.0 times. `summary.py` estimates it
  from the counters: above 100 in its column `mem %`, an ordinary run waits for memory. For a prompt of 2048
  tokens, Llama 3.2 1B took 1794 ms in the capture. The estimate for an ordinary run was 727 ms, and it
  took 879. The estimate assumes that an ordinary run moves the bytes that the capture counted, so it is no lower
  bound. If your ordinary run is faster, it moved fewer bytes: then do not call the shader limited by memory.
- **A capture can count more bytes than an ordinary run moves,** if many small workgroups read the same data at
  the same time and these do not fit into the L2 cache. For 20 of 24 such convolution kernels the memory could
  not deliver the counted bytes in the time of an ordinary run: take them as an upper limit. Kernels that read
  their data only once, and those with large workgroups, read the same at both clocks. To measure an ordinary
  run, compare two numbers of repetitions, while the guard is armed:

  ```bash
  ~/tools/gpu-counters/traffic.py --times 500 1500 PROGRAM --rounds {}   # {} is the number of repetitions
  ```

  It also prints the clock. It counts the whole chip: for 102 kernels that read all their data only once it
  showed 1.14 times the bytes of the counters, typically within 8 %, and every queue submission adds a few
  hundred KB. So trust differences from 20 % up.
- Mesa 26.3.3 compiles the code, not the system's 26.1.1. For 70 shaders of an ExecuTorch convolution
  benchmark it makes 2 % fewer instructions; two shaders get more registers and one gets fewer.
  `shader_stats.py --compare` shows the difference for your program.
- The driver writes the L2 cache back and empties it at the start of every queue submission, and at every
  buffer or global barrier after shader writes (`radv_src_access_flush`, in Mesa 26.1.1 and 26.3.3). An image
  barrier leaves it alone. Ordinary runs do the same: at 2799 MHz, to read 1 MiB that the dispatch before
  wrote takes 25 µs after a buffer barrier, and 1.3 µs after an image barrier.
- After any forced clock state the GPU stays at 2799 MHz and draws about 10 W more, until one more GPU
  program has run. `capture.py` therefore ends with an ordinary run and prints `the GPU is idle`. After a
  session that ended early, the owner runs any GPU program once, when the cause is known.

Traces:

- One dispatch of a Llama 8B attention kernel gave 142 MB. If the log says `resizing`, the buffer was too
  small: raise `--buffer-mib`.
- Instructions are timed on one SIMD only. The waves of a dispatch are complete.
- Compare `waves` with `at once` in `rgp_report.py`. One shader had 16 workgroups, but its
  registers let the GPU hold only 12. The other 4 ran in a second round, with two thirds of the GPU empty.
- In `rgp_report.py` the latency of a matrix instruction (WMMA) can be below the 34 cycles that it occupies
  the unit. RGP never shows less than 32.
- **A long wait of an ordinary vector instruction usually means that matrix instructions stand in front of it.** A wave can
  issue 8 of them within 18 cycles. The unit then works on them for 8 x 34 = 272 cycles, and every vector instruction of
  the other waves on that SIMD waits until it is done.

SPM curves:

- A sample has 16 bits per unit. At the usual 4096 clocks the wave cycles reach that limit and stay there. A
  WGP holds 64 waves, so 1024 clocks are just short enough.
- `a trace without counter samples` means that the counter hardware is stuck. It recovers when the GPU has
  slept. An agent stops here and reports; the owner ends the session and starts a new one.

Counters:

- **`VALU Busy (%)` is far too low for matrix kernels.** It counts one cycle per instruction, but a matrix
  instruction keeps the unit busy for [34 cycles](#time-a-few-lines-of-glsl). An INT8 matrix product shows
  6 % while its matrix instructions alone fill about 60 % of the time.
- 938,000 cycles are one millisecond. Every dispatch counts about 3 µs more than in the timeline, and even
  an empty shader takes about 3,700 cycles.
- Dispatches run one at a time, because the driver waits before and after each one. In an ordinary run
  some may overlap.
- `VRAM read size` and `VRAM write size` are all traffic with the main memory, and they are right: 1.000 and
  0.995 of a known amount. Up to 2 MB that a dispatch wrote are still in the L2 cache when it ends. They
  count for a later dispatch: after a buffer or global barrier for the very next one, because the driver
  carries out the barrier only when that dispatch starts.
- Data that a dispatch uses again are still in the L2 cache if less than 1.7 MB of other data came between, and
  have to be read from memory after 2.8 MB. In between, a part of them is left.
- Some programs repeat their work more often in one run than in the other. `counters.csv` then holds only
  what happened in both, and the last line says how much is missing.

Timeline:

- The time of a dispatch runs from the end of the one before it to its own end. So the times add up without
  a gap, and a barrier belongs to the dispatch after it. Use a trace to see when its first wave began.
- The recording begins with the program. ExecuTorch loads its model first, and the GPU mostly waits meanwhile.
  `timeline.py` names the longest part without a wait. Look at that part alone, with `--from MS --to MS`, before
  you say that the GPU waits.
- `memory.csv` is the traffic of the whole chip, CPU included, every 1.1 ms. The GB/s that `timeline.py` shows
  for a shader are good if its dispatches are longer than that, or if many of them follow each other.

After an update of the kernel or of `gpu-counters`, check the counters first. `counter_check` does
known work, and the last line must say `all counters are right`:

```bash
~/tools/gpu-counters/capture.py --peer DESKTOP --out ~/gpu-guard/out/check --counters -- ~/tools/gpu-counters/counter_check
~/tools/gpu-counters/check_counters.py ~/gpu-guard/out/check/counters.csv
```

## Count other events

The ordinary list of the driver hardly tells why a wave waits. Our driver also counts any raw event of the GPU, taken from a
file. `wave-time.events` holds those for the life of a wave:

```bash
~/tools/gpu-counters/capture.py --out DIR --counters --peer DESKTOP -- \
  env RADV_RAW_COUNTERS=$HOME/tools/gpu-counters/wave-time.events PROGRAM
~/tools/gpu-counters/wave_time.py DIR/counters.csv
```

`wave_time.py` prints one line per shader. Ten columns divide the time of its waves and add up to 100 %: six reasons to
wait (`load`, `shared`, `barrier`, `result`, `code`, `other`), three units that were busy with other waves (`VALU`, `LDS`,
`VMEM`), and `issue`, the rest. The GPU counts all waiting together as well. If the reasons do not add up to that in
every dispatch, or if a part would be below zero, by more than 5 % of the wave time together, the line says `WRONG`.
`result`, `VALU`, `LDS` and `VMEM` come from the second run of the program, the wave time from the first. So differences of
a few percent between the columns mean nothing.

For a list of your own, a line is `NAME=BLOCK,EVENT`, or `NAME=SQ_WGP,EVENT,level` for things under way, such as loads,
summed up over all clocks. An event that the unit has no counter left for is counted in a second run of the program.

- **Take the numbers from AMD's PAL or GPUPerfAPI, not from `soc21_enum.h` of Linux.** There, the numbers of the L0 cache
  (TCP) are one too high from 0x11 on, and some of the wave launcher (SPI) are wrong too.
- Test an event with a program whose answer you know. These passed, with 25 such programs:

| Event | Number | What it counts |
|---|---|---|
| `WAVE_CYCLES` | SQ_WGP 0x18 | Every cycle, the number of living waves |
| `WAIT_CNT_VMVS` | SQ_WGP 0x25 | Cycles in which waves stand still for buffers or images. Less than the latency if a wave issues several loads together |
| `WAIT_CNT_LGKM` | SQ_WGP 0x26 | The same for shared memory and scalar loads |
| `WAIT_INST_TEX` | SQ_WGP 0x1e | Cycles in which waves could issue a load, but the load unit is busy |
| `WAIT_INST_VMEM` | SQ_WGP 0x20 | **Not only loads**: the line above and the waits for shared memory (0x1d) together |
| `INSTS_TEX_LOAD` | SQ_WGP 0x42 | Every buffer or image load, once |
| `INST_LEVEL_TEX_LOAD` | SQ_WGP 0x5a, `level` | Divided by the loads: their mean latency |
| `INST_CYCLES_VALU` | SQ_WGP 0x67 | **Only 2 for a matrix instruction** that keeps the unit busy for 34 cycles |
| `REQ_MISS` | TCP 0x11 | Misses of the L0 cache |
| reads from memory | GL2C 0x63 to 0x66 | Requests of 32, 64, 96 and 128 bytes. Misses of the L2 (0x2b) x 128 is too much: they include writes |
| translation of addresses | GL1C 0x41, 0x42, 0x43 | Requests, hits and misses of the translation cache inside the GL1. Every request to the GL1 asks it |
| the same, one level down | UTCL1 0x1, 0x3 | Requests and misses. The requests are the misses of the line above |

Translation of addresses costs nothing measurable here: random reads in 32 MiB ask the cache in the GL1 1,968,168 times
for one dispatch, and 1.3 of them miss. Mesa 26.3.3 has the register addresses of the generation before for `UTCL1`, so
its events read 0 with the plain driver. `radv.patch` corrects the three addresses, and `test.sh` checks them.

## For agents: JSON

`--json` gives the results of `summary.py`, `wave_time.py`, `timeline.py`, `shader_stats.py`, `cycles.py`, `waits.py` and
`traffic.py` as one document on stdout. `latency.py --csv` and `rgp_report.py --table` write CSV instead.
`diagnose.py` always writes JSON. It takes the folders of one capture with the ordinary counters and of one with
`wave-time.events`:

```bash
~/tools/gpu-counters/diagnose.py DIR-BYTES DIR-WAITS --shader NAME --groups 64 1 1
```

| Field | Meaning |
|---|---|
| `schema` | `radeon_780m.NAME.v1`. Within v1, fields are added, never renamed or removed |
| `kernel` | `Hash-Code size` of the machine code that the captured run had, the same as in the results of igpu-roofline. `null` if unknown, or if the name of the shader stands for several programs |
| `wave`, `shader`, `groups`, `driver`, `clock_mhz` | Threads in a wave; name as in `counters.csv`; workgroups `[x, y, z]`; such as `RADV Mesa 26.3.3`; the clock of the capture |
| `runs`, `dispatches` | The captures it is from, and how many equal dispatches each of them counted |
| `loss` | What the waves wait for, the largest part first: `cause`, `meaning`, `where`, `measure`, `value`, `range` (lowest and highest dispatch), `evidence`. `where` is empty: only a trace knows the instruction |
| `unattributed` | The part of the wave time that no `loss` names, often 25 to 35 %: `issue` (issues instructions, or waits for another unit) and `other` (no counter names it). With `loss` it adds up to 1, but for `counters_disagree_by` |
| `capacity` | `groups_at_once`, `rounds`, `empty_places` and all limits that are equally low, calculated from registers and shared memory. No time |
| `memory` | Counted bytes, and `part_of_ordinary_run`: above 1 an ordinary run waits for memory, if it moves as many bytes |
| `unknown`, `missing`, `warnings` | Lists of sentences |

Two captures are put together only if both say that they had the same machine code, driver, wave size and clock. Otherwise
there is one document for each, and `unknown` says why. The tools refuse the counters of a program that failed. `capture.py`
writes `run.json` last: a folder without it is from an old version, or the capture did not end well, and then neither its
driver nor its clock counts as known. `code.csv` leaves out every shader that one of the runs did not make.

## Two more tools

**GFXReconstruct** records what a program asks of the GPU and replays it without the program and its data. It is
in the Vulkan SDK of the host. A replay gives the same counters as the program: instructions exactly, bytes and
cycles to about 2 %.

```bash
sdk=$(echo ~/vulkansdk/*/x86_64)
VK_ADD_LAYER_PATH=$sdk/share/vulkan/explicit_layer.d VK_INSTANCE_LAYERS=VK_LAYER_LUNARG_gfxreconstruct \
  GFXRECON_CAPTURE_FILE=$HOME/program.gfxr GFXRECON_CAPTURE_FILE_TIMESTAMP=false PROGRAM ARGS...
~/tools/gpu-counters/capture.py --peer DESKTOP --out DIR --counters -- $sdk/bin/gfxrecon-replay ~/program.gfxr
```

**umr** (`~/tools/umr-64d9dd1`) reads registers of the GPU and lists the waves that run, each with its next
instruction. It needs root, so the owner has to run it, and the guard. For shaders a trace says more.

```bash
sudo ~/tools/umr-64d9dd1/bin/umr -O skip_gprs,no_backtrace -wa all
```

Do not let umr halt waves (`-O halt_waves`, `--profiler`). None of five tries here gave a usable result, and three
ended in a reset of the graphics queue: the measured program dies, the host goes on.

## What was tested

2026-12-23, kernel 6.12.0-264.29.1. After an upgrade of the kernel or of Mesa, start with one small capture.

| Test | Result |
|---|---|
| 139 captures with the system's Mesa 26.1.1 | No hang and no amdgpu warning, at most 34 W and 58 °C |
| Among them, the loads that froze the host | Those of 2026-09-11 three times, those of 2026-10-05 six times |
| 50 counted runs | No hang and no amdgpu warning, at most 34 W and 48 °C |
| Among them, `counter_check` 12 times with the final version | All 28 values right every time, at 938 and at 800 MHz |
| A program killed in the middle, three times | No amdgpu warning, and the next counts were right |
| SPM stopped 2,752 times without our correction of the driver | 9 times the counter hardware stayed busy until the GPU slept. No hang |
| SPM stopped 3,600 times with it | Never stuck |
| Programs that read or write 4 to 256 MiB | The counters say 1.000 of the bytes read and 0.995 of those written |
| `memory.csv` while the CPU moves 16 GiB | 1.000 of the bytes written, 1.014 of those read. A sample every 1.1 ms, at most 1.3 |
| Counters around a barrier, after 1 MiB was written | No barrier or an image barrier: the next dispatch reads nothing from memory. A buffer or global barrier: it reads 1 MiB, and 1 MiB is written back |
| The clock of ordinary runs that leave the GPU idle for different shares of the time | 2799 MHz from 53 % of work up, 0.9 GHz at 37 %. The time of a shader that only computes agrees |
| `counter_check` hours after an SPM capture | 2 of 28 values wrong with the driver of 2026-12-23, all right with one that clears the registers, and right with the old one after that |
| 25 programs of known content, counted with raw events on 2026-12-24 | 146 checks passed: loads, waits, latencies, misses, bytes. The reasons to wait add up to all waiting within 0.5 % of the wave time |
| Address translation in seven of those programs, with the corrected addresses | Hits and misses add up to the requests. The misses of the cache in the GL1 and the requests to `UTCL1` agree within 0.2 a dispatch; there were at most 1.3, so large counts are not checked |
| `cycles.py` with 1, 2, 4 and 8 waves on every SIMD | A WMMA takes 34 cycles each time, and 5 for a multiply-add is what LLVM's model of this GPU says |

## Why SPM needs our driver

If SPM stops at the very moment of a sample, its controller (the RLC) stays busy, and later captures get no
samples until the GPU has slept. AMD's own driver, PAL, waits for the right moment before it stops SPM on
this generation of GPUs. RADV does not, up to 26.3.3 and `main` of 2026-12-23. `radv.patch` adds that wait.
A stuck controller never froze the host.

SPM leaves a second defect behind, which spoils ordinary counts. A counter of the shader processors has two registers that
select its event. For SPM, RADV puts an event into both, and an ordinary count never clears the second one. As long as
that event stands there, the counter has 16 bits instead of 32 and starts again at 65,536. The eight curves of
`compute.spm` touch the counters 0 to 3, and RADV's ordinary list has the shared-memory and the scalar instructions
there. So **`LDS Instructions` and `SALU Instructions` were too small in every count after the first SPM capture, on
2026-12-23 at 14:01**. `radv.patch` clears these registers before each count, and `test.sh` checks that. With another
driver, run `counter_check` before you count.

## What is not known

The cause of the hangs is not proven.

A tutorial in Chinese on how to analyse a shader: [performance.md](performance.md).
