# Kit for studying shaders on another GPU

Small tools and a method from the study of a Radeon 780M, prepared for a phone. `measure/` holds Vulkan programs that run on the device. `analyze/` turns counters that you captured with your own tools into a diagnosis. Capturing itself is not in here: that part depended on Linux and Mesa.

**State.** The tests pass and the Vulkan programs were compiled on desktop Linux. `latency` (with `TIMING=stamps`) and `counter_check` also ran on a software GPU. Nothing was built for Android or run on a phone.

## What to use for what

| Part | On an Android phone |
|---|---|
| `measure/latency` | Plain Vulkan 1.3. Should need only a cross build. Times a load from each cache level, with one or many waves |
| `measure/counter_check` | Plain Vulkan. A program that does known work, to check your counters. It asks for subgroups of 64; change that if your GPU has none |
| `measure/cycles` | Needs `VK_KHR_shader_clock`, cooperative matrices of 16 × 16 and a 20-bit clock. `cycles.py` starts the program on the same machine, so add the `adb push` and `adb shell`. Treat it as a pattern |
| `analyze/` | Python 3.12 without packages, on the computer. Works on any CSV with the columns below |
| Capturing counters | Not included. Use Perfetto or the profiler of the GPU vendor, and convert its output |
| Thread traces, compiler statistics, memory traffic | Not included. Our tools read Mesa, `.rgp` files and Linux `perf`. Use yours |

## Build for the phone

```sh
NDK_BIN=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin
CXX="$NDK_BIN/aarch64-linux-android33-clang++ -std=c++20 -O2 -static-libstdc++"   # 33: the first with Vulkan 1.3
cd measure
glslc --target-env=vulkan1.3 -O latency.comp -o buffer.clock.spv
glslc --target-env=vulkan1.3 -O -DSTAMPS latency.comp -o buffer.stamps.spv        # -DIMAGE, -DSCALAR: the other kinds
$CXX latency.cpp -o latency -lvulkan
for s in VALU LDS READ WRITE CACHED; do glslc --target-env=vulkan1.3 -O -mfmt=num -D$s counter_check.comp -o $s.inc; done
$CXX -I. counter_check.cpp -o counter_check -lvulkan
```

Push the programs and the `.spv` files to `/data/local/tmp`. Then, on the phone:

```sh
./latency info                                                    # what the driver offers
TIMING=stamps ./latency buffer buffer 64 16x1x1 1 1 16 64 256 1024 4096 16384
```

Begin with `TIMING=stamps`: it needs no knowledge of the clock and prints ns in the sixth column. Without it the program uses the shader clock, and `GHZ_MAX` must be set to the highest clock of the GPU. The comment at the top of `latency.cpp` explains all arguments and columns. It fills at most 2 MiB of cache before it measures; raise `L2` in the source if the last cache level is larger.

## Check the counters first

Capture `counter_check` with your profiler. It submits the same five dispatches twice, 4096 workgroups each:

| Dispatch | Known work for each workgroup of 64 threads |
|---|---|
| 1 | 1000 dependent multiply-adds |
| 2 | 1000 dependent atomic additions in shared memory |
| 3 | reads 16 KiB, in all 64 MiB, each byte once |
| 4 | writes 16 KiB, in all 64 MiB |
| 5 | reads the same 4 KiB again and again, 100 loads |

Compare each counter with this work. `check_counters.py` shows how it was done on the 780M; its names and its numbers of instructions belong to that GPU. A counter that is wrong here must not appear in any result. The same name on a related GPU can have another meaning.

## Facts of the GPU

The tools in `analyze/` contain no hardware numbers. Write a JSON file with the names of `tests/example-gpu.json`, and set `GPU_FACTS` to its path. Each value comes from a document or a measurement of your GPU. A tool stops if it lacks one. Leave out `capacity` until you know how workgroups are placed.

## Diagnose

One folder per capture, with:

| File | Content |
|---|---|
| `counters.csv` | One row per dispatch: `submission`, `dispatch`, `shader`, `x`, `y`, `z` (workgroups), then one column per counter |
| `run.json` | `run` (a name of its own), `driver`, `clock_mhz`, `exit_code`, `kind` = `counting` |
| `code.csv` | One row per pipeline: `shader`, `Hash`, `Code size`, `subgroup size`, `VGPRs`, `LDS size` |

- For bytes, `counters.csv` needs `GPU active cycles`, `Waves`, `VRAM read size (bytes)`, `VRAM write size (bytes)`, `L0 cache hit ratio (%)`, `L2 cache hit ratio (%)`.
- For waits, it needs the names in `analyze/wave-time.events`. Map them by meaning. If your GPU has no counter for one of them, do not write 0: change `wave_time.py` and report that part as unknown.

```sh
export GPU_FACTS=/path/to/gpu.json
python3 -m unittest discover tests
python3 analyze/summary.py DIR-BYTES/counters.csv
python3 analyze/wave_time.py DIR-WAITS/counters.csv
python3 analyze/diagnose.py DIR-BYTES DIR-WAITS          # JSON
```

Two captures are put together only if both name the same machine code, driver, wave size and clock.

## Read a diagnosis

1. `warnings` and `unknown` say what must not be concluded. Read them first.
2. `memory.part_of_ordinary_run` above 1: an ordinary run probably waits for memory. Check it with a timed run without capture.
3. `loss`: what the waves waited for, the largest first.
4. `unattributed`: the time that no counter explains. If it is larger than the largest loss, the counters do not explain this shader.
5. `capacity`: how many workgroups fit at once.

| Large | Look first at |
|---|---|
| `load` | loads that wait for each other; issue them together |
| `shared` | wider accesses, bank conflicts, scalar loads |
| `barrier` | unequal work within a group. Never remove a barrier that is needed |
| `result` | long chains of dependent instructions |
| `VALU` | fewer or cheaper vector instructions |
| `LDS`, `VMEM` | fewer and wider accesses |
| `code` | less unrolling |

Do not conclude:

- that removing a wait saves its share: another wait may hide behind it. Only a timed ordinary run decides.
- speed from a capture. Its clock can differ from that of an ordinary run.
- that memory is the limit from counted bytes alone.
- anything from two results with different machine code or drivers.
