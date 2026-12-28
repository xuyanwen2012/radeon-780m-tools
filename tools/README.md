# Install the tools

[How to use them](../docs/profiling.md). After a change, run the tests:
`uv run python -m unittest discover tools/tests`.

## The guard

`capture.py` and `traffic.py` only work while a guard is armed: a root service that feeds the hardware watchdog, so that a
machine frozen by a capture resets itself. Ours is tied to our machine and is not part of this repository. What yours has to
offer, two lock files, the watchdog and the form of a message, is in `gpu-counters/guard_link.py`; set `HOST` there to the
name of your machine. `traffic.py` and `--timeline` also need a service that counts the traffic of the memory controllers.
All other tools work without a guard.

## On gpu-host

No root is needed:

| File in `gpu-counters/` | What it is |
|---|---|
| `capture.py` | Traces, counters and timelines, only while the guard is armed |
| `guard_link.py` | What `capture.py` has to know of the guard |
| `build.sh` | Builds the rest on the host, in a podman container, into `~/tools/mesa-26.3.3-profiling` and `~/tools/gpu-counters` |
| `radv.patch` | Our corrections of Mesa: stops SPM safely, clears what SPM leaves in the counter registers, corrects the register addresses of `UTCL1`, takes counter events from a file (`RADV_RAW_COUNTERS`), accepts clocks that are already held, adds names of shaders and a shorter SPM interval |
| `gpu_counters.cpp`, `gpu_counters.json` | The Vulkan layer that puts a counter query around every dispatch, or asks the compiler for its statistics |
| `shader_stats.py` | Those statistics as a table, from a simulated GPU |
| `traffic.py` | Tells how much memory a program reads and writes in an ordinary run, and at which clock, with the counts of the guard's service `gpu-memory` |
| `cycles.py`, `cycles.cpp` | Times a few lines of GLSL on the real GPU with the clock that shaders can read |
| `latency.py`, `latency.cpp`, `latency.comp` | Times how long a wave waits for a load, for each cache, with one or many waves |
| `clock_sync.cpp` | Notes the clocks of the GPU and of the system together, for `--timeline` |
| `compute.spm` | SPM curves for compute shaders |
| `test.sh` | Tries the layer without a GPU; `build.sh` installs nothing if this fails |
| `counter_check.cpp`, `counter_check.comp`, `check_counters.py` | A program that does known work, and the comparison with its counters |
| `summary.py` | Adds up a `counters.csv` by shader |
| `wave_time.py`, `wave-time.events` | Tells what the waves of a shader wait for, from counts of the events in that file |
| `diagnose.py` | Puts the counters of one or two captures together for agents: one JSON document per shader and size |
| `timed_run.py` | Runs a program that times itself at ordinary clocks, and notes its machine code, driver and clock |
| `agent_json.py` | What the JSON of all these tools has in common |
| `tracing.py` | The environment variables that no ordinary run may inherit, because they switch on a trace |

```bash
cd radeon-780m-tools/tools
scp -r gpu-counters gpu-host:
ssh gpu-host gpu-counters/build.sh
```

The first build compiles Mesa, in about 90 seconds. Later ones only build and test the layer; after a change
of `radv.patch` or of the version, delete `~/tools/mesa-26.3.3-profiling` first. The container image stays
(1.3 GB); `podman rmi localhost/mesa-build:rocky10` removes it, and the next build makes it again.

## On the desktop

These read the results, from this checkout:

| File in `gpu-counters/` | What it is |
|---|---|
| `rgp_report.py` | An `.rgp` file as text: dispatches, gaps, instructions, curves. Needs the decoder and `llvm-objdump` |
| `timeline.py` | Adds up what `--timeline` recorded, and writes it for Perfetto |
| `waits.py`, `compile_only.cpp` | Counts the waits for data in the machine code of a shader, with a simulated GPU |
| `shader_names.py` | Finds the `.spv` file of a shader, for both |
| `decoder/build.sh`, `decoder/radv-tokens.patch` | Builds AMD's [trace decoder](https://github.com/ROCm/rocm-systems/tree/develop/projects/rocprof-trace-decoder) into `~/tools`, with two token kinds added that only RADV records |
