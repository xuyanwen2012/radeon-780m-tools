#!/usr/bin/env bash
# Build the layer and counter_check, and try them without a GPU: Mesa's drm-shim plays a 780M that
# executes nothing, and the validation layer watches. build.sh runs this in its container.
set -euo pipefail
cd "$(dirname "$0")"

for part in VALU LDS READ WRITE CACHED; do
  glslc --target-env=vulkan1.1 -O -D$part -mfmt=num counter_check.comp -o $part.inc
done
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers)
g++ "${flags[@]}" -fPIC -shared -fvisibility=hidden gpu_counters.cpp -o libgpu_counters.so -Wl,--no-undefined
g++ "${flags[@]}" counter_check.cpp -o counter_check -lvulkan
g++ "${flags[@]}" clock_sync.cpp -o clock_sync -lvulkan
g++ "${flags[@]}" cycles.cpp -o cycles -lvulkan
g++ "${flags[@]}" latency.cpp -o latency -lvulkan

export AMDGPU_GPU_ID=phoenix MESA_SHADER_CACHE_DISABLE=true VK_ADD_LAYER_PATH=$PWD
export VK_DRIVER_FILES=$MESA/share/vulkan/icd.d/radeon_icd.x86_64.json
tmp=$(mktemp -d)
export GPU_COUNTERS_OUT=$tmp/counters.csv GPU_COUNTERS_CLOCKS=$tmp/clocks GPU_COUNTERS_SHADERS=$tmp
glslc --target-env=vulkan1.1 -O -DLDS counter_check.comp -o "$tmp/additions.spv"
check() { LD_PRELOAD=$MESA/lib64/libamdgpu_noop_drm_shim.so ./counter_check "$@" > "$tmp/log" 2>&1; }
fail() { echo "FAILED: $1"; cat "$tmp/log"; exit 1; }

check || fail "counter_check alone"

shim() { LD_PRELOAD=$MESA/lib64/libamdgpu_noop_drm_shim.so VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation "$@"; }
shim ./cycles.py 'f = fma(f, g, h);' 'c = coopMatMulAdd(a, b, c); x = coopMatMulAdd(a, b, x); r = coopMatMulAdd(p, q, r);' \
  'u = table[u] + data[v] + w;' > "$tmp/log" 2>&1 || fail "cycles.py"
[ "$(grep -c ' 0.00 ' "$tmp/log")" = 3 ] && ! grep -q VUID "$tmp/log" || fail "cycles.py on a GPU that does nothing"
glslc --target-env=vulkan1.3 -O -DIMAGE latency.comp -o "$tmp/image.spv"
for run in "./latency.py 4" "./latency image $tmp/image.spv 64 16x1x4 8 192 1024" "./latency linear $tmp/image.spv 32 16x1x2 1 1 1024"; do
  # shellcheck disable=SC2086
  ! shim $run > "$tmp/log" 2>&1 && grep -q "wave 0 is at the wrong place" "$tmp/log" && ! grep -q VUID "$tmp/log" ||
    fail "$run did not notice that the GPU does nothing"
done

# The clocked loop holds 256 loads, 4 of them side by side: 64 trips. The same if waits.py compiles the shader itself.
glslc --target-env=vulkan1.3 -O latency.comp -o "$tmp/buffer.spv"
g++ "${flags[@]}" compile_only.cpp -o "$tmp/compile_only" -lvulkan
waits() { SIMULATED_780M=$MESA VK_INSTANCE_LAYERS='' python3 waits.py --csv "$tmp/waits.csv" "$@" > "$tmp/log" 2>&1; }
waits -- ./latency buffer "$tmp/buffer.spv" 64 16x1x1 4 1 16 && grep -q '^shader 1 of 1,loop.*,0,256,0,64,0,' "$tmp/waits.csv" ||
  fail "waits.py counts wrong: $(cat "$tmp/waits.csv")"
SIMULATED_780M=$MESA VK_INSTANCE_LAYERS='' python3 waits.py --json -- ./latency buffer "$tmp/buffer.spv" 64 16x1x1 4 1 16 2>"$tmp/log" |
  python3 -c 'import json, sys; [one] = json.load(sys.stdin)["results"]; assert 64 in [p["buffer_trips"] for p in one["parts"] if p["part"].startswith("loop")]' ||
  fail "waits.py --json"
if command -v spirv-cross > /dev/null; then
  waits latency.comp --spec 0=64 --spec 1=4 --lanes 64 && grep -q '^shader 1 of 1,loop.*,0,256,0,64,0,' "$tmp/waits.csv" ||
    fail "waits.py with a shader: $(cat "$tmp/waits.csv")"
fi

export VK_INSTANCE_LAYERS=VK_LAYER_COMPUTE_gpu_counters:VK_LAYER_KHRONOS_validation
echo auto > "$tmp/clocks"
! check || fail "the layer counted although nobody held the clocks"
grep -q "nobody holds the clocks" "$tmp/log" || fail "no reason given"

echo profile_standard > "$tmp/clocks"
GPU_COUNTERS_GROUP=1 check || fail "group 1"
! grep -q "gpu-counters: driver:" "$tmp/log" || fail "the layer told about the code without being asked"
rm "$GPU_COUNTERS_OUT"
# From here on every counted run also says which code it ran. It must count as before.
export GPU_COUNTERS_CODE=$tmp/code.csv
group=1
while GPU_COUNTERS_GROUP=$group check; do
  grep "gpu-counters: group" "$tmp/log"
  # The layer leaves out the profiling lock on purpose; these two rules are about that lock.
  ! grep -o -E 'VUID-[A-Za-z0-9-]+' "$tmp/log" | grep -v -E 'vkCmdBeginQuery-queryPool-03223|vkQueueSubmit-pCommandBuffers-03220' ||
    fail "group $group breaks a rule of Vulkan"
  [ "$(wc -l < "$GPU_COUNTERS_OUT")" = 11 ] || fail "group $group: a line for each of 2 x 5 dispatches is missing"
  grep -o ',2,additions+[0-9a-f]*,4096,1,1,' "$GPU_COUNTERS_OUT" >> "$tmp/names" || fail "group $group: a name is missing"
  rm "$GPU_COUNTERS_OUT"
  grep -q "gpu-counters: driver: RADV Mesa " "$tmp/log" || fail "group $group: the driver has no name"
  [ "$(wc -l < "$GPU_COUNTERS_CODE")" = 6 ] || fail "group $group: a line for each of 5 pipelines is missing"
  cut -d , -f 1-3 "$GPU_COUNTERS_CODE" | grep -q '^additions+[0-9a-f]*,0=7,64$' || fail "group $group: wrong pipelines"
  # Without the "Driver pipeline hash", which is another one in every run. The checksum of the code is "Hash".
  cut -d , -f 1-3,5- "$GPU_COUNTERS_CODE" > "$tmp/code-$group.csv"
  cmp "$tmp/code-1.csv" "$tmp/code-$group.csv" || fail "group $group: other code than in group 1"
  GPU_COUNTERS_GROUP=$group check "Vulkan 1.1" || fail "group $group in a program for Vulkan 1.1"
  [ "$(wc -l < "$GPU_COUNTERS_OUT")" = 11 ] || fail "group $group: lines missing in a program for Vulkan 1.1"
  group=$((group + 1))
done
grep -q "there is no group $group" "$tmp/log" || fail "group $group"
[ "$(sort -u "$tmp/names" | wc -l) $(wc -l < "$tmp/names")" = "1 $((2 * group - 2))" ] ||
  fail "one shader has different names: $(sort "$tmp/names" | uniq -c)"

# Events of our own choice: they take two runs. The register behind every select of the SQ belongs to SPM. It must be
# cleared, or the counter keeps only 16 bits after a program that sampled counters.
export RADV_RAW_COUNTERS=$PWD/wave-time.events
for group in 1 2; do
  AMD_COLOR=false RADV_DEBUG=dumpibs GPU_COUNTERS_GROUP=$group check || fail "wave-time.events, group $group"
  grep "gpu-counters: group $group of 2" "$tmp/log" || fail "wave-time.events does not take two runs"
done
for odd in 1 3 5 7 9 11 13; do
  grep -q "SQ_PERFCOUNTER${odd}_SELECT <- 0" "$tmp/log" || fail "select register $odd of the SQ is not cleared"
done
head -1 "$GPU_COUNTERS_OUT" | grep -q ',Waiting for an ALU result,.*,Loads in flight$' || fail "columns of the second run"
# Mesa 26.3.3 has the addresses of the generation before for this block, and the events count nothing there.
printf '%s\n' translations=UTCL1,0x1 translation_misses=UTCL1,0x3 >"$tmp/utcl1.events"
AMD_COLOR=false RADV_DEBUG=dumpibs RADV_RAW_COUNTERS=$tmp/utcl1.events GPU_COUNTERS_GROUP=1 check || fail "events of the UTCL1"
grep -q 'UTCL1_PERFCOUNTER0_SELECT <- 1' "$tmp/log" && grep -q 'UTCL1_PERFCOUNTER1_SELECT <- 3' "$tmp/log" ||
  fail "the select registers of the UTCL1 are not at their GFX11 addresses"
unset RADV_RAW_COUNTERS

echo auto > "$tmp/clocks"
unset GPU_COUNTERS_CODE
export GPU_COUNTERS_STATISTICS=$tmp/statistics.csv
check || fail "statistics"
cut -d , -f 1-3,5- "$GPU_COUNTERS_STATISTICS" | cmp "$tmp/code-1.csv" - || fail "a counted run and an ordinary one ran different code"
! grep -q VUID "$tmp/log" || fail "asking for statistics breaks a rule of Vulkan"
python3 - "$GPU_COUNTERS_STATISTICS" <<'EOF' || fail "wrong statistics: $(cat "$GPU_COUNTERS_STATISTICS")"
import csv, sys

rows = list(csv.DictReader(open(sys.argv[1])))
additions = [row for row in rows if row["shader"].startswith("additions+")]
assert len(rows) == 5 and len(additions) == 1
known = {"constants": "0=7", "subgroup size": "64", "LDS size": "1024"}  # it comes in blocks
assert {name: additions[0][name] for name in known} == known, additions[0]
assert int(additions[0]["Instructions"]) > 1000
EOF
echo "the layer works, without a GPU"
