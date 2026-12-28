#!/usr/bin/env bash
# Build what `capture.py` needs for --counters, --spm and --timeline. Runs on gpu-host, without root:
#   ~/tools/mesa-VERSION-profiling   RADV, Mesa's Vulkan driver for AMD, beside the system's own. radv.patch makes it
#                                    stop SPM safely, count right after it, take events from a file,
#                                    accept clocks that capture.py holds, and name the shaders
#   ~/tools/gpu-counters             the Vulkan layer that asks it for the counters, and small tools for the results
# Nothing uses them unless it is told to. Undo: delete both folders.
set -euo pipefail

version=26.3.3 # the first one that counts all of the 780M
sha256=36d5dd6f96244ceb3ab27e93cd20da63c8c57800151d032955d4d7adc81df025 # docs.mesa3d.org/relnotes/26.3.3.html
here=$(dirname "$(realpath "$0")")
work=$HOME/.cache/gpu-counters # goes when all went well
mesa=$HOME/tools/mesa-$version-profiling
layer=$HOME/tools/gpu-counters

contained() {
  nice -n 19 podman run --rm --security-opt label=disable -v "$HOME/tools:$HOME/tools:ro" -v "$work:$work" -w "$work" "$@"
}

mkdir -p "$work" "$HOME/tools"
podman build -q -t localhost/mesa-build:rocky10 "$here"

if [ ! -e "$mesa" ]; then
  tarball=$work/mesa-$version.tar.xz
  [ -f "$tarball" ] || curl -fsSL -o "$tarball" "https://archive.mesa3d.org/mesa-$version.tar.xz"
  echo "$sha256  $tarball" | sha256sum --check
  podman unshare rm -rf "$work"/{mesa-$version,out,install} # some files belong to users of the container
  tar -xf "$tarball" -C "$work"
  patch -s -d "$work/mesa-$version" -p1 <"$here/radv.patch"
  # LLVM only prints the machine code (RADV_DEBUG=shaders), ACO compiles it. LLVM and libdrm are linked
  # statically, so that updates of the system cannot break this driver. The drm-shim is for test.sh.
  contained localhost/mesa-build:rocky10 bash -euc "
    meson setup out mesa-$version --prefix=$mesa --libdir=lib64 --buildtype=release -Db_ndebug=true \
      -Dradv-u_trace=true -Dvulkan-drivers=amd -Dgallium-drivers= -Dplatforms= -Dvulkan-layers= -Dtools=drm-shim -Dvideo-codecs= \
      -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dglx=disabled -Degl=disabled -Dgbm=disabled \
      -Dllvm=enabled -Dshared-llvm=disabled -Dvalgrind=disabled -Dlibunwind=disabled -Dlmsensors=disabled \
      -Dallow-fallback-for=libdrm --force-fallback-for=libdrm -Dlibdrm:default_library=static
    ninja -C out -j 14
    DESTDIR=$work/install ninja -C out install"
  mv "$work/install$mesa" "$mesa"
fi

rm -rf "$work/layer"
cp -r "$here" "$work/layer"
contained --network=none -e "MESA=$mesa" localhost/mesa-build:rocky10 "$work/layer/test.sh"
install -D -t "$layer" "$work"/layer/{libgpu_counters.so,capture.py,counter_check,clock_sync,cycles,latency,check_counters.py,cycles.py,latency.py,summary.py,wave_time.py,diagnose.py,shader_stats.py,timed_run.py,traffic.py}
install -m 644 -t "$layer" "$work"/layer/{agent_json.py,guard_link.py,tracing.py,gpu_counters.json,compute.spm,wave-time.events,latency.comp}
podman unshare rm -rf "$work"
echo "installed: $mesa and $layer"
