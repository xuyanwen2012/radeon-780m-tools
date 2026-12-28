"""Which environment variables switch on a trace, a counter or a forced clock. No ordinary run may inherit them."""

import os

# A trace that is switched on this way has frozen the host, and forced clocks would make a time worthless.
TRACING = (
    *("MESA_VK_TRACE", "MESA_GPU_TRACE", "MESA_PROCESS_NAME", "GPU_COUNTERS"),
    *("RADV_THREAD_TRACE", "RADV_PROFILE_PSTATE", "RADV_SPM", "RADV_CACHE_COUNTERS", "RADV_RAW_COUNTERS"),
)


def without_tracing() -> dict[str, str]:
    """The environment of this process, less these variables."""
    return {name: value for name, value in os.environ.items() if not name.startswith(TRACING)}
