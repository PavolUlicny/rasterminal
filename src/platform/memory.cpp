#include "src/platform/memory.h"

#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace platform
{
    void set_allocator_policy() noexcept
    {
#ifdef __GLIBC__
        // glibc raises its mmap threshold whenever it frees a block it had mapped, up to 32 MiB on
        // 64-bit targets. Decode and preparation buffers then come from the per-thread arenas,
        // where free space below an arena's highest live block stays resident. A fixed threshold,
        // here glibc's own starting value, maps every block of 128 KiB or more on its own and
        // unmaps it on free, at the cost of first-touch page faults each time. Sponza on the CPU
        // backend: peak RSS 726 to 473 MB, startup 276 to 356 ms, frame time within 0.2%.
        // Thresholds of 1 to 16 MiB kept about the default's peak.
        constexpr int MMAP_THRESHOLD_BYTES = 128 * 1024;
        // NOLINTNEXTLINE(concurrency-mt-unsafe): no other thread exists yet.
        mallopt(M_MMAP_THRESHOLD, MMAP_THRESHOLD_BYTES);
#endif
    }
} // namespace platform
